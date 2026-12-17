"""Append-only broker events plus transactional order reservations."""
import hashlib
import json
import math
import random
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from zoneinfo import ZoneInfo
from .types import utcnow, normalize_utc_iso, parse_timestamp, TERMINAL

_CANCEL_LIKE_STATES = frozenset({'cancelled', 'canceled', 'rejected', 'failed', 'voided', 'expired'})
_PARTIAL_CANCEL_STATES = frozenset({'partially_filled_rest_cancelled'})
_CANCEL_EQUIV_PAIR = frozenset({'canceled', 'cancelled'})


class ClosingConnection(sqlite3.Connection):
    def __exit__(self, *args):
        try:
            return super().__exit__(*args)
        finally:
            self.close()


def _merge_execution_list(old_execs, new_execs):
    """Merge immutable broker execution records by execution ID, enriching delayed fields (e.g. fees)."""
    merged = {}
    order_ids = []
    anon_execs = []
    new_or_updated = []

    def _add(ex, is_new):
        if not isinstance(ex, dict):
            return
        eid = ex.get('id')
        if not eid:
            if is_new:
                anon_execs.append(dict(ex))
            return
        eid_s = str(eid)
        if eid_s not in merged:
            merged[eid_s] = dict(ex)
            order_ids.append(eid_s)
            if is_new:
                new_or_updated.append(('new', eid_s, merged[eid_s]))
        elif is_new:
            prev = merged[eid_s]
            updated = dict(prev)
            changed = False
            for k, v in ex.items():
                if v is None:
                    continue
                if prev.get(k) != v:
                    updated[k] = v
                    changed = True
            if changed:
                merged[eid_s] = updated
                new_or_updated.append(('update', eid_s, updated))

    for ex in (old_execs or []):
        _add(ex, is_new=False)
    for ex in (new_execs or []):
        _add(ex, is_new=True)

    result = [merged[eid] for eid in order_ids] + anon_execs
    return result, new_or_updated


def _leg_match_key(leg, idx):
    if not isinstance(leg, dict):
        return ('idx', idx)
    if leg.get('id'):
        return ('id', str(leg['id']))
    if leg.get('option_id'):
        return ('opt', str(leg['option_id']), str(leg.get('side') or ''), str(leg.get('position_effect') or ''))
    return ('idx', idx)


def _safe_float(val):
    if val is None or val == '':
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _safe_decimal(val):
    if val is None or val == '' or isinstance(val, bool):
        return None
    try:
        d = Decimal(str(val).strip())
        return d if d.is_finite() else None
    except (InvalidOperation, TypeError, ValueError):
        return None


def _format_decimal_qty(d: Decimal) -> str:
    q = d.normalize()
    s = format(q, 'f')
    if '.' in s:
        s = s.rstrip('0').rstrip('.')
    return s or '0'


def _parse_any_utc_ts(val):
    if not val:
        return None
    try:
        return parse_timestamp(val).astimezone(timezone.utc)
    except Exception:
        try:
            iso = normalize_utc_iso(val, assume_utc_if_naive=True)
            return parse_timestamp(iso).astimezone(timezone.utc)
        except Exception:
            return None


def _extract_venue_timestamp(order_dict):
    """Extract the most recent reliable venue timestamp across order and execution fields."""
    if not isinstance(order_dict, dict):
        return None
    candidates = []
    for key in ('last_transaction_at', 'updated_at', 'created_at'):
        dt = _parse_any_utc_ts(order_dict.get(key))
        if dt is not None:
            candidates.append(dt)
    for ex in (order_dict.get('executions') or ()):
        if isinstance(ex, dict):
            for key in ('timestamp', 'executed_at', 'updated_at', 'created_at'):
                dt = _parse_any_utc_ts(ex.get(key))
                if dt is not None:
                    candidates.append(dt)
    for leg in (order_dict.get('legs') or ()):
        if isinstance(leg, dict):
            for ex in (leg.get('executions') or ()):
                if isinstance(ex, dict):
                    for key in ('timestamp', 'executed_at', 'updated_at', 'created_at'):
                        dt = _parse_any_utc_ts(ex.get(key))
                        if dt is not None:
                            candidates.append(dt)
    return max(candidates) if candidates else None


def _extract_venue_sequence(order_dict):
    if not isinstance(order_dict, dict):
        return None
    for key in ('venue_sequence', 'sequence', 'event_seq'):
        v = order_dict.get(key)
        if v is not None and not isinstance(v, bool):
            try:
                return int(v)
            except (TypeError, ValueError):
                pass
    return None


def _compute_execution_qty(order_dict):
    """Derive cumulative executed quantity directly from immutable execution records (Decimal-exact)."""
    if not isinstance(order_dict, dict):
        return Decimal('0'), 0
    top_qty = Decimal('0')
    top_cnt = 0
    for ex in (order_dict.get('executions') or ()):
        if not isinstance(ex, dict):
            continue
        q = _safe_decimal(ex.get('quantity'))
        if q is not None and q > 0:
            top_qty += q
            top_cnt += 1
    max_leg_qty = Decimal('0')
    leg_cnt = 0
    for leg in (order_dict.get('legs') or ()):
        if not isinstance(leg, dict):
            continue
        ratio = _safe_decimal(leg.get('ratio_quantity'))
        if ratio is None or ratio <= 0:
            ratio = Decimal('1')
        l_qty = Decimal('0')
        for ex in (leg.get('executions') or ()):
            if not isinstance(ex, dict):
                continue
            q = _safe_decimal(ex.get('quantity'))
            if q is not None and q > 0:
                l_qty += q
                leg_cnt += 1
        if l_qty > 0:
            norm_q = l_qty / ratio
            if norm_q > max_leg_qty:
                max_leg_qty = norm_q
    return (top_qty if top_qty >= max_leg_qty else max_leg_qty), (top_cnt + leg_cnt)


def _merge_order_payload(old_order, new_order, effective_state, regressed, *, correction=False, authoritative_cum_qty=None):
    """Merge incoming broker order snapshot with existing persisted order without losing executions or fees."""
    old_d = old_order if isinstance(old_order, dict) else {}
    new_d = dict(new_order) if isinstance(new_order, dict) else {}

    if regressed and old_d:
        # Preserve authoritative terminal fields when a stale/contradictory update arrives out of order,
        # while still merging any newly delivered executions or delayed fee metadata.
        merged = dict(old_d)
        for fee_k in ('fees', 'regulatory_fees', 'clearing_fees', 'total_fees', 'commission'):
            if new_d.get(fee_k) is not None and merged.get(fee_k) != new_d.get(fee_k):
                merged[fee_k] = new_d[fee_k]
        for qty_k in ('cumulative_quantity', 'processed_quantity'):
            old_q = _safe_decimal(merged.get(qty_k))
            new_q = _safe_decimal(new_d.get(qty_k))
            if new_q is not None and (old_q is None or new_q > old_q):
                merged[qty_k] = new_d[qty_k]
        if merged.get('average_price') is None and new_d.get('average_price') is not None:
            merged['average_price'] = new_d['average_price']
        merged['state'] = effective_state
    else:
        merged = dict(old_d)
        for k, v in new_d.items():
            if k in ('executions', 'legs'):
                continue
            if k in ('cumulative_quantity', 'processed_quantity') and not correction:
                old_q = _safe_decimal(merged.get(k))
                new_q = _safe_decimal(v)
                if old_q is not None and (new_q is None or new_q < old_q):
                    continue
            if k == 'average_price' and v is None and merged.get('average_price') is not None and not correction:
                continue
            if v is not None or k not in merged:
                merged[k] = v
        merged['state'] = effective_state

    # Always merge top-level executions by immutable ID
    top_execs, top_changes = _merge_execution_list(old_d.get('executions'), new_d.get('executions'))
    if top_execs or 'executions' in merged or 'executions' in new_d:
        merged['executions'] = top_execs

    # Always merge leg-level executions by immutable ID
    old_legs = list(old_d.get('legs') or [])
    new_legs = list(new_d.get('legs') or [])
    leg_changes = []
    if old_legs or new_legs:
        old_by_key = {_leg_match_key(l, i): dict(l) for i, l in enumerate(old_legs) if isinstance(l, dict)}
        seen_keys = set()
        merged_legs = []
        src_legs = new_legs if new_legs else old_legs
        for i, leg in enumerate(src_legs):
            if not isinstance(leg, dict):
                continue
            lk = _leg_match_key(leg, i)
            seen_keys.add(lk)
            prev_leg = old_by_key.get(lk, {})
            if regressed and prev_leg:
                m_leg = dict(prev_leg)
                for fee_k in ('fees', 'regulatory_fees', 'clearing_fees'):
                    if leg.get(fee_k) is not None:
                        m_leg[fee_k] = leg[fee_k]
            else:
                m_leg = dict(prev_leg)
                for k, v in leg.items():
                    if k == 'executions':
                        continue
                    if v is not None or k not in m_leg:
                        m_leg[k] = v
            m_execs, l_chg = _merge_execution_list(prev_leg.get('executions'), leg.get('executions'))
            if m_execs or 'executions' in m_leg or 'executions' in leg:
                m_leg['executions'] = m_execs
            for chg_kind, eid_s, ex_obj in l_chg:
                leg_changes.append((chg_kind, eid_s, {
                    **ex_obj,
                    'option_id': m_leg.get('option_id'),
                    'side': m_leg.get('side'),
                    'position_effect': m_leg.get('position_effect'),
                }))
            merged_legs.append(m_leg)
        for i, prev_leg in enumerate(old_legs):
            if not isinstance(prev_leg, dict):
                continue
            lk = _leg_match_key(prev_leg, i)
            if lk not in seen_keys:
                merged_legs.append(dict(prev_leg))
        merged['legs'] = merged_legs

    # Reconcile cumulative_quantity strictly against merged immutable executions
    exec_qty, exec_cnt = _compute_execution_qty(merged)
    target_cum = authoritative_cum_qty
    if exec_cnt > 0 and (target_cum is None or exec_qty > target_cum):
        target_cum = exec_qty
    if target_cum is not None:
        cur_cum = _safe_decimal(merged.get('cumulative_quantity'))
        if cur_cum is None or (not correction and target_cum > cur_cum) or (exec_cnt > 0 and cur_cum < exec_qty):
            merged['cumulative_quantity'] = _format_decimal_qty(target_cum)
        if 'processed_quantity' in merged:
            cur_proc = _safe_decimal(merged.get('processed_quantity'))
            if cur_proc is None or (not correction and target_cum > cur_proc) or (exec_cnt > 0 and cur_proc < exec_qty):
                merged['processed_quantity'] = _format_decimal_qty(target_cum)

    return merged, top_changes, leg_changes


class Ledger:
    def __init__(self, path, readonly=False):
        self.path = Path(path)
        self.readonly = bool(readonly)
        if self.readonly:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as c:
            existing = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            required = {'intents', 'events', 'broker_orders', 'state', 'model_registry', 'costs', 'external_flows'}
            if not required.issubset(existing):
                c.executescript('''
                    PRAGMA journal_mode=WAL;
                    CREATE TABLE IF NOT EXISTS intents (
                      ref_id TEXT PRIMARY KEY, payload TEXT NOT NULL,
                      state TEXT NOT NULL, broker_id TEXT, cash REAL NOT NULL,
                      risk REAL NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS events (
                      event_id TEXT PRIMARY KEY, kind TEXT NOT NULL, payload TEXT NOT NULL,
                      observed_at TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS broker_orders (
                      broker_id TEXT PRIMARY KEY, ref_id TEXT, asset TEXT NOT NULL,
                      payload TEXT NOT NULL, updated_at TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS model_registry (
                      version TEXT PRIMARY KEY, status TEXT NOT NULL, report TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS costs (
                      event_id TEXT PRIMARY KEY, occurred_at TEXT NOT NULL, usd REAL NOT NULL,
                      category TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS external_flows (
                      flow_id TEXT PRIMARY KEY,
                      amount REAL NOT NULL,
                      occurred_at TEXT NOT NULL,
                      effective_after_ts TEXT NOT NULL DEFAULT '',
                      session_date TEXT NOT NULL,
                      source TEXT NOT NULL DEFAULT 'manual',
                      note TEXT NOT NULL DEFAULT '',
                      consumed_at TEXT,
                      consumed_mark_ts TEXT);
                ''')
            existing_idx = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
            if not {
                'idx_intents_broker_id',
                'idx_intents_state_created',
                'idx_broker_orders_asset',
                'idx_external_flows_unconsumed',
            }.issubset(existing_idx):
                c.executescript('''
                    CREATE INDEX IF NOT EXISTS idx_intents_broker_id ON intents(broker_id);
                    CREATE INDEX IF NOT EXISTS idx_intents_state_created ON intents(state, created_at);
                    CREATE INDEX IF NOT EXISTS idx_broker_orders_asset ON broker_orders(asset);
                    CREATE INDEX IF NOT EXISTS idx_external_flows_unconsumed ON external_flows(consumed_at, occurred_at);
                ''')

    def connect(self):
        if getattr(self, 'readonly', False):
            c = sqlite3.connect(f'file:{self.path.as_posix()}?mode=ro', uri=True, timeout=30.0, factory=ClosingConnection)
        else:
            c = sqlite3.connect(self.path, timeout=30.0, factory=ClosingConnection)
        c.row_factory = sqlite3.Row
        c.execute('PRAGMA busy_timeout=30000')
        return c

    @contextmanager
    def transaction(self, max_attempts=5):
        c = self.connect()
        try:
            for attempt in range(max(1, int(max_attempts))):
                try:
                    c.execute('BEGIN IMMEDIATE')
                    break
                except sqlite3.OperationalError as exc:
                    msg = str(exc).lower()
                    if ('locked' in msg or 'busy' in msg) and attempt + 1 < max_attempts:
                        time.sleep(min(2.0, 0.05 * (2 ** attempt)) + random.uniform(0.0, 0.05))
                        continue
                    raise
            yield c
            c.commit()
        except BaseException:
            try:
                c.rollback()
            except Exception:
                pass
            raise
        finally:
            c.close()

    def set(self, key, value):
        with self.transaction() as c:
            c.execute('INSERT OR REPLACE INTO state VALUES (?,?)', (key, json.dumps(value)))

    def get(self, key, default=None):
        with self.connect() as c:
            row = c.execute('SELECT value FROM state WHERE key=?', (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def record(self, event_id, kind, payload):
        with self.transaction() as c:
            c.execute('INSERT OR IGNORE INTO events VALUES (?,?,?,?)',
                      (event_id, kind, json.dumps(payload), utcnow()))

    def record_external_flow(
        self,
        amount,
        flow_id=None,
        occurred_at=None,
        session_date=None,
        source='manual',
        note='',
        raise_on_duplicate=False,
    ):
        """Record a dated, idempotent external cash flow event in `external_flows` + audit `events`."""
        try:
            amt = float(amount)
        except (TypeError, ValueError) as exc:
            raise ValueError('External flow amount must be finite numeric') from exc
        if not math.isfinite(amt):
            raise ValueError('External flow amount must be finite numeric')
        if flow_id is None:
            fid = f'flow-{uuid.uuid4().hex}'
        else:
            fid = str(flow_id).strip()
            if not fid:
                raise ValueError('flow_id must be a non-empty string')

        if occurred_at is not None:
            occ_iso = normalize_utc_iso(occurred_at)
            eff_after = occ_iso
        else:
            occ_iso = normalize_utc_iso(utcnow())
            eff_after = ''

        if session_date is not None and str(session_date).strip():
            sess_d = str(session_date).strip()[:10]
        else:
            sess_d = parse_timestamp(occ_iso).astimezone(ZoneInfo('America/New_York')).date().isoformat()

        ev_id = fid if fid.startswith('flow:') else ('flow:' + fid)
        src_s = str(source or 'manual')
        note_s = str(note or '')

        with self.transaction() as c:
            existing = c.execute(
                'SELECT flow_id, amount, occurred_at, session_date, source, note, consumed_at, consumed_mark_ts '
                'FROM external_flows WHERE flow_id=?',
                (fid,),
            ).fetchone()
            if existing is not None:
                if raise_on_duplicate:
                    raise ValueError(f'Flow already recorded: {fid}')
                return {
                    'recorded': False,
                    'duplicate': True,
                    'flow_id': existing['flow_id'],
                    'amount': float(existing['amount']),
                    'occurred_at': existing['occurred_at'],
                    'session_date': existing['session_date'],
                    'source': existing['source'],
                    'note': existing['note'],
                    'consumed_at': existing['consumed_at'],
                    'consumed_mark_ts': existing['consumed_mark_ts'],
                }
            ev_existing = c.execute('SELECT payload, observed_at FROM events WHERE event_id=?', (ev_id,)).fetchone()
            if ev_existing is not None:
                if raise_on_duplicate:
                    raise ValueError(f'Flow already recorded: {fid}')
                try:
                    ev_pay = json.loads(ev_existing['payload'])
                except Exception:
                    ev_pay = {}
                return {
                    'recorded': False,
                    'duplicate': True,
                    'flow_id': fid,
                    'amount': float(ev_pay.get('amount', amt)),
                    'occurred_at': ev_pay.get('occurred_at') or ev_existing['observed_at'],
                    'session_date': ev_pay.get('session_date') or sess_d,
                    'source': ev_pay.get('source') or src_s,
                    'note': ev_pay.get('note') or note_s,
                    'consumed_at': None,
                    'consumed_mark_ts': None,
                }
            c.execute(
                'INSERT INTO external_flows(flow_id, amount, occurred_at, effective_after_ts, session_date, source, note, consumed_at, consumed_mark_ts) '
                'VALUES (?,?,?,?,?,?,?,NULL,NULL)',
                (fid, amt, occ_iso, eff_after, sess_d, src_s, note_s),
            )
            c.execute(
                'INSERT OR IGNORE INTO events VALUES (?,?,?,?)',
                (
                    ev_id,
                    'external_flow',
                    json.dumps({
                        'flow_id': fid,
                        'amount': amt,
                        'occurred_at': occ_iso,
                        'session_date': sess_d,
                        'source': src_s,
                        'note': note_s,
                    }),
                    occ_iso,
                ),
            )
        return {
            'recorded': True,
            'duplicate': False,
            'flow_id': fid,
            'amount': amt,
            'occurred_at': occ_iso,
            'session_date': sess_d,
            'source': src_s,
            'note': note_s,
            'consumed_at': None,
            'consumed_mark_ts': None,
        }

    def list_external_flows(self, unconsumed_only=False):
        with self.connect() as c:
            tbl = c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='external_flows'").fetchone()
            if not tbl:
                return []
            if unconsumed_only:
                rows = c.execute(
                    'SELECT * FROM external_flows WHERE consumed_at IS NULL ORDER BY occurred_at ASC, rowid ASC'
                ).fetchall()
            else:
                rows = c.execute('SELECT * FROM external_flows ORDER BY occurred_at ASC, rowid ASC').fetchall()
        return [dict(r) for r in rows]

    def intent(self, ref_id):
        with self.connect() as c:
            row = c.execute('SELECT * FROM intents WHERE ref_id=?', (ref_id,)).fetchone()
        return dict(row) if row else None

    def reserve(self, intent, decision):
        with self.transaction() as c:
            c.execute('INSERT INTO intents VALUES (?,?,?,?,?,?,?,?)',
                      (intent.ref_id, json.dumps(intent.to_dict()), 'reserved', None,
                       decision.cash_reservation, decision.risk_reservation, utcnow(), utcnow()))

    def update_intent(self, ref_id, state, broker_id=None, *, correction=False):
        with self.transaction() as c:
            self._update_intent_in_tx(c, ref_id, state, broker_id=broker_id, correction=correction)

    @staticmethod
    def _update_intent_in_tx(c, ref_id, state, broker_id=None, *, correction=False, allow_fill_promotion=False):
        existing = c.execute('SELECT state, broker_id FROM intents WHERE ref_id=?', (ref_id,)).fetchone()
        if not existing:
            return
        old_state = str(existing['state'] or '')
        old_s = old_state.strip().lower()
        new_state = str(state or 'unknown')
        new_s = new_state.strip().lower()
        now_s = utcnow()
        if not correction:
            if old_s in TERMINAL and new_s not in TERMINAL:
                # Monotonic invariant: never regress a terminal intent back to non-terminal on stale updates.
                if broker_id is not None:
                    c.execute(
                        'UPDATE intents SET broker_id=COALESCE(broker_id, ?), updated_at=? WHERE ref_id=?',
                        (broker_id, now_s, ref_id),
                    )
                return
            if old_s == 'filled' and new_s in (_CANCEL_LIKE_STATES | _PARTIAL_CANCEL_STATES):
                # Filled is terminal-absorbing against non-correction cancel/reject/fail/expire updates.
                eff_bid = broker_id or existing['broker_id']
                if broker_id is not None:
                    c.execute(
                        'UPDATE intents SET broker_id=COALESCE(broker_id, ?), updated_at=? WHERE ref_id=?',
                        (broker_id, now_s, ref_id),
                    )
                c_digest = hashlib.sha256(
                    f'intent:{ref_id}:{eff_bid}:{old_s}:{new_s}'.encode('utf-8')
                ).hexdigest()[:16]
                c.execute(
                    'INSERT OR IGNORE INTO events VALUES (?,?,?,?)',
                    (
                        f'order_contradiction:intent:{ref_id}:{c_digest}',
                        'order_state_contradiction',
                        json.dumps({
                            'broker_id': eff_bid,
                            'ref_id': ref_id,
                            'stored_state': old_state,
                            'incoming_state': new_state,
                            'resolution': 'preserved_filled',
                            'reason': 'filled_intent_terminal_absorbing',
                        }),
                        now_s,
                    ),
                )
                return
            if old_s in (_CANCEL_LIKE_STATES | _PARTIAL_CANCEL_STATES) and new_s == 'filled' and not allow_fill_promotion:
                # Direct update_intent promotion from cancel-like to filled still allowed only when explicitly requested
                # or via broker_order fill evidence; allow_fill_promotion handles reconciled fills.
                pass
        is_term = new_s in TERMINAL
        c.execute(
            'UPDATE intents SET state=?,broker_id=COALESCE(?,broker_id),'
            'cash=CASE WHEN ? THEN 0 ELSE cash END,'
            'risk=CASE WHEN ? THEN 0 ELSE risk END,updated_at=? WHERE ref_id=?',
            (new_state, broker_id, is_term, is_term, now_s, ref_id),
        )

    def record_skipped_intent(self, ref_id, symbol, asset='option', reason='walk_away'):
        now_s = utcnow()
        payload = json.dumps({'ref_id': ref_id, 'symbol': symbol, 'asset': asset, 'effect': 'open', 'skip_reason': reason})
        with self.transaction() as c:
            c.execute(
                'INSERT OR IGNORE INTO intents VALUES (?,?,?,?,?,?,?,?)',
                (ref_id, payload, 'skipped', None, 0.0, 0.0, now_s, now_s),
            )

    def broker_order(self, asset, order, *, correction=False):
        """Record broker order snapshot with execution-level merge BEFORE any state transition,
        venue-timestamp ordering, terminal-to-terminal fill protection, and contradiction logging (C05)."""
        oid = order['id']
        ref_id = order.get('ref_id')
        incoming_state = str(order.get('state') or 'unknown')

        with self.transaction() as c:
            existing_row = c.execute(
                'SELECT payload, ref_id FROM broker_orders WHERE broker_id=?',
                (oid,),
            ).fetchone()
            old_payload = None
            old_state = None
            if existing_row is not None:
                try:
                    old_payload = json.loads(existing_row['payload'])
                    old_state = str(old_payload.get('state') or '') if isinstance(old_payload, dict) else None
                except Exception:
                    old_payload = None
                    old_state = None
                if not ref_id and existing_row['ref_id']:
                    ref_id = existing_row['ref_id']

            intent_row = c.execute(
                'SELECT ref_id, state, payload FROM intents WHERE broker_id=? OR ref_id=?',
                (oid, ref_id),
            ).fetchone()
            intent_state = ''
            intent_qty = None
            if intent_row is not None:
                ref_id = intent_row['ref_id']
                intent_state = str(intent_row['state'] or '')
                try:
                    intent_pay = json.loads(intent_row['payload'])
                    if isinstance(intent_pay, dict):
                        intent_qty = _safe_decimal(intent_pay.get('quantity'))
                except Exception:
                    intent_qty = None

            prior_state = old_state if old_state else (intent_state if intent_state.strip().lower() in TERMINAL else None)
            old_s = str(prior_state or '').strip().lower()
            inc_s = incoming_state.strip().lower()

            # Step 1: Preview-merge immutable executions FIRST to compute authoritative executed quantity
            preview_merged, _, _ = _merge_order_payload(old_payload, order, incoming_state, False, correction=correction)
            cum_exec_qty, exec_count = _compute_execution_qty(preview_merged)
            inc_exec_qty, inc_exec_count = _compute_execution_qty(order)

            order_qty = (
                _safe_decimal(order.get('quantity'))
                or _safe_decimal((old_payload or {}).get('quantity'))
                or intent_qty
            )

            # Step 2: Compare reliable venue sequence / timestamp ordering
            old_venue_ts = _extract_venue_timestamp(old_payload)
            inc_venue_ts = _extract_venue_timestamp(order)
            old_seq = _extract_venue_sequence(old_payload)
            inc_seq = _extract_venue_sequence(order)

            if old_seq is not None and inc_seq is not None:
                is_older_snapshot = inc_seq < old_seq
                is_strictly_newer = inc_seq > old_seq
            elif old_venue_ts is not None and inc_venue_ts is not None:
                is_older_snapshot = inc_venue_ts < old_venue_ts
                is_strictly_newer = inc_venue_ts > old_venue_ts
            else:
                is_older_snapshot = False
                is_strictly_newer = False

            # Step 3: Resolve effective state with terminal-to-terminal fill protection & contradiction detection
            regressed = False
            contradiction_info = None
            allow_fill_promotion = False
            effective_state = incoming_state

            if not correction:
                full_exec_covered = bool(order_qty is not None and order_qty > 0 and cum_exec_qty >= order_qty)
                if full_exec_covered and inc_s in (_CANCEL_LIKE_STATES | _PARTIAL_CANCEL_STATES):
                    effective_state = 'filled'
                    regressed = True
                    allow_fill_promotion = True
                    contradiction_info = {
                        'resolution': 'preserved_filled',
                        'reason': 'immutable_executions_cover_full_quantity',
                    }
                elif old_s == 'filled' and inc_s in (_CANCEL_LIKE_STATES | _PARTIAL_CANCEL_STATES):
                    effective_state = prior_state or 'filled'
                    regressed = True
                    contradiction_info = {
                        'resolution': 'preserved_filled',
                        'reason': (
                            'older_cancel_snapshot_after_filled'
                            if is_older_snapshot
                            else 'filled_is_terminal_absorbing'
                        ),
                    }
                elif old_s in (_CANCEL_LIKE_STATES | _PARTIAL_CANCEL_STATES) and inc_s == 'filled':
                    if is_older_snapshot and (not full_exec_covered) and inc_exec_qty <= 0:
                        effective_state = prior_state
                        regressed = True
                        contradiction_info = {
                            'resolution': 'preserved_newer_cancel',
                            'reason': 'older_filled_without_executions_after_cancel',
                        }
                    else:
                        effective_state = 'filled'
                        regressed = False
                        allow_fill_promotion = True
                        contradiction_info = {
                            'resolution': 'promoted_to_filled',
                            'reason': 'fill_evidence_overrides_prior_cancel',
                        }
                elif old_s in TERMINAL and inc_s not in TERMINAL:
                    effective_state = prior_state
                    regressed = True
                elif old_s in TERMINAL and inc_s in TERMINAL and old_s != inc_s:
                    if {old_s, inc_s} == _CANCEL_EQUIV_PAIR:
                        effective_state = prior_state if is_older_snapshot else incoming_state
                        regressed = is_older_snapshot
                    elif is_older_snapshot:
                        effective_state = prior_state
                        regressed = True
                        contradiction_info = {
                            'resolution': 'preserved_newer_terminal',
                            'reason': 'incoming_snapshot_older_than_stored_terminal',
                        }
                    elif old_s in _PARTIAL_CANCEL_STATES and inc_s in _CANCEL_LIKE_STATES and cum_exec_qty > 0:
                        effective_state = prior_state
                        regressed = True
                    elif is_strictly_newer:
                        effective_state = incoming_state
                        regressed = False
                        contradiction_info = {
                            'resolution': 'accepted_newer_terminal',
                            'reason': 'conflicting_terminal_states',
                        }
                    else:
                        effective_state = prior_state
                        regressed = True
                        contradiction_info = {
                            'resolution': 'preserved_existing_terminal',
                            'reason': 'conflicting_terminal_states',
                        }
                elif old_s not in TERMINAL and inc_s in (_CANCEL_LIKE_STATES | _PARTIAL_CANCEL_STATES) and is_older_snapshot and cum_exec_qty > 0:
                    effective_state = prior_state or incoming_state
                    regressed = bool(prior_state)
                    contradiction_info = {
                        'resolution': 'preserved_newer_non_terminal_with_fills',
                        'reason': 'older_cancel_snapshot_predates_fills',
                    }

            # Step 4: Derive authoritative cumulative_quantity from merged executions & monotonic progress
            old_cum = _safe_decimal((old_payload or {}).get('cumulative_quantity')) or Decimal('0')
            inc_cum = _safe_decimal(order.get('cumulative_quantity')) or Decimal('0')
            if correction:
                authoritative_cum = (
                    max(cum_exec_qty, inc_cum)
                    if exec_count > 0
                    else _safe_decimal(order.get('cumulative_quantity'))
                )
            elif exec_count > 0 or old_cum > 0 or inc_cum > 0:
                authoritative_cum = max(cum_exec_qty, old_cum, inc_cum)
            else:
                authoritative_cum = _safe_decimal(order.get('cumulative_quantity'))

            merged_order, top_changes, leg_changes = _merge_order_payload(
                old_payload,
                order,
                effective_state,
                regressed,
                correction=correction,
                authoritative_cum_qty=authoritative_cum,
            )

            now_s = utcnow()
            all_exec_changes = []
            for chg_kind, eid_s, ex_obj in top_changes:
                all_exec_changes.append((chg_kind, eid_s, ex_obj))
            for chg_kind, eid_s, ex_obj in leg_changes:
                all_exec_changes.append((chg_kind, eid_s, ex_obj))

            # Always record immutable executions and delayed fee/detail updates BEFORE any fast-return check!
            symbol = merged_order.get('symbol') or merged_order.get('chain_symbol')
            mult = merged_order.get('trade_value_multiplier', '1')
            for chg_kind, eid_s, ex_obj in all_exec_changes:
                payload = {
                    **ex_obj,
                    'order_id': oid,
                    'asset': asset,
                    'symbol': symbol,
                    'ref_id': ref_id,
                    'trade_value_multiplier': mult,
                }
                c.execute(
                    'INSERT OR IGNORE INTO events VALUES (?,?,?,?)',
                    ('fill:' + asset + ':' + eid_s, 'broker_fill', json.dumps(payload), now_s),
                )
                if chg_kind == 'update':
                    upd_digest = hashlib.sha256(
                        json.dumps(payload, sort_keys=True, separators=(',', ':'), default=str).encode('utf-8')
                    ).hexdigest()[:16]
                    c.execute(
                        'INSERT OR IGNORE INTO events VALUES (?,?,?,?)',
                        (
                            f'fill_update:{asset}:{eid_s}:{upd_digest}',
                            'broker_fill_update',
                            json.dumps(payload),
                            now_s,
                        ),
                    )

            # Ensure INSERT OR IGNORE covers all incoming immutable execution IDs too.
            incoming_execs = list(order.get('executions') or [])
            for leg in (order.get('legs') or []):
                if isinstance(leg, dict):
                    for ex in (leg.get('executions') or []):
                        if isinstance(ex, dict):
                            incoming_execs.append({
                                **ex,
                                'option_id': leg.get('option_id'),
                                'side': leg.get('side'),
                                'position_effect': leg.get('position_effect'),
                            })
            for ex in incoming_execs:
                if isinstance(ex, dict) and ex.get('id'):
                    payload = {
                        **ex,
                        'order_id': oid,
                        'asset': asset,
                        'symbol': symbol,
                        'ref_id': ref_id,
                        'trade_value_multiplier': mult,
                    }
                    c.execute(
                        'INSERT OR IGNORE INTO events VALUES (?,?,?,?)',
                        ('fill:' + asset + ':' + str(ex['id']), 'broker_fill', json.dumps(payload), now_s),
                    )

            if contradiction_info is not None:
                c_payload = {
                    'broker_id': oid,
                    'ref_id': ref_id,
                    'asset': asset,
                    'stored_state': prior_state,
                    'incoming_state': incoming_state,
                    'effective_state': effective_state,
                    'stored_venue_ts': old_venue_ts.isoformat() if old_venue_ts is not None else None,
                    'incoming_venue_ts': inc_venue_ts.isoformat() if inc_venue_ts is not None else None,
                    'cum_exec_qty': _format_decimal_qty(cum_exec_qty),
                    'incoming_exec_count': inc_exec_count,
                    'order_qty': _format_decimal_qty(order_qty) if order_qty is not None else None,
                    **contradiction_info,
                }
                c_digest = hashlib.sha256(
                    json.dumps(c_payload, sort_keys=True, separators=(',', ':'), default=str).encode('utf-8')
                ).hexdigest()[:16]
                c.execute(
                    'INSERT OR IGNORE INTO events VALUES (?,?,?,?)',
                    (
                        f'order_contradiction:{oid}:{c_digest}',
                        'order_state_contradiction',
                        json.dumps(c_payload),
                        now_s,
                    ),
                )
            elif regressed:
                c.execute(
                    'INSERT OR IGNORE INTO events VALUES (?,?,?,?)',
                    (
                        f'order_regression_blocked:{oid}:{incoming_state}:{prior_state}',
                        'order_state_regression_blocked',
                        json.dumps({
                            'broker_id': oid,
                            'ref_id': ref_id,
                            'asset': asset,
                            'terminal_state': prior_state,
                            'rejected_incoming_state': incoming_state,
                        }),
                        now_s,
                    ),
                )

            if correction and prior_state and prior_state != effective_state:
                corr_digest = hashlib.sha256(
                    f'{oid}:{prior_state}:{effective_state}:{now_s}'.encode('utf-8')
                ).hexdigest()[:16]
                c.execute(
                    'INSERT OR IGNORE INTO events VALUES (?,?,?,?)',
                    (
                        f'order_correction:{oid}:{corr_digest}',
                        'order_state_correction',
                        json.dumps({
                            'broker_id': oid,
                            'ref_id': ref_id,
                            'asset': asset,
                            'prior_state': prior_state,
                            'corrected_state': effective_state,
                            'cum_exec_qty': _format_decimal_qty(cum_exec_qty),
                        }),
                        now_s,
                    ),
                )

            # Only skip rewriting broker_orders when nothing changed at all (after executions were merged/checked!)
            payload_unchanged = (old_payload is not None and merged_order == old_payload and (existing_row['ref_id'] == ref_id))
            intent_unchanged = (intent_row is None) or (str(intent_row['state'] or '') == effective_state)
            if not payload_unchanged or not existing_row:
                c.execute(
                    'INSERT OR REPLACE INTO broker_orders VALUES (?,?,?,?,?)',
                    (oid, ref_id, asset, json.dumps(merged_order), now_s),
                )
            if ref_id and not intent_unchanged:
                self._update_intent_in_tx(
                    c,
                    ref_id,
                    effective_state,
                    broker_id=oid,
                    correction=correction,
                    allow_fill_promotion=allow_fill_promotion,
                )

    def pending(self):
        placeholders = ','.join('?' for _ in TERMINAL)
        with self.connect() as c:
            rows = c.execute(f'SELECT * FROM intents WHERE state NOT IN ({placeholders})', tuple(TERMINAL)).fetchall()
        return [dict(r) for r in rows]

    def unresolved(self):
        return [r for r in self.pending() if r['state'] in ('submitting', 'unknown', 'reserved')]

    def model(self, version):
        with self.connect() as c:
            row = c.execute('SELECT status,report FROM model_registry WHERE version=?', (version,)).fetchone()
        return {'status': row[0], 'report': json.loads(row[1])} if row else None

    def register_model(self, version, status, report):
        with self.transaction() as c:
            c.execute('INSERT OR REPLACE INTO model_registry VALUES (?,?,?)',
                      (version, status, json.dumps(report)))
