"""Flow-adjusted equity tracking, independent latched halts, and atomic external flows."""
from datetime import datetime, timezone
import json
import math
import re as _re
from zoneinfo import ZoneInfo

from .types import normalize_utc_iso, utcnow

# Canonical release authorities for independent latched halt reasons (C01)
HALT_AUTHORITIES = frozenset({
    'operator',
    'risk_daily',
    'risk_weekly',
    'risk_drawdown',
    'legacy_writer',
    'system',
})

_LEGACY_REASON_TO_KEY = {
    'day_pnl limit exceeded': ('risk_daily', 'risk_daily'),
    'week_pnl limit exceeded': ('risk_weekly', 'risk_weekly'),
    'Peak drawdown limit exceeded': ('risk_drawdown', 'risk_drawdown'),
}


def summarize_halt_reasons(halt_reasons):
    """Derive backward-compatible `halt` summary dict from active independent `halt_reasons`.

    Returns None ONLY when `halt_reasons` is completely empty.
    """
    if not isinstance(halt_reasons, dict) or not halt_reasons:
        return None
    ordered_keys = sorted(halt_reasons.keys(), key=lambda k: (0 if k == 'operator' else 1, k))
    reasons = []
    authorities = set()
    latched_times = []
    operator_reason = None
    for k in ordered_keys:
        entry = halt_reasons.get(k)
        if not isinstance(entry, dict):
            continue
        r_text = str(entry.get('reason') or k)
        auth = str(entry.get('authority') or k)
        latched = str(entry.get('latched_at') or '')
        reasons.append(r_text)
        authorities.add(auth)
        if latched:
            latched_times.append(latched)
        if (k == 'operator' or auth == 'operator') and operator_reason is None:
            operator_reason = r_text
    if not reasons:
        return None
    summary = {
        'at': max(latched_times) if latched_times else utcnow(),
        'reasons': reasons,
        'authorities': sorted(authorities),
        'active_keys': ordered_keys,
    }
    if operator_reason is not None:
        summary['reason'] = operator_reason
    return summary


def load_halt_reasons(raw_halt_reasons, raw_legacy_halt):
    """Reconcile stored `halt_reasons` dict with any legacy direct `halt` state write."""
    reasons_map = {}
    if isinstance(raw_halt_reasons, dict):
        for k, v in raw_halt_reasons.items():
            if isinstance(v, dict) and v.get('reason'):
                reasons_map[str(k)] = dict(v)

    if isinstance(raw_legacy_halt, dict):
        # Migrate legacy manual operator halt ('reason' singular) if not already tracked in halt_reasons
        if 'reason' in raw_legacy_halt and 'operator' not in reasons_map:
            reasons_map['operator'] = {
                'reason': str(raw_legacy_halt.get('reason') or 'Operator halt'),
                'authority': 'operator',
                'latched_at': str(raw_legacy_halt.get('at') or utcnow()),
                'detail': {'migrated_from': 'legacy_halt'},
            }
        # Migrate legacy auto-halt list only if halt_reasons has never been populated AND halt has a timestamp
        if not reasons_map and isinstance(raw_legacy_halt.get('reasons'), (list, tuple)) and raw_legacy_halt.get('at'):
            latched_at = str(raw_legacy_halt.get('at') or utcnow())
            for r_item in raw_legacy_halt['reasons']:
                r_str = str(r_item)
                key, auth = _LEGACY_REASON_TO_KEY.get(r_str, ('legacy_writer', 'legacy_writer'))
                reasons_map[key] = {
                    'reason': r_str,
                    'authority': auth,
                    'latched_at': latched_at,
                    'detail': {'migrated_from': 'legacy_halt'},
                }
    return reasons_map


def _state_get_tx(c, key, default=None):
    row = c.execute('SELECT value FROM state WHERE key=?', (key,)).fetchone()
    return json.loads(row[0]) if row else default


def _state_set_tx(c, key, value):
    c.execute('INSERT OR REPLACE INTO state VALUES (?,?)', (key, json.dumps(value)))


def get_halt_reasons(ledger):
    """Return active independent latched halt reasons from ledger."""
    if hasattr(ledger, 'connect'):
        with ledger.connect() as c:
            raw_hr = _state_get_tx(c, 'halt_reasons', None)
            raw_h = _state_get_tx(c, 'halt', None)
    else:
        raw_hr = ledger.get('halt_reasons')
        raw_h = ledger.get('halt')
    return load_halt_reasons(raw_hr, raw_h)


def set_halt_reason(ledger, reason_key, reason, *, authority=None, latched_at=None, detail=None):
    """Atomically latch an independent halt reason without disturbing other active reasons."""
    key = str(reason_key or '').strip()
    if not key:
        raise ValueError('reason_key is required')
    auth = str(authority or key).strip()
    ts = normalize_utc_iso(latched_at) if latched_at else utcnow()
    det = dict(detail or {})

    def _apply(raw_hr, raw_h):
        reasons_map = load_halt_reasons(raw_hr, raw_h)
        prev = reasons_map.get(key)
        preserved_at = prev.get('latched_at') if (isinstance(prev, dict) and prev.get('latched_at')) else ts
        reasons_map[key] = {
            'reason': str(reason or key),
            'authority': auth,
            'latched_at': preserved_at,
            'detail': det,
        }
        summary = summarize_halt_reasons(reasons_map)
        return reasons_map, summary

    if hasattr(ledger, 'transaction'):
        with ledger.transaction() as c:
            reasons_map, summary = _apply(_state_get_tx(c, 'halt_reasons'), _state_get_tx(c, 'halt'))
            _state_set_tx(c, 'halt_reasons', reasons_map)
            _state_set_tx(c, 'halt', summary)
            c.execute(
                'INSERT OR IGNORE INTO events VALUES (?,?,?,?)',
                (
                    f'halt_latched:{key}:{ts}',
                    'halt_reason_latched',
                    json.dumps({'reason_key': key, 'entry': reasons_map[key], 'halt': summary}),
                    ts,
                ),
            )
    else:
        reasons_map, summary = _apply(ledger.get('halt_reasons'), ledger.get('halt'))
        ledger.set('halt_reasons', reasons_map)
        ledger.set('halt', summary)
    return {'reason_key': key, 'halt_reasons': reasons_map, 'halt': summary}


def set_operator_halt(ledger, reason='Operator halt', *, latched_at=None, detail=None):
    """Latch an operator halt independent of automated risk halts."""
    return set_halt_reason(
        ledger,
        'operator',
        str(reason or 'Operator halt'),
        authority='operator',
        latched_at=latched_at,
        detail=detail,
    )


def clear_halt_reason(
    ledger,
    reason_key,
    authority='operator',
    *,
    cleared_at=None,
    detail=None,
    reset_anchor_equity=None,
):
    """Release a single latched halt reason if caller holds matching release authority.

    - `operator` halt can ONLY be released by `authority='operator'`.
    - Risk halts (`risk_daily`, `risk_weekly`, `risk_drawdown`, etc.) can be released by their
      own authority OR by `authority='operator'`.
    - Other active halt reasons remain latched; `halt` becomes None ONLY when `halt_reasons` is empty.
    - Never erases flow-adjusted historical `peak` (HWM); optional `reset_anchor_equity` only
      sets a separate `risk_restart_peak` when releasing `risk_drawdown` with operator authority.
    """
    key = str(reason_key or '').strip()
    if not key:
        raise ValueError('reason_key is required')
    auth = str(authority or '').strip()
    if not auth:
        raise ValueError('authority is required to clear a halt reason')
    ts = normalize_utc_iso(cleared_at) if cleared_at else utcnow()

    def _apply(raw_hr, raw_h, raw_marks):
        reasons_map = load_halt_reasons(raw_hr, raw_h)
        if key not in reasons_map:
            summary = summarize_halt_reasons(reasons_map)
            return False, None, reasons_map, summary, raw_marks
        entry = reasons_map[key]
        req_auth = str(entry.get('authority') or key)
        if req_auth == 'operator' and auth != 'operator':
            raise PermissionError(
                f"Authority '{auth}' cannot release operator halt '{key}' (requires 'operator')"
            )
        if auth not in (req_auth, 'operator'):
            raise PermissionError(
                f"Authority '{auth}' cannot release halt reason '{key}' (requires '{req_auth}' or 'operator')"
            )
        removed = reasons_map.pop(key)
        summary = summarize_halt_reasons(reasons_map)
        updated_marks = raw_marks
        if (
            key == 'risk_drawdown'
            and auth == 'operator'
            and reset_anchor_equity is not None
            and isinstance(raw_marks, dict)
        ):
            eq_v = float(reset_anchor_equity)
            if not math.isfinite(eq_v) or eq_v <= 0.0:
                raise ValueError('reset_anchor_equity must be finite and positive')
            updated_marks = dict(raw_marks)
            # Preserve historical peak / HWM intact; track operator risk restart separately.
            updated_marks['historical_hwm'] = max(
                float(updated_marks.get('historical_hwm') or 0.0),
                float(updated_marks.get('peak') or 0.0),
            )
            updated_marks['risk_restart_peak'] = round(eq_v, 4)
            updated_marks['risk_restart_at'] = ts
        return True, removed, reasons_map, summary, updated_marks

    if hasattr(ledger, 'transaction'):
        with ledger.transaction() as c:
            raw_hr = _state_get_tx(c, 'halt_reasons')
            raw_h = _state_get_tx(c, 'halt')
            raw_marks = _state_get_tx(c, 'risk_marks')
            cleared, removed, reasons_map, summary, updated_marks = _apply(raw_hr, raw_h, raw_marks)
            _state_set_tx(c, 'halt_reasons', reasons_map)
            _state_set_tx(c, 'halt', summary)
            if updated_marks is not raw_marks:
                _state_set_tx(c, 'risk_marks', updated_marks)
            if cleared:
                c.execute(
                    'INSERT OR IGNORE INTO events VALUES (?,?,?,?)',
                    (
                        f'halt_cleared:{key}:{ts}',
                        'halt_reason_cleared',
                        json.dumps({
                            'reason_key': key,
                            'authority': auth,
                            'cleared_entry': removed,
                            'remaining_keys': sorted(reasons_map.keys()),
                            'detail': dict(detail or {}),
                        }),
                        ts,
                    ),
                )
    else:
        cleared, removed, reasons_map, summary, updated_marks = _apply(
            ledger.get('halt_reasons'), ledger.get('halt'), ledger.get('risk_marks')
        )
        ledger.set('halt_reasons', reasons_map)
        ledger.set('halt', summary)
        if updated_marks is not None and updated_marks != ledger.get('risk_marks'):
            ledger.set('risk_marks', updated_marks)
    return {
        'cleared': cleared,
        'reason_key': key,
        'authority': auth,
        'remaining_reasons': reasons_map,
        'halt': summary,
    }


def record_external_flow(
    ledger,
    amount,
    flow_id=None,
    occurred_at=None,
    session_date=None,
    source='manual',
    note='',
    raise_on_duplicate=False,
):
    """Record a dated, idempotent external cash flow on `ledger` (C02)."""
    if hasattr(ledger, 'record_external_flow'):
        return ledger.record_external_flow(
            amount=amount,
            flow_id=flow_id,
            occurred_at=occurred_at,
            session_date=session_date,
            source=source,
            note=note,
            raise_on_duplicate=raise_on_duplicate,
        )
    # Fallback for minimal in-memory mock ledgers without SQLite external_flows table
    amt = float(amount)
    if not math.isfinite(amt):
        raise ValueError('External flow amount must be finite numeric')
    fid = str(flow_id or f'flow-{utcnow()}').strip()
    occ_iso = normalize_utc_iso(occurred_at) if occurred_at is not None else normalize_utc_iso(utcnow())
    eff_after = occ_iso if occurred_at is not None else ''
    sess_d = str(session_date)[:10] if session_date else _parse_iso_utc(occ_iso).astimezone(ZoneInfo('America/New_York')).date().isoformat()
    queue = list(ledger.get('external_flow_queue') or [])
    for item in queue:
        if isinstance(item, dict) and item.get('flow_id') == fid:
            if raise_on_duplicate:
                raise ValueError(f'Flow already recorded: {fid}')
            return {'recorded': False, 'duplicate': True, **item}
    rec = {
        'flow_id': fid,
        'amount': amt,
        'occurred_at': occ_iso,
        'effective_after_ts': eff_after,
        'session_date': sess_d,
        'source': str(source or 'manual'),
        'note': str(note or ''),
        'consumed_at': None,
    }
    queue.append(rec)
    ledger.set('external_flow_queue', queue)
    return {'recorded': True, 'duplicate': False, **rec}


def _compute_and_apply_risk_marks(
    marks,
    halt_reasons_map,
    cfg,
    equity,
    observed_at,
    total_flow,
    cur_opt_val,
    pending_fill_proceeds_usd=0.0,
):
    """Pure deterministic computation for risk_marks and independent latched halt_reasons."""
    from .calendar import is_nyse_holiday, get_nyse_early_close_time

    norm_obs = _re.sub(
        r'\.(\d+)', lambda m: '.' + (m.group(1)[:6]).ljust(6, '0'), str(observed_at).strip()
    ).replace('Z', '+00:00')
    dt = datetime.fromisoformat(norm_obs).astimezone(ZoneInfo('America/New_York'))
    day = dt.date().isoformat()
    week = f'{dt.isocalendar().year}-{dt.isocalendar().week}'
    ec_t = get_nyse_early_close_time(dt.date())
    close_hour = ec_t.hour if ec_t else 16
    close_min = ec_t.minute if ec_t else 0
    is_off_hours = (
        (dt.weekday() >= 5)
        or is_nyse_holiday(dt.date())
        or (dt.hour < 9 or (dt.hour == 9 and dt.minute < 30))
        or (dt.hour > close_hour or (dt.hour == close_hour and dt.minute >= close_min))
    )

    eval_eq = equity
    rolled_day = False
    rolled_week = False

    if marks is None:
        marks = {
            'day': day,
            'week': week,
            'day_start': equity,
            'week_start': equity,
            'peak': equity,
            'historical_hwm': equity,
            'baseline': equity,
            'flows': float(total_flow),
            'last_equity': equity,
            'established_at': observed_at,
        }
        if cur_opt_val is not None:
            marks['rth_options_value'] = cur_opt_val
        anchor_eq = equity
    else:
        marks = dict(marks)
        if 'historical_hwm' not in marks or marks.get('historical_hwm') is None:
            marks['historical_hwm'] = float(marks.get('peak') or equity)

        # Flow-adjust existing prior-period anchors BEFORE rollover comparisons.
        if total_flow != 0.0:
            for key in ('day_start', 'week_start', 'peak', 'historical_hwm', 'baseline'):
                marks[key] = max(0.0, float(marks.get(key) or 0.0) + total_flow)
            if marks.get('risk_restart_peak') is not None:
                marks['risk_restart_peak'] = max(0.0, float(marks['risk_restart_peak']) + total_flow)
            if marks.get('prev_close_equity') is not None:
                marks['prev_close_equity'] = max(0.0, float(marks['prev_close_equity']) + total_flow)
            if marks.get('last_equity') is not None:
                marks['last_equity'] = max(0.0, float(marks['last_equity']) + total_flow)
            marks['flows'] = float(marks.get('flows') or 0.0) + total_flow

        eff_equity = equity
        if not is_off_hours:
            if cur_opt_val is not None:
                marks['rth_options_value'] = cur_opt_val
        elif total_flow == 0.0 and cur_opt_val is not None:
            if marks.get('rth_options_value') is not None:
                # Freeze closed-OPRA (16:00-09:30 ET / weekend / holiday) theoretical option mark swings
                eff_equity = equity - (cur_opt_val - float(marks['rth_options_value']))
            else:
                marks['rth_options_value'] = cur_opt_val

        last_eq = float(marks.get('last_equity', eff_equity) or eff_equity)
        day_anchor = float(marks.get('day_start', last_eq) or last_eq)
        off_hours_loss_guard = max(0.015, float(cfg.get('daily_loss_fraction', 0.03)) * 0.75)
        off_hours_down_mult = 1.0 - off_hours_loss_guard
        is_offhours_step_from_last = abs(eff_equity - last_eq) > last_eq * 0.015
        is_spike_candidate = (
            total_flow == 0.0 and last_eq > 0 and (
                eff_equity > last_eq * 1.035 or eff_equity < last_eq * 0.94 or
                (day_anchor > 0 and eff_equity > day_anchor * 1.08 and last_eq <= day_anchor * 1.04) or
                (is_off_hours and (
                    eff_equity < last_eq * off_hours_down_mult or
                    (
                        day_anchor > 0
                        and is_offhours_step_from_last
                        and (eff_equity > day_anchor * 1.045 or eff_equity < day_anchor * off_hours_down_mult)
                    )
                ))
            )
        )
        if is_spike_candidate:
            prev_cand = float(marks.get('spike_candidate_equity') or 0.0)
            prev_cand_at = marks.get('spike_candidate_at')
            elapsed_s = 0.0
            if prev_cand_at:
                try:
                    prev_dt_utc = _parse_iso_utc(prev_cand_at)
                    if prev_dt_utc is not None:
                        elapsed_s = abs((dt - prev_dt_utc.astimezone(ZoneInfo('America/New_York'))).total_seconds())
                except Exception:
                    elapsed_s = 0.0
            if prev_cand > 0 and prev_cand_at and abs(eff_equity - prev_cand) <= prev_cand * 0.015:
                conf_count = int(marks.get('spike_confirmations') or 0) + 1
            else:
                conf_count = 1
                marks['spike_candidate_at'] = observed_at
            marks['spike_candidate_equity'] = eff_equity
            marks['spike_confirmations'] = conf_count
            req_conf = 4 if is_off_hours else (2 if elapsed_s >= 180.0 else 3)
            offhours_time_ok = (not is_off_hours) or (elapsed_s >= 180.0)
            if conf_count >= req_conf and offhours_time_ok:
                anchor_eq = eff_equity
                marks['spike_confirmations'] = 0
                marks['spike_candidate_at'] = None
            else:
                anchor_eq = last_eq
        else:
            anchor_eq = eff_equity
            marks['spike_confirmations'] = 0
            marks['spike_candidate_equity'] = eff_equity
            marks['spike_candidate_at'] = None

        # SOTA Post-Fill Settlement-Lag Guard (Dec 7, 2026):
        # Broker APIs can briefly decrement sold shares 1-3s before posting cash proceeds, causing
        # a single-tick phantom equity drop equal to the recent sell notional. Require 2 consecutive
        # readings before letting that transient fill-lag artifact latch risk_daily/risk_weekly halts.
        pending_lag_usd = max(0.0, float(pending_fill_proceeds_usd or 0.0))
        drop_from_last = max(0.0, last_eq - eff_equity)
        is_post_fill_lag_artifact = (
            (not is_off_hours)
            and total_flow == 0.0
            and pending_lag_usd > 0.0
            and last_eq > 0.0
            and (0.45 * pending_lag_usd <= drop_from_last <= 1.30 * pending_lag_usd + 20.0)
        )
        if is_post_fill_lag_artifact:
            prev_lag_cand = float(marks.get('fill_lag_candidate_equity') or 0.0)
            if prev_lag_cand > 0.0 and abs(eff_equity - prev_lag_cand) <= max(15.0, prev_lag_cand * 0.02):
                lag_conf = int(marks.get('fill_lag_confirmations') or 0) + 1
            else:
                lag_conf = 1
            marks['fill_lag_candidate_equity'] = eff_equity
            marks['fill_lag_confirmations'] = lag_conf
            marks['fill_lag_guard_triggered_at'] = observed_at
            if lag_conf < 2:
                eval_eq = anchor_eq
            else:
                eval_eq = equity
                marks['fill_lag_confirmations'] = 0
                marks['fill_lag_candidate_equity'] = None
        else:
            marks['fill_lag_confirmations'] = 0
            marks['fill_lag_candidate_equity'] = None
            eval_eq = anchor_eq if is_off_hours else equity

        # C02 fix: on day/week rollover, rollover_anchor/anchor_eq is derived from newly observed
        # already-funded equity — NEVER add total_flow a second time!
        rolled_day = (marks['day'] != day)
        if rolled_day:
            marks['prev_close_equity'] = anchor_eq if anchor_eq == eff_equity else last_eq
            rollover_anchor = (
                eff_equity
                if (not is_off_hours or total_flow != 0.0 or (int(marks.get('spike_confirmations') or 0) >= 2 and not is_spike_candidate))
                else anchor_eq
            )
            marks['day'] = day
            marks['day_start'] = rollover_anchor
            marks['regular_open_anchored'] = None
            if rollover_anchor == eff_equity:
                anchor_eq = eff_equity
                if not is_off_hours:
                    eval_eq = equity
                marks['spike_confirmations'] = 0
                marks['spike_candidate_at'] = None

        rolled_week = (marks['week'] != week)
        if rolled_week:
            marks['week'] = week
            marks['week_start'] = anchor_eq

        is_regular_post_open = (
            (dt.weekday() < 5)
            and not is_nyse_holiday(dt.date())
            and ((dt.hour == 9 and dt.minute >= 35) or (10 <= dt.hour < close_hour) or (dt.hour == close_hour and dt.minute < close_min))
        )
        prev_close_eq = float(marks.get('prev_close_equity') or 0.0)
        if is_regular_post_open and marks.get('regular_open_anchored') != day:
            if total_flow == 0.0 and marks['day_start'] > anchor_eq and (marks['day_start'] - anchor_eq) <= marks['day_start'] * 0.05:
                marks['day_start'] = max(anchor_eq, prev_close_eq) if prev_close_eq > 0 else anchor_eq
            marks['regular_open_anchored'] = day
        elif (
            total_flow == 0.0
            and marks.get('regular_open_anchored') != day
            and prev_close_eq > 0
            and marks['day_start'] > prev_close_eq * 1.015
            and anchor_eq >= prev_close_eq * 0.995
        ):
            marks['day_start'] = min(marks['day_start'], max(prev_close_eq, anchor_eq))

        # C01: NEVER reset week_start or peak on daily rollover (removed stale_halt_self_cleared
        # and removed valid_peak_ceil HWM erasure). Maintain persistent flow-adjusted peak (HWM)!
        marks['peak'] = max(float(marks.get('peak') or 0.0), anchor_eq)
        marks['historical_hwm'] = max(float(marks.get('historical_hwm') or 0.0), marks['peak'])
        if marks.get('risk_restart_peak') is not None:
            marks['risk_restart_peak'] = max(float(marks['risk_restart_peak']), anchor_eq)

    marks['last_equity'] = anchor_eq
    marks['day_pnl'] = eval_eq - marks['day_start']
    marks['week_pnl'] = eval_eq - marks['week_start']
    marks['drawdown'] = max(0.0, marks['peak'] - eval_eq)
    marks['historical_drawdown'] = max(0.0, marks['historical_hwm'] - eval_eq)

    dd_eval_peak = float(marks.get('risk_restart_peak') or marks['peak'])
    dd_eval = max(0.0, dd_eval_peak - eval_eq)

    # C01: Independent latched halt reasons.
    # Calendar resets release ONLY prior-period daily (on new ET day) or prior-period weekly (on new ISO week).
    # Operator halts and drawdown halts are NEVER auto-cleared by risk_marks.
    reasons_map = dict(halt_reasons_map)
    if rolled_day and 'risk_daily' in reasons_map:
        latched_day = str((reasons_map['risk_daily'].get('detail') or {}).get('session_day') or '')
        if not latched_day or latched_day < day:
            reasons_map.pop('risk_daily', None)
    if rolled_week and 'risk_weekly' in reasons_map:
        latched_week = str((reasons_map['risk_weekly'].get('detail') or {}).get('session_week') or '')
        if not latched_week or latched_week < week:
            reasons_map.pop('risk_weekly', None)

    def _latch(key, msg, auth, detail_dict):
        prev = reasons_map.get(key)
        preserved_at = prev.get('latched_at') if (isinstance(prev, dict) and prev.get('latched_at')) else observed_at
        reasons_map[key] = {
            'reason': msg,
            'authority': auth,
            'latched_at': preserved_at,
            'detail': detail_dict,
        }

    daily_lim = float(cfg['daily_loss_fraction'])
    weekly_lim = float(cfg['weekly_loss_fraction'])
    dd_lim = float(cfg['drawdown_fraction'])

    if marks['day_start'] > 0 and marks['day_pnl'] <= -marks['day_start'] * daily_lim:
        _latch(
            'risk_daily',
            'day_pnl limit exceeded',
            'risk_daily',
            {'session_day': day, 'day_pnl': round(marks['day_pnl'], 4), 'day_start': round(marks['day_start'], 4), 'limit_fraction': daily_lim},
        )
    if marks['week_start'] > 0 and marks['week_pnl'] <= -marks['week_start'] * weekly_lim:
        _latch(
            'risk_weekly',
            'week_pnl limit exceeded',
            'risk_weekly',
            {'session_week': week, 'week_pnl': round(marks['week_pnl'], 4), 'week_start': round(marks['week_start'], 4), 'limit_fraction': weekly_lim},
        )
    if dd_eval_peak > 0 and dd_eval >= dd_eval_peak * dd_lim:
        _latch(
            'risk_drawdown',
            'Peak drawdown limit exceeded',
            'risk_drawdown',
            {'drawdown': round(dd_eval, 4), 'peak': round(dd_eval_peak, 4), 'historical_hwm': round(marks['historical_hwm'], 4), 'limit_fraction': dd_lim},
        )

    halt_summary = summarize_halt_reasons(reasons_map)
    return marks, reasons_map, halt_summary


def risk_marks(
    ledger,
    cfg,
    equity,
    observed_at,
    external_flow=0.0,
    options_value=None,
    *,
    consume_pending_flows=True,
    _consume_legacy_pending=False,
    pending_fill_proceeds_usd=0.0,
):
    """Update flow-adjusted equity marks and independent latched halts atomically (C01 & C02)."""
    obs_iso_norm = normalize_utc_iso(observed_at)
    explicit_flow = float(external_flow or 0.0)

    def _resolve_opt_val(acct_snap):
        if options_value is not None:
            try:
                return float(options_value)
            except (TypeError, ValueError):
                return None
        if isinstance(acct_snap, dict) and acct_snap.get('options_value') is not None:
            try:
                return float(acct_snap['options_value'])
            except (TypeError, ValueError):
                return None
        return None

    if hasattr(ledger, 'transaction'):
        with ledger.transaction() as c:
            cur_opt_val = _resolve_opt_val(_state_get_tx(c, 'account') if options_value is None else None)
            prior_marks = _state_get_tx(c, 'risk_marks')
            raw_hr = _state_get_tx(c, 'halt_reasons')
            raw_h = _state_get_tx(c, 'halt')
            reasons_map = load_halt_reasons(raw_hr, raw_h)

            queued_flow_sum = 0.0
            consumed_ids = []
            if consume_pending_flows:
                tbl = c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='external_flows'").fetchone()
                if tbl:
                    rows = c.execute(
                        "SELECT flow_id, amount FROM external_flows "
                        "WHERE consumed_at IS NULL AND (effective_after_ts = '' OR effective_after_ts <= ?) "
                        "ORDER BY occurred_at ASC, rowid ASC",
                        (obs_iso_norm,),
                    ).fetchall()
                    for r in rows:
                        queued_flow_sum += float(r['amount'])
                        consumed_ids.append(str(r['flow_id']))

            legacy_flow = 0.0
            if _consume_legacy_pending:
                raw_leg = _state_get_tx(c, 'pending_external_flow', 0.0)
                try:
                    legacy_flow = float(raw_leg or 0.0)
                except (TypeError, ValueError):
                    legacy_flow = 0.0

            total_flow = explicit_flow + queued_flow_sum + legacy_flow
            new_marks, new_reasons, halt_summary = _compute_and_apply_risk_marks(
                prior_marks,
                reasons_map,
                cfg,
                float(equity),
                observed_at,
                total_flow,
                cur_opt_val,
                pending_fill_proceeds_usd=pending_fill_proceeds_usd,
            )

            now_s = utcnow()
            if consumed_ids:
                placeholders = ','.join('?' for _ in consumed_ids)
                c.execute(
                    f'UPDATE external_flows SET consumed_at=?, consumed_mark_ts=? WHERE flow_id IN ({placeholders})',
                    (now_s, obs_iso_norm, *consumed_ids),
                )
                prev_cursor = _state_get_tx(c, 'external_flow_cursor') or {}
                prev_count = int(prev_cursor.get('consumed_count') or 0) if isinstance(prev_cursor, dict) else 0
                _state_set_tx(c, 'external_flow_cursor', {
                    'last_flow_id': consumed_ids[-1],
                    'last_consumed_at': now_s,
                    'last_mark_ts': obs_iso_norm,
                    'last_batch_ids': consumed_ids,
                    'last_batch_amount': round(queued_flow_sum, 4),
                    'consumed_count': prev_count + len(consumed_ids),
                })
            if _consume_legacy_pending and legacy_flow != 0.0:
                _state_set_tx(c, 'pending_external_flow', 0.0)

            _state_set_tx(c, 'halt_reasons', new_reasons)
            _state_set_tx(c, 'halt', halt_summary)
            _state_set_tx(c, 'risk_marks', new_marks)
        return new_marks

    # Non-transactional fallback for simple in-memory mock ledgers
    cur_opt_val = _resolve_opt_val(ledger.get('account') if (options_value is None and hasattr(ledger, 'get')) else None)
    prior_marks = ledger.get('risk_marks')
    reasons_map = load_halt_reasons(ledger.get('halt_reasons'), ledger.get('halt'))
    queued_flow_sum = 0.0
    if consume_pending_flows:
        queue = list(ledger.get('external_flow_queue') or [])
        updated_q = []
        changed_q = False
        now_s = utcnow()
        for item in queue:
            if (
                isinstance(item, dict)
                and item.get('consumed_at') is None
                and (not item.get('effective_after_ts') or str(item['effective_after_ts']) <= obs_iso_norm)
            ):
                queued_flow_sum += float(item.get('amount') or 0.0)
                item = {**item, 'consumed_at': now_s, 'consumed_mark_ts': obs_iso_norm}
                changed_q = True
            updated_q.append(item)
        if changed_q:
            ledger.set('external_flow_queue', updated_q)
    legacy_flow = 0.0
    if _consume_legacy_pending:
        legacy_flow = float(ledger.get('pending_external_flow') or 0.0)
        if legacy_flow != 0.0:
            ledger.set('pending_external_flow', 0.0)
    total_flow = explicit_flow + queued_flow_sum + legacy_flow
    new_marks, new_reasons, halt_summary = _compute_and_apply_risk_marks(
        prior_marks,
        reasons_map,
        cfg,
        float(equity),
        observed_at,
        total_flow,
        cur_opt_val,
        pending_fill_proceeds_usd=pending_fill_proceeds_usd,
    )
    ledger.set('halt_reasons', new_reasons)
    ledger.set('halt', halt_summary)
    ledger.set('risk_marks', new_marks)
    return new_marks


def apply_risk_marks_atomic(
    ledger,
    cfg,
    equity,
    observed_at,
    external_flow=0.0,
    options_value=None,
    *,
    pending_fill_proceeds_usd=0.0,
):
    """Single-transaction update of risk_marks, halt_reasons/halt, and all pending external flows
    (both dated `external_flows` table events and legacy `pending_external_flow` key) for service.py."""
    return risk_marks(
        ledger,
        cfg,
        equity,
        observed_at,
        external_flow=external_flow,
        options_value=options_value,
        consume_pending_flows=True,
        _consume_legacy_pending=True,
        pending_fill_proceeds_usd=pending_fill_proceeds_usd,
    )


def _parse_iso_utc(ts):
    if not ts:
        return None
    try:
        import re
        s = re.sub(r'\.(\d+)', lambda m: '.' + (m.group(1)[:6]).ljust(6, '0'), str(ts).strip())
        if s.endswith(('Z', 'z')):
            s = s[:-1] + '+00:00'
        s = re.sub(r'([+-]\d{2})(\d{2})$', r'\1:\2', s)
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _order_latest_dt(o):
    if not isinstance(o, dict):
        return None
    candidates = []
    for k in ('last_transaction_at', 'updated_at', 'created_at'):
        dt = _parse_iso_utc(o.get(k))
        if dt is not None:
            candidates.append(dt)
    for ex in (o.get('executions') or []):
        if isinstance(ex, dict):
            dt = _parse_iso_utc(ex.get('timestamp'))
            if dt is not None:
                candidates.append(dt)
    for leg in (o.get('legs') or []):
        if isinstance(leg, dict):
            for ex in (leg.get('executions') or []):
                if isinstance(ex, dict):
                    dt = _parse_iso_utc(ex.get('timestamp'))
                    if dt is not None:
                        candidates.append(dt)
    return max(candidates) if candidates else None


def _order_notional(o):
    if not isinstance(o, dict):
        return 0.0
    try:
        qty = float(o.get('cumulative_quantity') or o.get('quantity') or 0.0)
        if qty <= 0:
            qty = float(o.get('quantity') or 0.0)
        px = float(o.get('average_price') or o.get('price') or 0.0)
        mult = 100.0 if (o.get('legs') or o.get('chain_symbol')) else 1.0
        return round(abs(qty * px * mult), 2) if (mult == 100.0 and px < 50.0) else round(abs(qty * px), 2)
    except Exception:
        return 0.0


def detect_external_flow(prev_account, curr_account, recent_orders=None, unresolved_intents=None):
    """Detect brokerage ACH deposits/withdrawals from cash + equity step-changes when holdings are unchanged."""
    if not isinstance(prev_account, dict) or not isinstance(curr_account, dict):
        return 0.0
    if prev_account.get('cash') is None or curr_account.get('cash') is None:
        return 0.0
    if prev_account.get('equity') is None or curr_account.get('equity') is None:
        return 0.0
    if unresolved_intents:
        return 0.0
    prev_pos = {
        str(k): round(float((v or {}).get('quantity') or 0.0), 6)
        for k, v in (prev_account.get('positions') or {}).items()
        if float((v or {}).get('quantity') or 0.0) > 0
    }
    curr_pos = {
        str(k): round(float((v or {}).get('quantity') or 0.0), 6)
        for k, v in (curr_account.get('positions') or {}).items()
        if float((v or {}).get('quantity') or 0.0) > 0
    }
    if prev_pos != curr_pos:
        return 0.0
    prev_opt = {
        str(k): round(float((v or {}).get('quantity') or 0.0), 6)
        for k, v in (prev_account.get('option_positions') or {}).items()
        if float((v or {}).get('quantity') or 0.0) > 0
    }
    curr_opt = {
        str(k): round(float((v or {}).get('quantity') or 0.0), 6)
        for k, v in (curr_account.get('option_positions') or {}).items()
        if float((v or {}).get('quantity') or 0.0) > 0
    }
    if prev_opt != curr_opt:
        return 0.0
    prev_cash = float(prev_account.get('cash') or 0.0)
    curr_cash = float(curr_account.get('cash') or 0.0)
    cash_delta = round(curr_cash - prev_cash, 2)
    if abs(cash_delta) < 50.0:
        return 0.0
    prev_dt = _parse_iso_utc(prev_account.get('observed_at'))
    curr_dt = _parse_iso_utc(curr_account.get('observed_at')) or datetime.now(timezone.utc)
    orders_to_check = list(recent_orders or [])
    if not orders_to_check and isinstance(curr_account.get('orders'), list):
        orders_to_check = list(curr_account.get('orders') or [])
    active_states = {'queued', 'unconfirmed', 'confirmed', 'partially_filled', 'new', 'accepted', 'pending', 'pending_cancelled', 'cancel_requested', 'pending_cancel'}
    if orders_to_check:
        for o in orders_to_check:
            if not isinstance(o, dict):
                continue
            st = str(o.get('state') or '').lower()
            o_dt = _order_latest_dt(o)
            if st in active_states:
                if o_dt is None or (curr_dt - o_dt).total_seconds() <= 900.0:
                    return 0.0
            if st in ('filled', 'partially_filled'):
                if o_dt is not None:
                    if prev_dt is not None and (o_dt - prev_dt).total_seconds() >= -90.0:
                        return 0.0
                    if abs((curr_dt - o_dt).total_seconds()) <= 180.0:
                        return 0.0
                    if abs((curr_dt - o_dt).total_seconds()) <= 900.0:
                        notional = _order_notional(o)
                        if notional > 0 and abs(abs(cash_delta) - notional) <= max(2.50, notional * 0.02):
                            return 0.0
                else:
                    up_ts = str(o.get('last_transaction_at') or o.get('updated_at') or o.get('created_at') or '')
                    prev_obs = str(prev_account.get('observed_at') or '')
                    if up_ts and prev_obs and up_ts >= prev_obs:
                        return 0.0
    prev_unsettled = float(prev_account.get('unsettled_funds') or 0.0)
    curr_unsettled = float(curr_account.get('unsettled_funds') or 0.0)
    unsettled_delta = round(curr_unsettled - prev_unsettled, 2)
    if cash_delta * unsettled_delta < 0 and abs(cash_delta + unsettled_delta) < 50.0:
        return 0.0
    equity_delta = float(curr_account.get('equity') or 0.0) - float(prev_account.get('equity') or 0.0)
    prev_mv = sum(float((v or {}).get('market_value') or 0.0) for v in (prev_account.get('positions') or {}).values()) + sum(
        float((v or {}).get('market_value') or 0.0) for v in (prev_account.get('option_positions') or {}).values()
    )
    curr_mv = sum(float((v or {}).get('market_value') or 0.0) for v in (curr_account.get('positions') or {}).values()) + sum(
        float((v or {}).get('market_value') or 0.0) for v in (curr_account.get('option_positions') or {}).values()
    )
    mv_delta = (curr_mv - prev_mv) if (prev_mv > 0 and curr_mv > 0) else 0.0
    adj_equity_delta = equity_delta - mv_delta
    if cash_delta * adj_equity_delta <= 0:
        return 0.0
    if abs(cash_delta - adj_equity_delta) <= max(25.0, abs(cash_delta) * 0.25):
        return cash_delta
    return 0.0


def summarize_realized(rows):
    gains = [float(r['realized_gain']) for r in rows if r.get('realized_gain') is not None]
    winners = [x for x in gains if x > 0]
    losers = [x for x in gains if x < 0]
    return {
        'closing_events': len(rows),
        'known_pnl_events': len(gains),
        'realized_pnl': sum(gains),
        'gross_gains': sum(winners),
        'gross_losses': sum(losers),
        'profit_factor': sum(winners) / -sum(losers) if losers else None,
        'win_fraction': len(winners) / len(gains) if gains else None,
        'attribution': 'Account-level realized outcomes; excludes unrealized changes and does not attribute inherited gains/losses to a strategy.',
    }
