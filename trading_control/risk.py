"""All live entry decisions pass this deterministic account-wide gate."""
import copy
import json
import logging
import math
from datetime import datetime, timezone, timedelta
from .types import (
    RiskDecision,
    age_seconds,
    compute_config_hash,
    compute_policy_authorization_digest,
    compute_policy_manifest,
    money,
    parse_timestamp,
    TERMINAL,
    utcnow,
    validate_control_config,
)

LOG = logging.getLogger('trading_control.risk')


def reject(reason, *, config_hash='', effective_limits=None, binding_constraint=''):
    return RiskDecision(
        False,
        reason,
        config_hash=str(config_hash or ''),
        effective_limits=dict(effective_limits or {}),
        binding_constraint=str(binding_constraint or ''),
    )


def set_systemic_veto(
    ledger,
    reason,
    *,
    source='quant_worker',
    observed_at=None,
    expires_at=None,
    ttl_seconds=None,
    detail=None,
):
    """Standardized producer helper for writing an expiring account-wide `systemic_veto` (C09)."""
    obs_iso = str(observed_at) if observed_at else utcnow()
    exp_iso = str(expires_at) if expires_at else None
    if exp_iso is None and ttl_seconds is not None:
        obs_dt = parse_timestamp(obs_iso).astimezone(timezone.utc)
        exp_iso = (obs_dt + timedelta(seconds=max(0.0, float(ttl_seconds)))).isoformat()
    payload = {
        'active': True,
        'reason': str(reason or 'Active volatility regime'),
        'source': str(source or 'quant_worker'),
        'observed_at': obs_iso,
        'expires_at': exp_iso,
        'detail': dict(detail or {}),
    }
    ledger.set('systemic_veto', payload)
    if hasattr(ledger, 'record'):
        ledger.record(f'systemic_veto:{obs_iso}', 'systemic_veto_set', payload)
    return payload


def clear_systemic_veto(ledger, *, reason='cleared', cleared_at=None):
    """Clear an active `systemic_veto` cleanly."""
    ts = str(cleared_at) if cleared_at else utcnow()
    ledger.set('systemic_veto', None)
    if hasattr(ledger, 'record'):
        ledger.record(f'systemic_veto_clear:{ts}', 'systemic_veto_cleared', {'reason': str(reason), 'at': ts})
    return {'cleared': True, 'at': ts, 'reason': str(reason)}


CRYPTO_PATTERNS = ("-USD", "-USDT", "-USDC", "-EUR", "-GBP", "/USD", "/USDT")
KNOWN_CRYPTO_CURRENCIES = {
    "BTC", "ETH", "SOL", "DOGE", "SHIB", "AVAX", "ADA", "XRP", "DOT", "MATIC",
    "LINK", "UNI", "LTC", "BCH", "XLM", "ETC", "ALGO", "ATOM", "NEAR", "FIL",
    "BTCUSD", "ETHUSD", "SOLUSD", "DOGEUSD"
}
QUARANTINED_CRYPTO_ACCOUNT = "YOUR_CRYPTO_ACCOUNT_ID"


def is_crypto_symbol(symbol: str) -> bool:
    s = str(symbol).strip().upper()
    for pat in CRYPTO_PATTERNS:
        if pat in s:
            return True
    if s in KNOWN_CRYPTO_CURRENCIES:
        return True
    return False


from .option_strategies import NakedCallViolationError
from .portfolio_greeks import PortfolioGreekEngine


def validate_quote(q, max_age, now=None, allow_offhours=False, enforce_spread_guard=True, max_offhours_spread_bps=None, max_observed_age=None):
    now = now or datetime.now(timezone.utc)
    try:
        if q.get('synthetic', True) or q.get('source') != 'robinhood':
            return 'A fresh observed Robinhood quote is required'
        if not allow_offhours:
            obs_max_age = max_age if max_observed_age is None else max(float(max_age), float(max_observed_age))
            if not 0 <= age_seconds(q['observed_at'], now) <= obs_max_age:
                return 'Quote is stale or from the future'
        else:
            if not 0 <= age_seconds(q['observed_at'], now) <= 5 * 86400:
                return 'Quote venue observation is excessively stale (>5d)'
        if not 0 <= age_seconds(q['received_at'], now) <= max_age:
            return 'Quote receipt is stale or from the future'
        if money(q['bid']) <= 0 or money(q['ask']) < money(q['bid']):
            return 'Invalid or crossed bid/ask'
        if allow_offhours and enforce_spread_guard:
            spread_val = money(q['ask']) - money(q['bid'])
            if max_offhours_spread_bps is not None:
                mid_val = (float(money(q['bid'])) + float(money(q['ask']))) / 2.0
                max_spread = max(0.05, mid_val * float(max_offhours_spread_bps) / 10000.0)
                if float(spread_val) > max_spread + 1e-9:
                    return 'Spread guard exceeded: off-hours spread exceeds $0.05'
            elif spread_val > 0.05:
                return 'Spread guard exceeded: off-hours spread exceeds $0.05'
    except (ValueError, KeyError, TypeError):
        return 'Incomplete quote provenance'
    return ''


def _parse_iso_utc_safe(val):
    if not val:
        return None
    try:
        return parse_timestamp(str(val)).astimezone(timezone.utc)
    except Exception:
        try:
            return parse_timestamp(str(val).strip() + '+00:00').astimezone(timezone.utc)
        except Exception:
            return None


def check_discovery_veto_status(
    ledger_path,
    symbol,
    now=None,
    option_type=None,
    effect='open',
    *,
    require_store=True,
    max_store_age_seconds=None,
) -> dict:
    """Evaluate discovery & OSINT catalyst vetoes with explicit store availability/freshness contract (C09/L05).

    - Existing-position reductions (`effect='close'`) ALWAYS succeed regardless of veto store availability.
    - Opening entries (`effect='open'`) fail closed whenever `discovery.db` is missing (when `require_store=True`),
      unreadable, missing required `catalysts` schema columns, SQL-errored, or stale beyond `max_store_age_seconds`.
    - Contains ZERO environment-dependent (`PYTEST_CURRENT_TEST`) bypasses.
    """
    from contextlib import closing
    from pathlib import Path
    import re
    import sqlite3

    ledger_p = Path(ledger_path)
    disc_db = ledger_p.parent / 'discovery.db'
    mem_db = ledger_p.parent / 'trading_memory.db'

    def _result(available, current, vetoed, reason, state, store_obs=None, store_age=None):
        return {
            'available': bool(available),
            'current': bool(current),
            'vetoed': bool(vetoed),
            'reason': str(reason or ''),
            'state': str(state),
            'store_path': str(disc_db),
            'store_observed_at': store_obs,
            'store_age_seconds': store_age,
        }

    if str(effect or 'open').strip().lower() == 'close':
        return _result(True, True, False, '', 'bypassed_close')

    now = now or datetime.now(timezone.utc)
    fresh_cutoff = (now - timedelta(days=3)).isoformat()
    news_cutoff = (now - timedelta(hours=24)).isoformat()
    opt_t = str(option_type or '').strip().lower()
    store_obs_iso = None
    store_age_s = None

    if not disc_db.is_file():
        if require_store:
            LOG.warning('check_discovery_veto discovery.db missing at %s; failing closed for %s', disc_db, symbol)
            return _result(
                False,
                False,
                True,
                'Discovery veto store unavailable (missing discovery.db; fail-closed)',
                'missing_store',
            )
    else:
        try:
            with closing(sqlite3.connect(f'file:{disc_db.as_posix()}?mode=ro', uri=True, timeout=30.0)) as conn:
                conn.execute('PRAGMA busy_timeout=30000;')
                cur = conn.cursor()
                tbl_row = cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='catalysts'").fetchone()
                if not tbl_row:
                    LOG.warning('check_discovery_veto catalysts table missing in %s; failing closed for %s', disc_db, symbol)
                    return _result(
                        False,
                        False,
                        True,
                        'Discovery veto store unavailable (missing catalysts schema; fail-closed)',
                        'malformed_schema',
                    )
                cols = {r[1] for r in cur.execute("PRAGMA table_info(catalysts)").fetchall()}
                required_cols = {'symbol', 'kind', 'expires_at', 'direction', 'score'}
                if not required_cols.issubset(cols):
                    missing_c = sorted(required_cols - cols)
                    LOG.warning(
                        'check_discovery_veto catalysts schema incomplete in %s (missing %s); failing closed for %s',
                        disc_db, missing_c, symbol,
                    )
                    return _result(
                        False,
                        False,
                        True,
                        f"Discovery veto store unavailable (malformed catalysts schema missing {','.join(missing_c)}; fail-closed)",
                        'malformed_schema',
                    )
                has_obs = 'observed_at' in cols
                has_id = 'id' in cols
                has_pay = 'payload' in cols

                # Inspect explicit store availability / freshness metadata from state, catalysts, and articles
                ts_candidates = []
                state_tbl = cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='state'").fetchone()
                if state_tbl:
                    for skey in ('discovery_veto_status', 'news_health', 'osint_health', 'discover_health', 'discovery_veto_updated_at', 'veto_store_heartbeat'):
                        srow = cur.execute("SELECT value FROM state WHERE key=?", (skey,)).fetchone()
                        if not srow or not srow[0]:
                            continue
                        try:
                            sval = json.loads(srow[0])
                        except Exception:
                            sval = srow[0]
                        if skey == 'discovery_veto_status' and isinstance(sval, dict):
                            if sval.get('available') is False or sval.get('stale') is True:
                                return _result(
                                    False,
                                    False,
                                    True,
                                    f"Discovery veto store unavailable ({sval.get('reason') or 'marked unavailable/stale'}; fail-closed)",
                                    'stale_store',
                                )
                            exp_st = _parse_iso_utc_safe(sval.get('expires_at'))
                            if exp_st is not None and exp_st <= now:
                                return _result(
                                    True,
                                    False,
                                    True,
                                    'Discovery veto store unavailable (status expired/stale; fail-closed)',
                                    'stale_store',
                                    store_obs=sval.get('observed_at') or sval.get('updated_at'),
                                )
                        if isinstance(sval, dict):
                            for tk in ('observed_at', 'updated_at', 'at', 'timestamp', 'last_run', 'heartbeat_at'):
                                dt_c = _parse_iso_utc_safe(sval.get(tk))
                                if dt_c is not None:
                                    ts_candidates.append(dt_c)
                        elif isinstance(sval, str):
                            dt_c = _parse_iso_utc_safe(sval)
                            if dt_c is not None:
                                ts_candidates.append(dt_c)
                if has_obs:
                    max_cat = cur.execute("SELECT MAX(observed_at) FROM catalysts").fetchone()
                    if max_cat and max_cat[0]:
                        dt_c = _parse_iso_utc_safe(max_cat[0])
                        if dt_c is not None:
                            ts_candidates.append(dt_c)
                art_tbl = cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='articles'").fetchone()
                if art_tbl:
                    art_cols = {r[1] for r in cur.execute("PRAGMA table_info(articles)").fetchall()}
                    if 'received_at' in art_cols:
                        max_art = cur.execute("SELECT MAX(received_at) FROM articles").fetchone()
                        if max_art and max_art[0]:
                            dt_c = _parse_iso_utc_safe(max_art[0])
                            if dt_c is not None:
                                ts_candidates.append(dt_c)
                if ts_candidates:
                    latest_dt = max(ts_candidates)
                    store_obs_iso = latest_dt.isoformat()
                    store_age_s = (now - latest_dt).total_seconds()

                if max_store_age_seconds is not None:
                    max_age_f = float(max_store_age_seconds)
                    if store_obs_iso is None or store_age_s is None:
                        return _result(
                            True,
                            False,
                            True,
                            'Discovery veto store unavailable (stale/undated store; fail-closed)',
                            'stale_store',
                        )
                    if store_age_s < -60.0 or store_age_s > max_age_f:
                        return _result(
                            True,
                            False,
                            True,
                            f'Discovery veto store unavailable (stale: {store_age_s:.0f}s > {max_age_f:.0f}s; fail-closed)',
                            'stale_store',
                            store_obs=store_obs_iso,
                            store_age=store_age_s,
                        )

                obs_clause = " AND (observed_at IS NULL OR observed_at >= ?)" if has_obs else ""
                obs_params = (fresh_cutoff,) if has_obs else ()
                # OFAC sanctions or explicit regulatory trading halts veto all sides
                hard_row = cur.execute(
                    "SELECT kind, direction FROM catalysts WHERE symbol = ? AND expires_at > ? AND kind IN ('ofac_sdn_veto', 'regulatory_halt', 'sec_enforcement', 'bankruptcy', 'delisting') LIMIT 1",
                    (symbol, now.isoformat())
                ).fetchone()
                if hard_row:
                    return _result(
                        True, True, True,
                        f'Adverse regulatory/OSINT catalyst active ({hard_row[0]})',
                        'vetoed', store_obs=store_obs_iso, store_age=store_age_s,
                    )
                severe_single_set = {
                    'downgrade', 'upgrade', 'sec_8-k', 'sec_8-k/a',
                    'earnings', 'llm_earnings', 'earnings_shock', 'guidance_cut',
                    'fraud', 'subpoena', 'investigation', 'fda_rejection', 'fda_approval',
                    'approval', 'llm_approval', 'merger', 'llm_merger',
                    'llm_risk', 'risk', 'cyber_incident', 'cisa_kev',
                }
                id_sel = "id" if has_id else "''"
                obs_sel = "observed_at" if has_obs else "NULL"
                pay_sel = "payload" if has_pay else "NULL"
                order_clause = (
                    "ORDER BY (CASE WHEN LOWER(COALESCE(kind, '')) LIKE 'llm_%' THEN 1 ELSE 0 END) DESC"
                    + (", observed_at DESC" if has_obs else "")
                )
                raw_rows = cur.execute(
                    f"SELECT {id_sel}, COALESCE(kind, ''), COALESCE(direction, 0.0), COALESCE(score, 0.0), {obs_sel}, {pay_sel} "
                    f"FROM catalysts WHERE symbol = ? AND expires_at > ?{obs_clause} {order_clause}",
                    (symbol, now.isoformat()) + obs_params,
                ).fetchall()

                # Collect article_ids analyzed by LLM so superseded raw regex `news:` rows never flip net_sum or fire stale vetoes
                llm_article_ids = set()
                for cid_r, kind_r, _, _, _, pay_r in raw_rows:
                    cid_s = str(cid_r or '')
                    kind_l = str(kind_r or '').strip().lower()
                    if kind_l.startswith('llm_') or cid_s.startswith('llm:'):
                        if cid_s.startswith('llm:'):
                            parts = cid_s.split(':')
                            if len(parts) >= 2 and parts[1]:
                                llm_article_ids.add(parts[1])
                        if pay_r and isinstance(pay_r, str):
                            try:
                                aid = str(json.loads(pay_r).get('article_id') or '')
                                if aid:
                                    llm_article_ids.add(aid)
                            except Exception:
                                pass

                pos_cnt = 0
                neg_cnt = 0
                pos_sum = 0.0
                neg_sum = 0.0
                pos_kind = 'catalyst'
                neg_kind = 'catalyst'
                sev_pos_kind = None
                sev_neg_kind = None
                seen_articles = set()
                kind_counts = {}

                for cid_r, kind_r, dir_r, sc_r, obs_r, pay_r in raw_rows:
                    d_val = float(dir_r or 0.0)
                    s_val = float(sc_r or 0.0)
                    if abs(d_val) <= 1e-6:
                        continue
                    k_str = str(kind_r or 'catalyst')
                    k_low = k_str.strip().lower()
                    cid_s = str(cid_r or '')
                    is_osint_k = k_low.startswith('sec_') or k_low in (
                        'federal_award', 'federal_award_match', 'politician_trade',
                        'cyber_incident', 'cisa_kev', 'fraud', 'subpoena', 'investigation',
                    )
                    # Enforce 24h freshness on news/LLM headlines while retaining 72h for SEC/OSINT filings
                    if has_obs and obs_r and not is_osint_k and str(obs_r) < news_cutoff:
                        continue

                    art_id = ''
                    if cid_s.startswith(('news:', 'llm:')):
                        parts = cid_s.split(':')
                        if len(parts) >= 2:
                            art_id = parts[1]
                    if not art_id and pay_r and isinstance(pay_r, str):
                        try:
                            art_id = str(json.loads(pay_r).get('article_id') or '')
                        except Exception:
                            art_id = ''
                    if art_id:
                        if not (k_low.startswith('llm_') or cid_s.startswith('llm:')) and art_id in llm_article_ids:
                            continue
                        if art_id in seen_articles:
                            continue
                        seen_articles.add(art_id)

                    if k_low in severe_single_set:
                        if d_val >= 0.75 and sev_pos_kind is None:
                            sev_pos_kind = k_str
                        elif d_val <= -0.75 and sev_neg_kind is None:
                            sev_neg_kind = k_str

                    if kind_counts.get(k_low, 0) >= 2:
                        continue
                    kind_counts[k_low] = kind_counts.get(k_low, 0) + 1

                    decay_w = 1.0
                    if has_obs and obs_r:
                        try:
                            obs_dt = _parse_iso_utc_safe(obs_r)
                            if obs_dt is not None:
                                age_hrs = max(0.0, (now - obs_dt).total_seconds() / 3600.0)
                                if is_osint_k and 'T00:00:00' in str(obs_r):
                                    if obs_dt.date() == now.date():
                                        age_hrs = min(age_hrs, 2.0)
                                    elif age_hrs <= 36.0:
                                        age_hrs = min(age_hrs, 6.0)
                                if age_hrs > 2.0:
                                    decay_w = max(0.15, math.exp(-0.693147 * (age_hrs - 2.0) / 6.0))
                        except Exception:
                            decay_w = 1.0

                    weighted = d_val * s_val * decay_w
                    if d_val > 0.0:
                        pos_cnt += 1
                        pos_sum += weighted
                        if pos_kind == 'catalyst' or k_str < pos_kind:
                            pos_kind = k_str
                    elif d_val < 0.0:
                        neg_cnt += 1
                        neg_sum += weighted
                        if neg_kind == 'catalyst' or k_str < neg_kind:
                            neg_kind = k_str

                net_sum = pos_sum + neg_sum
                # Long puts benefit from negative underlying catalysts; never veto a put on negative news,
                # and require time-decayed deduplicated net_sum > 0.0 so noisy headlines never deadlock both sides.
                if opt_t == 'put':
                    if net_sum > 0.0 and sev_pos_kind is not None:
                        return _result(
                            True, True, True,
                            f'Opposing bullish catalyst active for long put ({sev_pos_kind})',
                            'vetoed', store_obs=store_obs_iso, store_age=store_age_s,
                        )
                    if pos_cnt >= 2 and net_sum >= 0.90:
                        return _result(
                            True, True, True,
                            f'Opposing bullish catalyst active for long put ({pos_kind})',
                            'vetoed', store_obs=store_obs_iso, store_age=store_age_s,
                        )
                    return _result(True, True, False, '', 'ok', store_obs=store_obs_iso, store_age=store_age_s)
                # Calls & equities: require net_sum <= 0.0 (mutually exclusive with put veto's net_sum > 0.0)
                if net_sum <= 0.0 and sev_neg_kind is not None:
                    return _result(
                        True, True, True,
                        f'Adverse regulatory/OSINT catalyst active ({sev_neg_kind})',
                        'vetoed', store_obs=store_obs_iso, store_age=store_age_s,
                    )
                if neg_cnt >= 2 and net_sum <= -0.90:
                    return _result(
                        True, True, True,
                        f'Adverse regulatory/OSINT catalyst active ({neg_kind})',
                        'vetoed', store_obs=store_obs_iso, store_age=store_age_s,
                    )
        except Exception as exc_dv:
            LOG.warning('check_discovery_veto discovery.db check failed for %s (failing closed): %s', symbol, exc_dv)
            return _result(
                False,
                False,
                True,
                'Discovery veto store unavailable (fail-closed)',
                'read_error',
            )
    if opt_t != 'put' and mem_db.exists():
        try:
            with closing(sqlite3.connect(f'file:{mem_db.as_posix()}?mode=ro', uri=True, timeout=15.0)) as mconn:
                mconn.execute('PRAGMA busy_timeout=15000;')
                mcur = mconn.cursor()
                mrow = mcur.execute(
                    "SELECT risk_veto, veto_reason, COALESCE(timestamp, updated_at, '') FROM osint_radar_signals WHERE symbol = ? ORDER BY id DESC LIMIT 1",
                    (symbol,)
                ).fetchone()
                if mrow and int(mrow[0] or 0) == 1 and str(mrow[2] or '') >= fresh_cutoff:
                    v_reason = str(mrow[1] or 'osint_radar_veto')
                    m_date = re.search(r'(\d{4}-\d{2}-\d{2})', v_reason)
                    if not m_date or m_date.group(1) >= fresh_cutoff[:10]:
                        return _result(
                            True, True, True,
                            f'Adverse regulatory/OSINT catalyst active ({v_reason})',
                            'vetoed', store_obs=store_obs_iso, store_age=store_age_s,
                        )
        except Exception as exc_mv:
            if 'no such table' in str(exc_mv).lower():
                LOG.debug('check_discovery_veto trading_memory.db table absent for %s: %s', symbol, exc_mv)
            else:
                LOG.warning('check_discovery_veto trading_memory.db check failed for %s (failing closed): %s', symbol, exc_mv)
                return _result(
                    False,
                    False,
                    True,
                    'Discovery veto store unavailable (fail-closed)',
                    'read_error',
                )
    if not disc_db.is_file():
        return _result(False, False, False, '', 'opt_out_missing_store')
    return _result(True, True, False, '', 'ok', store_obs=store_obs_iso, store_age=store_age_s)


def check_discovery_veto(
    ledger_path,
    symbol,
    now=None,
    option_type=None,
    effect='open',
    *,
    require_store=True,
    max_store_age_seconds=None,
):
    return check_discovery_veto_status(
        ledger_path,
        symbol,
        now=now,
        option_type=option_type,
        effect=effect,
        require_store=require_store,
        max_store_age_seconds=max_store_age_seconds,
    )['reason']


def _uncommitted_equity_shares(account, symbol, open_orders):
    """Compute uncommitted/free equity shares available as covered-call collateral (C07)."""
    pos = (account.get('positions') or {}).get(symbol) or {}
    gross_shares = float(pos.get('quantity', 0.0) or 0.0)
    covered_shares = float((account.get('covered_shares') or {}).get(symbol, 0.0) or 0.0)
    pending_sell_shares = sum(
        max(0.0, float(o.get('quantity', 0.0) or 0.0) - float(o.get('cumulative_quantity', 0.0) or 0.0))
        for o in open_orders
        if o.get('symbol') == symbol and str(o.get('side') or '').lower() == 'sell'
    )
    free_shares = max(0.0, gross_shares - covered_shares - pending_sell_shares)
    if pos.get('uncommitted_shares') is not None:
        free_shares = min(free_shares, max(0.0, float(pos.get('uncommitted_shares') or 0.0)))
    if pos.get('sellable') is not None:
        free_shares = min(free_shares, max(0.0, float(pos.get('sellable') or 0.0)))
    return free_shares


class RiskManager:
    def __init__(self, config, ledger, *, code_revision=None, artifact_digests=None):
        self._config = {}
        self.ledger = ledger
        self.config_hash = ''
        self.greek_engine = None
        self.code_revision = str(code_revision).strip() if code_revision is not None and str(code_revision).strip() else None
        self.artifact_digests = dict(artifact_digests) if isinstance(artifact_digests, dict) else None
        self.reload_config(config)

    @property
    def config(self):
        return self._config

    @config.setter
    def config(self, new_cfg):
        self.reload_config(new_cfg)

    @property
    def greeks(self):
        return self.greek_engine

    def reload_config(self, new_cfg, config_hash=None) -> str:
        """Two-phase atomic reload: validate and build complete replacement Greek engine BEFORE publishing (C04/L04)."""
        if not isinstance(new_cfg, dict):
            raise ValueError('RiskManager config must be a dict')
        cfg_copy = copy.deepcopy(new_cfg)
        validate_control_config(cfg_copy, require_core_keys=True)
        new_hash = str(config_hash) if config_hash else compute_config_hash(cfg_copy)
        new_greek_engine = PortfolioGreekEngine(copy.deepcopy(cfg_copy), config_hash=new_hash)
        # Phase 2: Atomic publication (cannot fail)
        self._config = cfg_copy
        self.config_hash = new_hash
        self.greek_engine = new_greek_engine
        return self.config_hash

    def get_effective_limits(self, account, asset='option', model_status='production', strategy_id=''):
        """Expose effective limits, outer hard ceilings, hard cash floor, and config_hash for status and decision metadata (L05)."""
        cfg = self._config
        acct = account if isinstance(account, dict) else {}
        equity = float(acct.get('equity') or 0.0)
        hard_agg = float(cfg['hard_aggregate_risk_ceiling']) if cfg.get('hard_aggregate_risk_ceiling') is not None else None
        hard_opt = float(cfg['hard_options_loss_ceiling']) if cfg.get('hard_options_loss_ceiling') is not None else None
        hard_theme = float(cfg['hard_theme_ceiling']) if cfg.get('hard_theme_ceiling') is not None else None
        hard_cash_usd = float(cfg['hard_cash_floor_usd']) if cfg.get('hard_cash_floor_usd') is not None else None
        hard_cash_frac = float(cfg['hard_cash_floor_nav_fraction']) if cfg.get('hard_cash_floor_nav_fraction') is not None else None
        eff_hard_cash_floor = (
            round(max(hard_cash_usd or 0.0, equity * (hard_cash_frac or 0.0)), 2)
            if (hard_cash_usd is not None or hard_cash_frac is not None)
            else None
        )

        if asset == 'option':
            base_opt_frac = float(acct.get('dynamic_option_risk_fraction') or cfg.get('option_risk_fraction', cfg.get('production_risk_fraction', 0.01)))
            if model_status == 'pilot':
                if cfg.get('pilot_option_risk_fraction') is not None:
                    pilot_cap = float(cfg['pilot_option_risk_fraction'])
                else:
                    pilot_eq_f = float(cfg.get('pilot_risk_fraction', 0.005))
                    pilot_cap = min(max(pilot_eq_f, pilot_eq_f * 4.0), base_opt_frac * 0.5 if base_opt_frac > pilot_eq_f else pilot_eq_f)
                allowed_fraction = min(base_opt_frac, pilot_cap)
            elif bool(acct.get('is_apex_aligned')):
                apex_cfg_cap = float(cfg.get('apex_option_risk_max_fraction', 0.24))
                if hard_opt is not None:
                    apex_cfg_cap = min(apex_cfg_cap, hard_opt)
                apex_opt_frac = min(apex_cfg_cap, float(acct.get('apex_option_risk_fraction') or apex_cfg_cap))
                allowed_fraction = max(base_opt_frac, apex_opt_frac)
            else:
                allowed_fraction = base_opt_frac
        else:
            if model_status == 'pilot':
                allowed_fraction = min(float(cfg.get('pilot_risk_fraction', 0.005)), float(cfg.get('absolute_risk_fraction', 0.02)))
            else:
                allowed_fraction = min(float(cfg.get('production_risk_fraction', 0.01)), float(cfg.get('absolute_risk_fraction', 0.02)))

        agg_frac = float(acct.get('dynamic_aggregate_risk_fraction') or cfg.get('aggregate_risk_fraction', 0.12))
        if asset == 'option' and bool(acct.get('is_apex_aligned')):
            agg_frac = max(agg_frac, allowed_fraction)
        if hard_agg is not None:
            agg_frac = min(agg_frac, hard_agg)

        opt_loss_frac = float(acct.get('dynamic_options_loss_fraction') or cfg.get('options_loss_fraction', 0.15))
        if hard_opt is not None:
            opt_loss_frac = min(opt_loss_frac, hard_opt)

        eff_theme_frac = (
            max(float(cfg.get('theme_fraction', 0.40)), opt_loss_frac + 0.05 if acct.get('dynamic_options_loss_fraction') else 0.0)
            if asset == 'option'
            else float(cfg.get('theme_fraction', 0.40))
        )
        if hard_theme is not None:
            eff_theme_frac = min(eff_theme_frac, hard_theme)

        return {
            'asset': asset,
            'config_hash': self.config_hash,
            'per_trade_risk_fraction': round(allowed_fraction, 6),
            'per_trade_risk_usd': round(equity * allowed_fraction, 2),
            'aggregate_risk_fraction': round(agg_frac, 6),
            'aggregate_risk_usd': round(equity * agg_frac, 2),
            'options_loss_fraction': round(opt_loss_frac, 6),
            'options_loss_usd': round(equity * opt_loss_frac, 2),
            'theme_fraction': round(eff_theme_frac, 6),
            'theme_usd': round(equity * eff_theme_frac, 2),
            'hard_aggregate_risk_ceiling': hard_agg,
            'hard_options_loss_ceiling': hard_opt,
            'hard_theme_ceiling': hard_theme,
            'hard_cash_floor_usd': hard_cash_usd,
            'hard_cash_floor_nav_fraction': hard_cash_frac,
            'effective_hard_cash_floor_usd': eff_hard_cash_floor,
        }

    def evaluate(self, intent, account, now=None, quote_grace_seconds=0.0):
        cfg = self._config
        cfg_hash = self.config_hash
        now = now or datetime.now(timezone.utc)
        grace_s = max(0.0, float(quote_grace_seconds or 0.0))

        def _rej(msg, binding='', limits=None):
            return reject(msg, config_hash=cfg_hash, effective_limits=limits, binding_constraint=binding)

        if intent.account_number == QUARANTINED_CRYPTO_ACCOUNT or is_crypto_symbol(intent.symbol) or getattr(intent, 'asset', '') == 'crypto':
            return _rej('Crypto assets and quarantined accounts are prohibited', binding='crypto_quarantine')
        if intent.account_number != cfg['account_number']:
            return _rej('Wrong account', binding='account_number')
        if cfg['mode'] not in ('shadow', 'manage', 'live'):
            return _rej('Invalid execution mode', binding='mode')
        if intent.asset not in ('equity', 'option') or intent.side not in ('buy', 'sell'):
            return _rej('Unsupported asset or side', binding='asset_or_side')
        if intent.effect not in ('open', 'close'):
            return _rej('Explicit position effect is required', binding='effect')
        for v in (intent.quantity, intent.limit_price, intent.planned_loss, intent.expected_net_profit):
            try:
                if not math.isfinite(float(v)):
                    return _rej('Nonfinite order value', binding='numeric_sanity')
            except (TypeError, ValueError):
                return _rej('Nonfinite order value', binding='numeric_sanity')
        if intent.quantity <= 0 or intent.limit_price <= 0:
            return _rej('Quantity and price must be positive', binding='numeric_sanity')
        is_offhours = getattr(intent, 'market_hours', 'regular_hours') in ('all_day_hours', 'extended_hours')
        strat_ages = cfg.get('strategy_quote_max_age_seconds') if isinstance(cfg.get('strategy_quote_max_age_seconds'), dict) else {}
        if intent.strategy_id in strat_ages and strat_ages[intent.strategy_id] is not None:
            base_quote_age = float(strat_ages[intent.strategy_id])
        elif intent.asset == 'option':
            if intent.effect == 'open' and cfg.get('option_entry_quote_max_age_seconds') is not None:
                base_quote_age = float(cfg['option_entry_quote_max_age_seconds'])
            else:
                base_quote_age = float(cfg.get('option_quote_max_age_seconds', cfg['quote_max_age_seconds']))
        else:
            base_quote_age = float(cfg['quote_max_age_seconds'])
        max_quote_age = base_quote_age + grace_s
        close_spread_bps = float(cfg.get('offhours_close_max_spread_bps', 150.0)) if intent.effect == 'close' else None
        close_obs_max_age = (
            float(cfg.get('equity_close_venue_max_age_seconds', 60.0)) + grace_s
            if (intent.asset == 'equity' and intent.effect == 'close')
            else None
        )
        error = validate_quote(
            intent.quote,
            max_quote_age,
            now,
            allow_offhours=is_offhours,
            max_offhours_spread_bps=close_spread_bps,
            max_observed_age=close_obs_max_age,
        )
        if error:
            return _rej(error, binding='quote_validation')
        if intent.quote.get('symbol') != intent.symbol:
            return _rej('Quote and order symbol mismatch', binding='quote_symbol')
        try:
            if not account['complete'] or not 0 <= age_seconds(account['observed_at'], now) <= (cfg['account_max_age_seconds'] + grace_s):
                return _rej('Account reconciliation is missing or stale', binding='account_freshness')
            equity = float(money(account['equity']))
            buying_power = float(money(account['buying_power']))
        except (ValueError, KeyError, TypeError):
            return _rej('Account balances unavailable', binding='account_balances')
        positions = account.get('positions', {})
        pending_rows = self.ledger.pending()
        for row in pending_rows:
            pending_intent = json.loads(row['payload'])
            if pending_intent['symbol'] == intent.symbol and pending_intent['effect'] == intent.effect:
                return _rej('A same-symbol intent is already pending reconciliation', binding='pending_intent')
        orders = account.get('orders', [])
        open_orders = [o for o in orders if o.get('state') not in TERMINAL]
        if intent.asset == 'equity':
            qty_held = float(positions.get(intent.symbol, {}).get('quantity', 0))
            reserved_shares = sum(float(o.get('quantity', 0)) - float(o.get('cumulative_quantity', 0))
                                  for o in open_orders if o.get('symbol') == intent.symbol and o.get('side') == 'sell')
            reserved_shares += float(account.get('covered_shares', {}).get(intent.symbol, 0))
            if intent.effect == 'close':
                broker_sellable = float(positions.get(intent.symbol, {}).get('sellable', qty_held))
                if intent.side != 'sell' or intent.quantity > min(broker_sellable, max(0, qty_held - reserved_shares)) + 1e-8:
                    return _rej('Close exceeds unreserved held shares', binding='equity_close_inventory')
                # L08 defense-in-depth: validate market/fractional equity exit slippage policy unless emergency-authorized
                if (
                    getattr(intent, 'max_slippage_pct', None) is not None
                    and not bool(getattr(intent, 'emergency_exit_authorized', False))
                ):
                    max_slip = float(intent.max_slippage_pct)
                    q_bid = float(money(intent.quote['bid']))
                    q_ask = float(money(intent.quote['ask']))
                    q_mid = (q_bid + q_ask) / 2.0
                    if q_mid > 0.0 and ((q_ask - q_bid) / q_mid) > max_slip + 1e-9:
                        return _rej(
                            f'Equity exit spread {(q_ask - q_bid) / q_mid:.4f} exceeds max_slippage_pct {max_slip:.4f}',
                            binding='exit_slippage_guard',
                        )
                    is_mkt_or_frac = (
                        str(getattr(intent, 'order_type', 'limit') or 'limit').strip().lower() == 'market'
                        or bool(getattr(intent, 'allow_fractional_market_residual', False))
                        or intent.quantity != int(intent.quantity)
                    )
                    if is_mkt_or_frac and intent.limit_price > 0.0:
                        bid_drop = (float(intent.limit_price) - q_bid) / float(intent.limit_price)
                        if bid_drop > max_slip + 1e-9:
                            return _rej(
                                f'Equity exit bid ${q_bid:.2f} slipped {bid_drop:.4f} below reference ${float(intent.limit_price):.2f} '
                                f'(max_slippage_pct {max_slip:.4f})',
                                binding='exit_slippage_guard',
                            )
                return RiskDecision(True, 'Validated reduction of equity exposure', config_hash=cfg_hash)
            if intent.side != 'buy':
                return _rej('Short equity entries are disabled', binding='short_equity_disabled')
            notional = intent.quantity * intent.limit_price
            if not 0 < intent.stop_price < intent.limit_price:
                return _rej('An explicit protective stop is required', binding='protective_stop')
            loss = (intent.limit_price - intent.stop_price) * intent.quantity
            cash = notional
        else:
            if len(intent.legs) == 0:
                return _rej('Option order must specify at least one leg', binding='option_legs')
            if len(intent.legs) > 4:
                return _rej('Maximum 4 legs permitted for options strategies', binding='option_legs')
            if intent.quantity != int(intent.quantity) or intent.quantity <= 0:
                return _rej('Option orders must use positive whole-contract quantities', binding='option_quantity')

            opt_level = account.get('option_level', 'option_level_2')
            if opt_level not in ('option_level_2', 'option_level_3'):
                return _rej('Options permission is not verified', binding='option_level')

            # Gating: multi-leg strategies require option_level_3
            if len(intent.legs) > 1 and opt_level != 'option_level_3':
                return _rej(f'Multi-leg strategies require option_level_3; account is currently {opt_level}', binding='option_level')

            # Validate each leg
            for leg in intent.legs:
                cid = leg.get('option_id')
                if not cid:
                    return _rej('Missing option_id in order leg', binding='option_legs')
                if leg.get('side') not in ('buy', 'sell'):
                    return _rej('Invalid leg side', binding='option_legs')
                if leg.get('position_effect') not in ('open', 'close'):
                    return _rej('Invalid leg position effect', binding='option_legs')

            # Closing options intents (C07: validate every leg's position_effect=='close', opposing side,
            # ratio_quantity * order_quantity <= uncommitted held contract inventory)
            if intent.effect == 'close':
                leg_close_totals = {}
                for leg in intent.legs:
                    cid = leg.get('option_id')
                    leg_side = leg.get('side')
                    if leg.get('position_effect') != 'close':
                        return _rej('Closing option leg must specify position_effect=close', binding='option_close_effect')
                    raw_ratio = leg.get('ratio_quantity', 1)
                    try:
                        ratio = float(raw_ratio)
                    except (TypeError, ValueError):
                        return _rej('Invalid leg ratio_quantity', binding='option_close_ratio')
                    if not math.isfinite(ratio) or ratio <= 0 or ratio != int(ratio):
                        return _rej('Option leg ratio_quantity must be a positive integer', binding='option_close_ratio')
                    p = account.get('option_positions', {}).get(cid)
                    if not isinstance(p, dict):
                        return _rej('Close exceeds held contracts', binding='option_close_inventory')
                    pos_side = str(p.get('side') or '').strip().lower()
                    if pos_side not in ('long', 'short'):
                        return _rej('Held option position side is unknown', binding='option_close_side')
                    expected_side = 'sell' if pos_side == 'long' else 'buy'
                    if leg_side != expected_side:
                        return _rej('Closing side increases exposure', binding='option_close_side')
                    for o in open_orders:
                        if any(l.get('option_id') == cid for l in o.get('legs', [])):
                            return _rej('A contract order is already pending', binding='option_close_pending')
                    leg_close_totals[cid] = leg_close_totals.get(cid, 0.0) + ratio * float(intent.quantity)

                pending_close_by_cid = {}
                for row in pending_rows:
                    try:
                        p_row = json.loads(row['payload'])
                    except Exception:
                        continue
                    if p_row.get('asset') == 'option' and p_row.get('effect') == 'close':
                        p_qty = float(p_row.get('quantity') or 0.0)
                        for p_leg in (p_row.get('legs') or ()):
                            if isinstance(p_leg, dict) and p_leg.get('option_id'):
                                p_cid = p_leg['option_id']
                                p_ratio = float(p_leg.get('ratio_quantity') or 1.0)
                                pending_close_by_cid[p_cid] = pending_close_by_cid.get(p_cid, 0.0) + p_qty * p_ratio

                for cid, total_req in leg_close_totals.items():
                    p = account.get('option_positions', {}).get(cid) or {}
                    held_qty = float(p.get('quantity', 0) or 0.0)
                    if total_req > held_qty + 1e-8:
                        return _rej('Close exceeds held contracts', binding='option_close_inventory')
                    if p.get('uncommitted_quantity') is not None:
                        uncommitted = max(0.0, float(p.get('uncommitted_quantity') or 0.0))
                    else:
                        committed = float(p.get('committed_quantity') or p.get('pending_close_quantity') or 0.0)
                        uncommitted = max(0.0, held_qty - committed)
                    uncommitted = max(0.0, uncommitted - pending_close_by_cid.get(cid, 0.0))
                    if total_req > uncommitted + 1e-8:
                        return _rej('Close exceeds uncommitted held contracts', binding='option_close_inventory')
                return RiskDecision(True, 'Validated reduction of option exposure', config_hash=cfg_hash)

            # Opening options intents
            if len(intent.legs) == 1:
                leg = intent.legs[0]
                cid = leg.get('option_id')
                if intent.quote.get('instrument_id') and intent.quote.get('instrument_id') != cid:
                    return _rej('Contract quote does not match order leg', binding='option_quote_mismatch')
                if leg.get('side') != intent.side or leg.get('position_effect') != intent.effect or leg.get('ratio_quantity') != 1:
                    return _rej('Leg and intent disagree', binding='option_leg_mismatch')

                if intent.side == 'buy':
                    cash = loss = intent.limit_price * 100 * intent.quantity
                    notional = cash
                    if intent.direction != 'debit':
                        return _rej('A long option requires debit direction', binding='option_direction')
                else:
                    # Short single-leg option (CSP or CC)
                    if intent.strategy_id == 'l2_cash_secured_put':
                        strike = float(intent.quote.get('strike_price') or intent.quote.get('strike') or 0.0)
                        if strike <= 0 and intent.quantity > 0:
                            strike = float(intent.planned_loss / (100.0 * intent.quantity))
                        collateral_required = round(strike * 100.0 * intent.quantity, 2)
                        if collateral_required > float(account.get('cash', 0.0)):
                            return _rej(f'Insufficient cash collateral for CSP: required ${collateral_required:.2f}', binding='csp_collateral')
                        if strike * 100.0 > 1200.0:
                            return _rej(f'CSP strike ${strike:.2f} exceeds $1,200 single-slot collateral cap', binding='csp_cap')
                        cash = loss = collateral_required
                        notional = collateral_required
                    elif intent.strategy_id == 'l2_covered_call':
                        # C07: verify UNCOMMITTED / free equity shares (gross - covered_shares - pending_sell_shares),
                        # NEVER gross shares!
                        free_shares = _uncommitted_equity_shares(account, intent.symbol, open_orders)
                        needed_shares = 100.0 * intent.quantity
                        if free_shares < needed_shares - 1e-8:
                            raise NakedCallViolationError(
                                f'Naked Call Shield: Selling {intent.quantity} calls on {intent.symbol} '
                                f'requires {needed_shares} uncommitted shares (only {free_shares:.4f} free)'
                            )
                        cash = loss = 0.0
                        notional = 0.0
                    else:
                        opt_t = (intent.quote or {}).get('option_type') or leg.get('option_type')
                        strat_str = str(getattr(intent, 'strategy_id', '')).lower()
                        if opt_t == 'call' or 'call' in strat_str or 'naked' in strat_str:
                            raise NakedCallViolationError(f'Naked Call Shield: Immutable block on uncovered short call on {intent.symbol}')
                        return _rej('Short options remain shadow-only until assignment and collateral validation passes', binding='short_option_disabled')
            else:
                # Multi-leg Level 3 order (spread, calendar, gain-lock, roll)
                if intent.effect == 'open':
                    short_call_qty = sum(float(l.get('ratio_quantity', 1)) for l in intent.legs if l.get('side') == 'sell' and (l.get('option_type') == 'call' or 'call' in str(l.get('option_id', '')).lower()))
                    long_call_qty = sum(float(l.get('ratio_quantity', 1)) for l in intent.legs if l.get('side') == 'buy' and (l.get('option_type') == 'call' or 'call' in str(l.get('option_id', '')).lower()))
                    net_short_calls = (short_call_qty - long_call_qty) * float(intent.quantity)
                    if net_short_calls > 0:
                        free_shares = _uncommitted_equity_shares(account, intent.symbol, open_orders)
                        if free_shares < net_short_calls * 100.0 - 1e-8:
                            raise NakedCallViolationError(
                                f'Naked Call Shield: Multi-leg order leaves {net_short_calls} uncovered short calls on {intent.symbol} '
                                f'(only {free_shares:.4f} uncommitted shares)'
                            )
                if str(getattr(intent, 'direction', 'debit') or 'debit').strip().lower() == 'debit':
                    debit_cost = float(intent.limit_price) * 100.0 * float(intent.quantity)
                    cash = loss = max(float(intent.planned_loss), debit_cost)
                    notional = max(float(intent.maximum_loss or 0.0), cash)
                else:
                    cash = loss = intent.planned_loss
                    notional = intent.maximum_loss or intent.planned_loss
        if cfg['mode'] != 'live':
            return _rej('New exposure is shadow-only until promotion', binding='mode')
        if account.get('exposure_complete') is False:
            return _rej('Current holdings lack complete valuation data', binding='exposure_complete')
        if self.ledger.get('halt'):
            return _rej('Account risk halt is active', binding='halt')
        systemic = self.ledger.get('systemic_veto')
        if isinstance(systemic, dict) and intent.effect == 'open':
            veto_active = bool(systemic.get('active', True))
            exp_raw = systemic.get('expires_at')
            if veto_active and exp_raw:
                try:
                    if age_seconds(exp_raw, now) >= 0:
                        veto_active = False
                except (ValueError, TypeError):
                    veto_active = True
            if veto_active:
                return _rej(f"Systemic quant veto: {systemic.get('reason', 'Active volatility regime')}", binding='systemic_veto')
        opt_type = (intent.quote or {}).get('option_type') or next((l.get('option_type') for l in (intent.legs or ()) if isinstance(l, dict) and l.get('option_type')), None)
        if intent.effect == 'open':
            veto_st = check_discovery_veto_status(
                self.ledger.path,
                intent.symbol,
                now,
                option_type=opt_type,
                effect=intent.effect,
                require_store=(not bool(cfg.get('allow_missing_discovery_veto_store', False))),
                max_store_age_seconds=cfg.get('discovery_veto_max_age_seconds'),
            )
            if veto_st['vetoed']:
                v_bind = (
                    'discovery_veto_unavailable'
                    if veto_st['state'] in ('missing_store', 'malformed_schema', 'stale_store', 'read_error')
                    else 'discovery_veto'
                )
                return _rej(veto_st['reason'], binding=v_bind)
        if self.ledger.unresolved():
            return _rej('An earlier submission needs reconciliation', binding='unresolved_intents')
        if intent.strategy_id.startswith('legacy') or not intent.model_version:
            return _rej('Unvalidated strategy', binding='model_validation')
        model = self.ledger.model(intent.model_version)
        if not model:
            return _rej('Model has not passed promotion gates', binding='model_promotion')
        model_status = str(model.get('status') or '').strip().lower()
        model_report = model.get('report') if isinstance(model.get('report'), dict) else {}
        if model_status in ('revoked', 'retired') or model_report.get('revoked') is True or bool(model_report.get('revoked_at')):
            return _rej(
                f"Model '{intent.model_version}' registration is {model_status or 'revoked'}",
                binding='model_revoked',
            )
        if model_status not in ('pilot', 'production'):
            return _rej('Model has not passed promotion gates', binding='model_promotion')

        # C08: Verify operator authorization / evidence provenance & complete policy fingerprint
        auth_source = str(model_report.get('authorization_source') or '').strip().lower()
        if auth_source in ('reconcile', 'data_repair', 'auto_repair'):
            return _rej(
                'Data repair cannot grant production or pilot model authorization',
                binding='model_authorization',
            )

        def _has_measured_promotion_evidence(rep: dict) -> bool:
            if not isinstance(rep, dict) or not rep:
                return False
            ev_obj = rep.get('evidence') if isinstance(rep.get('evidence'), dict) else {}
            exp_raw = None
            for src in (rep, ev_obj):
                for ek in ('walk_forward_mean', 'walk_forward_mean_net_return', 'oos_net_expectancy', 'out_of_sample_mean'):
                    if src.get(ek) is not None:
                        exp_raw = src.get(ek)
                        break
                if exp_raw is not None:
                    break
            trades_raw = None
            for src in (ev_obj, rep):
                for tk in ('completed_trades', 'sample_count', 'walk_forward_signals', 'holdout_signals'):
                    val = src.get(tk)
                    if val is not None and not isinstance(val, bool):
                        try:
                            if int(val) > 0:
                                trades_raw = int(val)
                                break
                        except (TypeError, ValueError):
                            pass
                if trades_raw is not None:
                    break
            oos_pnl = rep.get('out_of_sample_net_pnl')
            if isinstance(oos_pnl, list) and len(oos_pnl) >= 20:
                try:
                    nums = [float(x) for x in oos_pnl]
                    if all(math.isfinite(x) for x in nums) and (sum(nums) / len(nums)) > 0.0:
                        return True
                except (TypeError, ValueError):
                    pass
            try:
                if (
                    exp_raw is not None
                    and not isinstance(exp_raw, bool)
                    and math.isfinite(float(exp_raw))
                    and float(exp_raw) > 0.0
                    and trades_raw is not None
                    and int(trades_raw) >= 20
                ):
                    return True
            except (TypeError, ValueError):
                pass
            if bool(rep.get('eligible_for_pilot')):
                if trades_raw is not None and int(trades_raw) >= 20:
                    return True
                if isinstance(oos_pnl, list) and len(oos_pnl) >= 20:
                    return True
            return False

        rec_asset = model_report.get('asset')
        if rec_asset and str(rec_asset).strip().lower() != intent.asset:
            return _rej(
                f"Model '{intent.model_version}' asset '{rec_asset}' incompatible with order asset '{intent.asset}'",
                binding='policy_manifest_asset',
            )
        manifest = model_report.get('policy_manifest') or model_report.get('manifest')
        m_dict = manifest if isinstance(manifest, dict) else {}
        has_any_policy_binding = (
            bool(m_dict)
            or bool(model_report.get('policy_hash'))
            or bool(model_report.get('decision_policy_hash'))
            or bool(model_report.get('risk_policy_hash'))
        )
        require_strict_manifest = (intent.asset == 'option') or bool(cfg.get('require_policy_manifest'))
        if require_strict_manifest:
            if not m_dict:
                return _rej(
                    'Model lacks required v2 policy manifest binding active configuration',
                    binding='policy_manifest_missing',
                )
            m_ver = m_dict.get('manifest_version')
            if isinstance(m_ver, bool) or not isinstance(m_ver, (int, float)) or int(m_ver) < 2:
                return _rej(
                    f"Model policy manifest version ({m_ver!r}) must be >= 2",
                    binding='policy_manifest_version',
                )
            if (
                model_report.get('operator_authorized') is not True
                or not model_report.get('authorized_at')
                or not model_report.get('authorization_digest')
            ):
                return _rej(
                    'Model requires operator_authorized=True with timestamp and tamper-evident authorization_digest',
                    binding='model_authorization',
                )
        else:
            has_op_auth_bundle = (
                model_report.get('operator_authorized') is True
                and bool(model_report.get('authorized_at'))
                and bool(model_report.get('authorization_digest'))
                and bool(m_dict.get('policy_hash') or model_report.get('policy_hash'))
            )
            has_measured_ev = _has_measured_promotion_evidence(model_report)
            if not (has_op_auth_bundle or has_measured_ev):
                return _rej(
                    'Model report lacks verified operator authorization with policy binding or measured forward evidence',
                    binding='model_authorization',
                )
        if has_any_policy_binding:
            m_asset = m_dict.get('asset')
            if m_asset and str(m_asset).strip().lower() != intent.asset:
                return _rej(
                    f"Model policy manifest asset '{m_asset}' incompatible with '{intent.asset}'",
                    binding='policy_manifest_asset',
                )
            m_strat = m_dict.get('strategy_id') or model_report.get('strategy_id')
            if m_strat and str(m_strat) != str(intent.strategy_id):
                return _rej(
                    f"Model policy manifest strategy_id '{m_strat}' mismatches '{intent.strategy_id}'",
                    binding='policy_manifest_strategy',
                )
            if intent.asset == 'option' and m_dict:
                if m_dict.get('tenor_min_dte') is not None and cfg.get('tenor_min_dte') is not None:
                    if int(m_dict['tenor_min_dte']) != int(cfg['tenor_min_dte']):
                        return _rej(
                            f"Model policy manifest tenor_min_dte ({m_dict['tenor_min_dte']}) mismatches active config ({cfg['tenor_min_dte']})",
                            binding='policy_manifest_tenor',
                        )
                if m_dict.get('tenor_max_dte') is not None and cfg.get('tenor_max_dte') is not None:
                    if int(m_dict['tenor_max_dte']) != int(cfg['tenor_max_dte']):
                        return _rej(
                            f"Model policy manifest tenor_max_dte ({m_dict['tenor_max_dte']}) mismatches active config ({cfg['tenor_max_dte']})",
                            binding='policy_manifest_tenor',
                        )
            active_code_rev = self.code_revision if self.code_revision is not None else cfg.get('code_revision')
            m_code_rev = m_dict.get('code_revision') if 'code_revision' in m_dict else model_report.get('code_revision')
            if m_code_rev and active_code_rev and str(m_code_rev).strip() != str(active_code_rev).strip():
                return _rej(
                    f"Model policy code_revision '{m_code_rev}' mismatches active '{active_code_rev}'",
                    binding='policy_manifest_code_revision',
                )
            active_art = (
                self.artifact_digests
                if self.artifact_digests is not None
                else (cfg.get('artifact_digests') if isinstance(cfg.get('artifact_digests'), dict) else None)
            )
            m_art = m_dict.get('artifact_digests') if isinstance(m_dict.get('artifact_digests'), dict) else (
                model_report.get('artifact_digests') if isinstance(model_report.get('artifact_digests'), dict) else None
            )
            if m_art and active_art is not None:
                norm_m_art = {str(k): str(v) for k, v in m_art.items() if v is not None}
                norm_a_art = {str(k): str(v) for k, v in active_art.items() if v is not None}
                if norm_m_art != norm_a_art:
                    return _rej(
                        'Model policy artifact_digests mismatch active runtime artifacts',
                        binding='policy_manifest_artifact',
                    )
            expected_m = compute_policy_manifest(
                cfg,
                asset=intent.asset,
                strategy_id=m_dict.get('strategy_id') or model_report.get('strategy_id') or intent.strategy_id,
                version=m_dict.get('version') or model_report.get('model_version') or intent.model_version,
                code_revision=(active_code_rev if active_code_rev is not None else m_code_rev),
                artifact_digests=(active_art if active_art is not None else m_art),
            )
            rec_dec_hash = m_dict.get('decision_policy_hash') or model_report.get('decision_policy_hash')
            if rec_dec_hash and str(rec_dec_hash) != str(expected_m['decision_policy_hash']):
                return _rej(
                    'Model decision_policy_hash mismatch with active configuration',
                    binding='decision_policy_hash',
                )
            rec_risk_hash = m_dict.get('risk_policy_hash') or model_report.get('risk_policy_hash')
            if rec_risk_hash and str(rec_risk_hash) != str(expected_m['risk_policy_hash']):
                return _rej(
                    'Model risk_policy_hash mismatch with active configuration',
                    binding='risk_policy_hash',
                )
            m_hash = m_dict.get('policy_hash') if isinstance(manifest, dict) else None
            rep_hash = model_report.get('policy_hash')
            if isinstance(manifest, dict) and not m_hash:
                return _rej(
                    'Model policy manifest is missing required policy_hash',
                    binding='policy_manifest_hash',
                )
            if m_hash and str(m_hash) != str(expected_m['policy_hash']):
                return _rej(
                    'Model policy manifest hash mismatch with active configuration',
                    binding='policy_manifest_hash',
                )
            if rep_hash and str(rep_hash) != str(expected_m['policy_hash']):
                return _rej(
                    'Model policy_hash mismatch with active configuration',
                    binding='policy_manifest_hash',
                )
            if model_report.get('authorization_digest'):
                expected_auth_digest = compute_policy_authorization_digest(
                    version=model_report.get('model_version') or intent.model_version,
                    status=model_status,
                    asset=intent.asset,
                    strategy_id=m_dict.get('strategy_id') or model_report.get('strategy_id') or intent.strategy_id,
                    policy_hash=expected_m['policy_hash'],
                    decision_policy_hash=expected_m['decision_policy_hash'],
                    risk_policy_hash=expected_m['risk_policy_hash'],
                    authorized_at=str(model_report.get('authorized_at') or ''),
                    authorization_reference=str(model_report.get('authorization_reference') or ''),
                    authority=str(model_report.get('authorization_source') or 'operator_cli'),
                )
                if str(model_report['authorization_digest']) != expected_auth_digest:
                    return _rej(
                        'Model operator authorization digest verification failed',
                        binding='model_authorization',
                    )

        try:
            if not intent.expires_at or age_seconds(intent.expires_at, now) >= 0:
                return _rej('Proposal expired', binding='proposal_expiry')
            if age_seconds(intent.generated_at, now) < 0:
                return _rej('Proposal timestamp is in the future', binding='proposal_timestamp')
        except ValueError:
            return _rej('Invalid proposal timestamps', binding='proposal_timestamp')
        if intent.expected_net_profit <= 0:
            return _rej('Expected profit after all costs must be positive', binding='expected_net_profit')
        if equity <= 0 or buying_power <= 0:
            return _rej('No available equity or buying power', binding='account_balances')
        pending = pending_rows
        cash_reserved = sum(r['cash'] for r in pending)
        risk_reserved = sum(r['risk'] for r in pending)
        base_reserve = equity * cfg['cash_reserve_fraction']
        eff_reserve = base_reserve
        if base_reserve > 0 and cfg.get('limited_margin_unsettled_enabled', True):
            is_lim_margin = bool(account.get('limited_margin')) or str(account.get('account_type', '')) == 'limited_margin'
            unsettled = float(account.get('unsettled_funds') or 0.0)
            if is_lim_margin and unsettled > 0.0:
                floor = min(base_reserve, max(15.0, equity * 0.01))
                eff_reserve = max(floor, base_reserve - unsettled)

        hard_agg = float(cfg['hard_aggregate_risk_ceiling']) if cfg.get('hard_aggregate_risk_ceiling') is not None else None
        hard_opt_loss = float(cfg['hard_options_loss_ceiling']) if cfg.get('hard_options_loss_ceiling') is not None else None
        hard_theme = float(cfg['hard_theme_ceiling']) if cfg.get('hard_theme_ceiling') is not None else None
        hard_cash_usd = float(cfg['hard_cash_floor_usd']) if cfg.get('hard_cash_floor_usd') is not None else None
        hard_cash_frac = float(cfg['hard_cash_floor_nav_fraction']) if cfg.get('hard_cash_floor_nav_fraction') is not None else None
        has_hard_cash_floor = (hard_cash_usd is not None) or (hard_cash_frac is not None)
        hard_cash_floor = (
            round(max(hard_cash_usd or 0.0, equity * (hard_cash_frac or 0.0)), 2)
            if has_hard_cash_floor
            else 0.0
        )
        try:
            acct_cash_fresh = float(money(account['cash'])) if account.get('cash') is not None else buying_power
        except (ValueError, KeyError, TypeError):
            return _rej('Account cash balance unavailable', binding='account_balances')

        # Compute per-trade allowed fraction (C08: enforce pilot cap independently for options too!)
        if intent.asset == 'option':
            base_opt_frac = float(account.get('dynamic_option_risk_fraction') or cfg.get('option_risk_fraction', cfg['production_risk_fraction']))
            if model['status'] == 'pilot':
                if cfg.get('pilot_option_risk_fraction') is not None:
                    pilot_opt_cap = float(cfg['pilot_option_risk_fraction'])
                else:
                    pilot_eq_f = float(cfg.get('pilot_risk_fraction', 0.005))
                    pilot_opt_cap = min(
                        max(pilot_eq_f, pilot_eq_f * 4.0),
                        base_opt_frac * 0.5 if base_opt_frac > pilot_eq_f else pilot_eq_f,
                    )
                allowed_fraction = min(base_opt_frac, pilot_opt_cap)
            elif bool(account.get('is_apex_aligned')):
                apex_cfg_cap = float(cfg.get('apex_option_risk_max_fraction', 0.24))
                if hard_opt_loss is not None:
                    apex_cfg_cap = min(apex_cfg_cap, hard_opt_loss)
                apex_opt_frac = min(apex_cfg_cap, float(account.get('apex_option_risk_fraction') or apex_cfg_cap))
                allowed_fraction = max(base_opt_frac, apex_opt_frac)
            else:
                allowed_fraction = base_opt_frac
        else:
            if model['status'] == 'pilot':
                allowed_fraction = min(float(cfg['pilot_risk_fraction']), float(cfg['absolute_risk_fraction']))
            else:
                base_eq_frac = float(cfg['production_risk_fraction'])
                abs_eq_frac = float(cfg['absolute_risk_fraction'])
                is_apex_eq = bool(account.get('is_apex_aligned'))
                dyn_eq_raw = account.get('dynamic_equity_risk_fraction')
                eq_apex_mult = max(1.0, min(1.30, float(account.get('apex_equity_size_mult') or 1.30))) if is_apex_eq else 1.0
                if dyn_eq_raw is not None:
                    dyn_eq_frac = float(dyn_eq_raw)
                    eq_ceil = abs_eq_frac * (1.30 if (is_apex_eq or intent.strategy_id == 'high_score_equity_intraday') else 1.0)
                    allowed_fraction = min(dyn_eq_frac, eq_ceil)
                elif is_apex_eq:
                    allowed_fraction = min(base_eq_frac * eq_apex_mult, abs_eq_frac * eq_apex_mult)
                else:
                    allowed_fraction = min(base_eq_frac, abs_eq_frac)

        # Compute outer-ceiling-enforced portfolio fractions directly from trusted config (L05)
        raw_agg_frac = float(account.get('dynamic_aggregate_risk_fraction') or cfg['aggregate_risk_fraction'])
        if intent.asset == 'option' and bool(account.get('is_apex_aligned')) and model['status'] != 'pilot':
            raw_agg_frac = max(raw_agg_frac, allowed_fraction)
        agg_capped_by_hard = bool(hard_agg is not None and raw_agg_frac > hard_agg)
        agg_frac = min(raw_agg_frac, hard_agg) if hard_agg is not None else raw_agg_frac

        eff_issuer_frac = (
            max(float(cfg['issuer_fraction']), allowed_fraction + 0.05)
            if intent.asset == 'option' else float(account.get('dynamic_issuer_fraction') or cfg['issuer_fraction'])
        )

        raw_opt_loss_frac = float(account.get('dynamic_options_loss_fraction') or cfg['options_loss_fraction'])
        opt_loss_capped_by_hard = bool(hard_opt_loss is not None and raw_opt_loss_frac > hard_opt_loss)
        opt_loss_frac = min(raw_opt_loss_frac, hard_opt_loss) if hard_opt_loss is not None else raw_opt_loss_frac

        raw_theme_frac = (
            max(float(cfg['theme_fraction']), float(account.get('dynamic_options_loss_fraction') or 0.0) + 0.05)
            if intent.asset == 'option' else float(cfg['theme_fraction'])
        )
        theme_capped_by_hard = bool(hard_theme is not None and raw_theme_frac > hard_theme)
        eff_theme_frac = min(raw_theme_frac, hard_theme) if hard_theme is not None else raw_theme_frac

        effective_limits = {
            'config_hash': cfg_hash,
            'model_status': model['status'],
            'per_trade_risk_fraction': round(allowed_fraction, 6),
            'per_trade_risk_usd': round(equity * allowed_fraction, 2),
            'aggregate_risk_fraction': round(agg_frac, 6),
            'aggregate_risk_usd': round(equity * agg_frac, 2),
            'issuer_fraction': round(eff_issuer_frac, 6),
            'issuer_usd': round(equity * eff_issuer_frac, 2),
            'theme_fraction': round(eff_theme_frac, 6),
            'theme_usd': round(equity * eff_theme_frac, 2),
            'buying_power_after_reserve_usd': round(max(0.0, buying_power - cash_reserved - eff_reserve), 2),
            'hard_aggregate_risk_ceiling': hard_agg,
            'hard_options_loss_ceiling': hard_opt_loss,
            'hard_theme_ceiling': hard_theme,
            'hard_cash_floor_usd': hard_cash_usd,
            'hard_cash_floor_nav_fraction': hard_cash_frac,
            'effective_hard_cash_floor_usd': hard_cash_floor if has_hard_cash_floor else None,
        }
        if intent.asset == 'option':
            effective_limits['options_loss_fraction'] = round(opt_loss_frac, 6)
            effective_limits['options_loss_usd'] = round(equity * opt_loss_frac, 2)

        # L05: Final-admission hard cash floor directly from trusted config & fresh account cash/BP
        # Applies to EVERY opening intent (equity AND option), never bypassed by upstream hints or options_centric_mode=False.
        hard_cash_headroom = None
        if has_hard_cash_floor and hard_cash_floor > 0.0:
            avail_cash_for_hard = min(acct_cash_fresh, buying_power)
            remaining_after_order = avail_cash_for_hard - cash_reserved - cash
            hard_cash_headroom = remaining_after_order - hard_cash_floor
            if remaining_after_order < hard_cash_floor - 1e-6:
                return _rej(
                    f'Opening order breaches hard cash floor (${hard_cash_floor:.2f}): '
                    f'remaining cash ${remaining_after_order:.2f} < ${hard_cash_floor:.2f}',
                    binding='hard_cash_floor',
                    limits=effective_limits,
                )

        bp_headroom = max(0.0, buying_power - cash_reserved - eff_reserve)
        if cash > bp_headroom:
            return _rej('Insufficient uncommitted buying power after reserve', binding='buying_power_reserve', limits=effective_limits)
        if loss > equity * allowed_fraction:
            b_key = 'pilot_option_risk_cap' if (intent.asset == 'option' and model['status'] == 'pilot') else 'per_trade_risk_fraction'
            return _rej('Per-trade loss budget exceeded', binding=b_key, limits=effective_limits)
        planned_risk_now = float(account.get('planned_risk', equity))
        if loss + risk_reserved + planned_risk_now > equity * agg_frac:
            b_key = 'hard_aggregate_risk_ceiling' if agg_capped_by_hard else 'aggregate_risk_fraction'
            return _rej('Aggregate planned risk exceeded or unknown', binding=b_key, limits=effective_limits)
        issuer = float(positions.get(intent.symbol, {}).get('market_value', 0))
        issuer += float(account.get('option_exposure', {}).get(intent.symbol, 0))
        for row in pending:
            p = json.loads(row['payload'])
            if p['symbol'] == intent.symbol:
                issuer += float(p['quantity']) * float(p['limit_price']) * (100 if p['asset'] == 'option' else 1)
        if issuer + notional > equity * eff_issuer_frac:
            return _rej('Issuer exposure ceiling exceeded', binding='issuer_fraction', limits=effective_limits)
        theme = intent.theme
        theme_value = float(account.get('theme_exposure', {}).get(theme, 0))
        if theme_value + notional > equity * eff_theme_frac:
            b_key = 'hard_theme_ceiling' if theme_capped_by_hard else 'theme_fraction'
            return _rej('Theme exposure ceiling exceeded', binding=b_key, limits=effective_limits)
        opt_headroom = None
        if intent.asset == 'option':
            is_opt_centric_eval = bool(account.get('options_centric_mode'))
            min_padding_usd = float(cfg.get('cash_floor_usd', cfg.get('options_continuation_padding_usd', 1000.0))) if is_opt_centric_eval else float(cfg.get('options_continuation_padding_usd', 1000.0))
            padding_frac = float(cfg.get('cash_floor_nav_fraction', 0.30)) if is_opt_centric_eval else float(cfg.get('options_continuation_padding_fraction', 1.0 / 3.0))
            if bool(account.get('is_perfect_storm')):
                storm_floor = round(max(min(min_padding_usd, 750.0), equity * min(padding_frac, 0.20)), 2)
                dyn_pad = account.get('dynamic_continuation_padding_usd')
                continuation_padding = round(max(storm_floor, float(dyn_pad)), 2) if dyn_pad is not None else storm_floor
            else:
                continuation_padding = round(max(min_padding_usd, equity * padding_frac), 2)
            padding_raised_by_hard = bool(has_hard_cash_floor and hard_cash_floor > continuation_padding)
            if has_hard_cash_floor:
                continuation_padding = round(max(continuation_padding, hard_cash_floor), 2)
            pos_total_mv = 0.0
            pos_locked_mv = 0.0
            for s, p in positions.items():
                qty = float(p.get('quantity') or 0.0)
                sell_q = float(p.get('sellable', qty) or 0.0)
                mv = float(p.get('market_value') or 0.0)
                if mv <= 0.0 and qty > 0.0:
                    px = float(
                        (account.get('quotes', {}).get(s) or {}).get('bid')
                        or p.get('last_trade_price')
                        or p.get('average_cost')
                        or 0.0
                    )
                    mv = qty * px
                if qty > 0.0 and mv > 0.0:
                    pos_total_mv += mv
                    pos_locked_mv += mv * max(0.0, min(1.0, (qty - sell_q) / qty))
            acct_cash_now = acct_cash_fresh
            if 'equity_value' in account and account.get('equity_value') is not None:
                raw_eq_val = max(pos_total_mv, float(account.get('equity_value') or 0.0))
            elif pos_total_mv > 0.0:
                raw_eq_val = pos_total_mv
            else:
                raw_eq_val = max(0.0, equity - float(account.get('options_value') or account.get('options_maximum_loss') or 0.0) - acct_cash_now)
            sellable_eq_val = max(0.0, raw_eq_val - pos_locked_mv)
            real_liquidatable_assets = sellable_eq_val + acct_cash_now
            current_opt_loss_eval = float(account.get('options_maximum_loss', 0) or 0.0)
            deployed_opt_eval = current_opt_loss_eval if is_opt_centric_eval else 0.0
            hard_liquidation_cap = max(0.0, min(equity - continuation_padding, real_liquidatable_assets + deployed_opt_eval - continuation_padding))
            total_opt_loss_after = loss + current_opt_loss_eval + risk_reserved
            effective_limits['continuation_padding_usd'] = continuation_padding
            effective_limits['hard_liquidation_cap_usd'] = round(hard_liquidation_cap, 2)
            if total_opt_loss_after > hard_liquidation_cap or (real_liquidatable_assets - cash_reserved - loss) < continuation_padding - 1e-6:
                b_pad = 'hard_cash_floor' if padding_raised_by_hard else 'continuation_padding'
                return _rej('Options maximum-loss exceeds liquidatable real holdings above continuation padding', binding=b_pad, limits=effective_limits)
            if total_opt_loss_after > equity * opt_loss_frac:
                b_key = 'hard_options_loss_ceiling' if opt_loss_capped_by_hard else 'options_loss_fraction'
                return _rej('Options maximum-loss budget exceeded', binding=b_key, limits=effective_limits)
            opt_headroom = (equity * opt_loss_frac) - total_opt_loss_after
            if intent.effect == 'open':
                regime = str(account.get('market_regime') or account.get('regime') or cfg.get('market_regime', 'BULL')).upper()
                if cash_reserved > 0.0:
                    base_liq_for_g = (
                        real_liquidatable_assets
                        if bool(account.get('allow_equity_backed_cash_floor') or account.get('is_perfect_storm'))
                        else acct_cash_now
                    )
                    account_for_greeks = {**account, 'cash_reserved': cash_reserved, 'liquidatable_reserve': max(0.0, base_liq_for_g - cash_reserved)}
                else:
                    account_for_greeks = (
                        {**account, 'cash_reserved': 0.0, 'liquidatable_reserve': real_liquidatable_assets}
                        if bool(account.get('allow_equity_backed_cash_floor') or account.get('is_perfect_storm'))
                        else {**account, 'cash_reserved': 0.0}
                    )
                greeks = self.greek_engine.calculate_portfolio_greeks(account_for_greeks)
                admitted, reason, max_contracts = self.greek_engine.evaluate_greek_admission(
                    greeks, intent, account_for_greeks, regime=regime
                )
                if not admitted:
                    g_bind = 'hard_cash_floor' if 'hard cash floor' in str(reason).lower() else 'portfolio_greeks'
                    return _rej(reason, binding=g_bind, limits=effective_limits)
        if intent.asset == 'equity' and intent.effect == 'open' and intent.strategy_id == 'high_score_equity_intraday':
            min_eq_4210 = float(cfg.get('intraday_margin_min_equity_usd', 2000.0))
            if equity < min_eq_4210 and not bool(cfg.get('high_score_equity_allow_sub2k_swing', False)):
                return _rej('High-score intraday equity requires FINRA 4210 minimum equity floor', binding='finra_4210_floor', limits=effective_limits)
            cash_floor = round(max(
                float(cfg.get('cash_floor_usd', 1000.0)),
                equity * float(cfg.get('cash_floor_nav_fraction', 0.30)),
                hard_cash_floor,
            ), 2)
            acct_cash_eq = acct_cash_fresh
            unset_eq = float(account.get('unsettled_funds') or 0.0)
            is_lim_margin_eq = bool(account.get('limited_margin')) or str(account.get('account_type', '')) == 'limited_margin'
            if (
                cash_floor <= 0.0
                and bool(cfg.get('limited_margin_unsettled_enabled', True))
                and is_lim_margin_eq
                and unset_eq > 0.0
            ):
                eff_cash_eq = min(buying_power, acct_cash_eq + unset_eq)
            else:
                eff_cash_eq = min(buying_power, acct_cash_eq)
            if (eff_cash_eq - cash_reserved - cash) < cash_floor - 1e-6:
                b_cf = 'hard_cash_floor' if (has_hard_cash_floor and hard_cash_floor >= cash_floor - 1e-6) else 'cash_floor'
                return _rej('High-score intraday equity breaches untouchable cash floor', binding=b_cf, limits=effective_limits)
            sniper_map = self.ledger.get('intraday_sniper_equities') or {}
            sniper_syms_held = {
                s for s in (sniper_map.keys() if isinstance(sniper_map, dict) else ())
                if s in positions and float((positions.get(s) or {}).get('quantity') or 0.0) > 0.0
            }
            pending_sniper_cash = 0.0
            pending_sniper_syms = set()
            for row in pending:
                p_row = json.loads(row['payload'])
                if p_row.get('asset') == 'equity' and p_row.get('effect') == 'open' and p_row.get('strategy_id') == 'high_score_equity_intraday':
                    pending_sniper_cash += float(row.get('cash') or 0.0)
                    if p_row.get('symbol'):
                        pending_sniper_syms.add(str(p_row['symbol']))
            active_sniper_syms = sniper_syms_held | pending_sniper_syms
            eq_regime_raw = str(account.get('market_regime') or account.get('regime') or '').strip().upper()
            is_eq_bull = eq_regime_raw.startswith('BULL')
            is_eq_bear = eq_regime_raw.startswith('BEAR')
            if account.get('dynamic_high_score_equity_max_positions') is not None:
                max_sniper_pos = int(account['dynamic_high_score_equity_max_positions'])
            elif is_eq_bull and 'high_score_equity_bull_max_positions' in cfg:
                max_sniper_pos = int(cfg['high_score_equity_bull_max_positions'])
            elif is_eq_bear and 'high_score_equity_bear_max_positions' in cfg:
                max_sniper_pos = int(cfg['high_score_equity_bear_max_positions'])
            else:
                max_sniper_pos = int(cfg.get('high_score_equity_max_positions', 2))
            if intent.symbol not in active_sniper_syms and len(active_sniper_syms) >= max_sniper_pos:
                return _rej('High-score intraday equity max positions reached', binding='high_score_max_positions', limits=effective_limits)
            current_sniper_mv = 0.0
            for s_h in sniper_syms_held:
                p_h = positions.get(s_h) or {}
                mv_h = float(p_h.get('market_value') or 0.0)
                if mv_h <= 0.0:
                    mv_h = float(p_h.get('quantity') or 0.0) * float(p_h.get('average_cost') or p_h.get('last_trade_price') or 0.0)
                current_sniper_mv += max(0.0, mv_h)
            if account.get('dynamic_high_score_equity_max_nav_fraction') is not None:
                max_sleeve_frac = float(account['dynamic_high_score_equity_max_nav_fraction'])
            elif is_eq_bull and 'high_score_equity_bull_max_nav_fraction' in cfg:
                max_sleeve_frac = float(cfg['high_score_equity_bull_max_nav_fraction'])
            elif is_eq_bear and 'high_score_equity_bear_max_nav_fraction' in cfg:
                max_sleeve_frac = float(cfg['high_score_equity_bear_max_nav_fraction'])
            else:
                max_sleeve_frac = float(cfg.get('high_score_equity_max_nav_fraction', 0.16))
            max_sleeve_usd = equity * max_sleeve_frac
            if current_sniper_mv + pending_sniper_cash + notional > max_sleeve_usd + 1e-2:
                return _rej('High-score intraday equity sleeve cap exceeded', binding='high_score_sleeve_cap', limits=effective_limits)
        if intent.symbol not in positions and len(positions) >= cfg['max_positions']:
            return _rej('Position count ceiling exceeded', binding='max_positions', limits=effective_limits)

        # Determine tightest (winning) constraint among active dollar budgets (L05)
        headrooms = {
            'buying_power_reserve': bp_headroom - cash,
            ('pilot_option_risk_cap' if (intent.asset == 'option' and model['status'] == 'pilot') else 'per_trade_risk_fraction'): (equity * allowed_fraction) - loss,
            ('hard_aggregate_risk_ceiling' if agg_capped_by_hard else 'aggregate_risk_fraction'): (equity * agg_frac) - (loss + risk_reserved + planned_risk_now),
            'issuer_fraction': (equity * eff_issuer_frac) - (issuer + notional),
            ('hard_theme_ceiling' if theme_capped_by_hard else 'theme_fraction'): (equity * eff_theme_frac) - (theme_value + notional),
        }
        if opt_headroom is not None:
            headrooms['hard_options_loss_ceiling' if opt_loss_capped_by_hard else 'options_loss_fraction'] = opt_headroom
        if hard_cash_headroom is not None:
            headrooms['hard_cash_floor'] = hard_cash_headroom
        winning_constraint = min(headrooms, key=headrooms.get)
        return RiskDecision(
            True,
            'Passed account-wide entry gate',
            cash,
            loss,
            config_hash=cfg_hash,
            effective_limits=effective_limits,
            binding_constraint=winning_constraint,
        )


def build_authorized_resume_checkpoint(
    marks,
    halt_state,
    current_equity,
    observed_at=None,
    reason='operator_authorized_resume',
    cfg=None,
    allow_manual_override=False,
    allow_weekly_reset=False,
):
    """Build a fail-closed, auditable intraday resume checkpoint for day_pnl halts.

    Re-anchors ONLY `day_start` to `current_equity` so further intraday losses from the resume
    point remain protected by `daily_loss_fraction`, while preserving `week_start`, `peak`,
    `baseline`, FINRA Rule 4210 `$2,000` minimum equity floor, and `max($1,000, 30% NAV)` cash floor.
    """
    cfg_d = dict(cfg or {})
    acct_num = str(cfg_d.get('account_number') or '').strip()
    if acct_num == QUARANTINED_CRYPTO_ACCOUNT:
        raise ValueError('Quarantined crypto accounts are prohibited from halt resume')
    try:
        eq = float(current_equity)
    except (TypeError, ValueError) as exc:
        raise ValueError('Current equity must be finite and positive') from exc
    if not math.isfinite(eq) or eq <= 0.0:
        raise ValueError('Current equity must be finite and positive')

    min_eq_4210 = float(cfg_d.get('intraday_margin_min_equity_usd', 2000.0))
    if eq < min_eq_4210:
        raise ValueError(
            f'Cannot resume below FINRA Rule 4210 minimum equity floor (${eq:.2f} < ${min_eq_4210:.2f})'
        )
    if not isinstance(marks, dict) or not marks.get('day') or not marks.get('week'):
        raise ValueError('Valid risk_marks state with day and week is required')

    if halt_state is not None:
        if not isinstance(halt_state, dict):
            if not allow_manual_override:
                raise ValueError('Non-standard halt state requires allow_manual_override=True')
        else:
            raw_reasons = halt_state.get('reasons')
            is_auto_reasons = isinstance(raw_reasons, (list, tuple)) and len(raw_reasons) > 0 and ('reason' not in halt_state)
            if not is_auto_reasons:
                if not allow_manual_override:
                    raise ValueError('Manual operator halt requires allow_manual_override=True')
            else:
                allowed_auto = {'day_pnl limit exceeded'}
                if allow_manual_override and allow_weekly_reset:
                    allowed_auto.add('week_pnl limit exceeded')
                non_daily = [str(r) for r in raw_reasons if str(r) not in allowed_auto]
                if non_daily:
                    raise ValueError(f'Cannot intraday-resume non-daily halt reasons: {non_daily}')

    daily_frac = float(cfg_d.get('daily_loss_fraction', 0.03))
    weekly_frac = float(cfg_d.get('weekly_loss_fraction', 0.06))
    dd_frac = float(cfg_d.get('drawdown_fraction', 0.15))

    week_start = float(marks.get('week_start') or 0.0)
    peak = float(marks.get('peak') or 0.0)
    week_pnl = round(eq - week_start, 4) if week_start > 0.0 else 0.0
    drawdown = round(max(0.0, peak - eq), 4) if peak > 0.0 else 0.0
    weekly_reset_applied = False

    if week_start > 0.0 and week_pnl <= -week_start * weekly_frac:
        if not (allow_manual_override and allow_weekly_reset):
            raise ValueError(
                f'Cannot resume: weekly_loss_fraction limit is breached (week_pnl=${week_pnl:.2f}, limit=-${week_start * weekly_frac:.2f})'
            )
        weekly_reset_applied = True
    if peak > 0.0 and drawdown >= peak * dd_frac:
        raise ValueError(
            f'Cannot resume: drawdown_fraction limit is breached (drawdown=${drawdown:.2f}, limit=${peak * dd_frac:.2f})'
        )

    if observed_at is None:
        obs_iso = utcnow()
    else:
        obs_dt = parse_timestamp(str(observed_at))
        obs_iso = obs_dt.astimezone(timezone.utc).isoformat()

    day_str = str(marks['day'])
    same_resume_day = str(marks.get('intraday_resume_day') or '') == day_str
    prior_day_start = float(marks.get('day_start') or eq)
    pre_resume_day_start = (
        float(marks['pre_resume_day_start'])
        if (same_resume_day and marks.get('pre_resume_day_start') is not None)
        else prior_day_start
    )
    resume_count = (int(marks.get('intraday_resume_count') or 0) + 1) if same_resume_day else 1

    updated = dict(marks)
    updated['pre_resume_day_start'] = round(pre_resume_day_start, 4)
    updated['day_start'] = round(eq, 4)
    updated['last_equity'] = round(eq, 4)
    updated['day_pnl'] = 0.0
    if weekly_reset_applied or (allow_manual_override and allow_weekly_reset):
        updated['pre_resume_week_start'] = round(week_start if week_start > 0.0 else eq, 4)
        updated['week_start'] = round(eq, 4)
        updated['week_pnl'] = 0.0
        updated['resume_epoch_at'] = obs_iso
        eff_week_start = eq
    else:
        updated['week_pnl'] = week_pnl
        eff_week_start = week_start
    updated['drawdown'] = drawdown
    updated['regular_open_anchored'] = day_str
    updated['spike_confirmations'] = 0
    updated['spike_candidate_equity'] = round(eq, 4)
    updated['spike_candidate_at'] = None
    updated['intraday_resume_at'] = obs_iso
    updated['intraday_resume_day'] = day_str
    updated['intraday_resume_equity'] = round(eq, 4)
    updated['intraday_resume_reason'] = str(reason or 'operator_authorized_resume')
    updated['intraday_resume_count'] = resume_count
    updated['prior_halt'] = halt_state

    cash_floor_usd = round(
        max(
            float(cfg_d.get('cash_floor_usd', 1000.0)),
            eq * float(cfg_d.get('cash_floor_nav_fraction', 0.30)),
        ),
        2,
    )
    return {
        'observed_at': obs_iso,
        'resume_equity': round(eq, 4),
        'pre_resume_day_start': round(pre_resume_day_start, 4),
        'pre_resume_week_start': updated.get('pre_resume_week_start'),
        'weekly_reset': bool(weekly_reset_applied or (allow_manual_override and allow_weekly_reset)),
        'intraday_resume_at': obs_iso,
        'intraday_resume_day': day_str,
        'intraday_resume_count': resume_count,
        'daily_halt_floor': round(eq * (1.0 - daily_frac), 2),
        'weekly_halt_floor': round(eff_week_start * (1.0 - weekly_frac), 2) if eff_week_start > 0.0 else 0.0,
        'drawdown_halt_floor': round(peak * (1.0 - dd_frac), 2) if peak > 0.0 else 0.0,
        'finra_4210_floor': round(min_eq_4210, 2),
        'cash_floor_usd': cash_floor_usd,
        'prior_halt': halt_state,
        'risk_marks': updated,
    }


def apply_authorized_halt_resume(
    ledger,
    cfg,
    current_equity=None,
    observed_at=None,
    reason='operator_authorized_resume',
    allow_manual_override=False,
    allow_weekly_reset=False,
):
    """Atomically apply an authorized intraday halt resume checkpoint to control.db."""
    cfg_d = dict(cfg or {})
    if str(cfg_d.get('account_number') or '').strip() == QUARANTINED_CRYPTO_ACCOUNT:
        raise ValueError('Quarantined crypto accounts are prohibited from halt resume')

    with ledger.transaction() as c:
        def _load_state(key):
            row = c.execute('SELECT value FROM state WHERE key=?', (key,)).fetchone()
            return json.loads(row[0]) if row else None

        marks = _load_state('risk_marks')
        halt_state = _load_state('halt')
        raw_halt_reasons = _load_state('halt_reasons')
        acct_state = _load_state('account') or {}
        from .accounting import load_halt_reasons, summarize_halt_reasons
        active_reasons = load_halt_reasons(raw_halt_reasons, halt_state)
        eff_halt_state = summarize_halt_reasons(active_reasons) if active_reasons else halt_state
        cfg_acct = str(cfg_d.get('account_number') or '').strip()
        state_acct = str(acct_state.get('account_number') or '').strip() if isinstance(acct_state, dict) else ''
        if state_acct == QUARANTINED_CRYPTO_ACCOUNT:
            raise ValueError('Quarantined crypto account state detected')
        if cfg_acct and state_acct and state_acct != cfg_acct:
            raise ValueError(f'Account mismatch between config ({cfg_acct}) and ledger state ({state_acct})')
        unres_row = c.execute(
            "SELECT ref_id, state FROM intents WHERE state IN ('submitting', 'unknown', 'reserved') LIMIT 1"
        ).fetchone()
        if unres_row:
            raise ValueError(f'Cannot resume while unresolved submission exists ({unres_row[0]}:{unres_row[1]})')
        eq_val = current_equity if current_equity is not None else (acct_state.get('equity') if isinstance(acct_state, dict) else None)
        checkpoint = build_authorized_resume_checkpoint(
            marks=marks,
            halt_state=eff_halt_state,
            current_equity=eq_val,
            observed_at=observed_at,
            reason=reason,
            cfg=cfg_d,
            allow_manual_override=allow_manual_override,
            allow_weekly_reset=allow_weekly_reset,
        )
        # Clear ONLY the explicitly authorized halt reason keys (never drop unrelated/drawdown reasons)
        remaining_reasons = dict(active_reasons)
        remaining_reasons.pop('risk_daily', None)
        if allow_manual_override and allow_weekly_reset:
            remaining_reasons.pop('risk_weekly', None)
        if allow_manual_override:
            remaining_reasons.pop('operator', None)
        new_halt_summary = summarize_halt_reasons(remaining_reasons)
        obs_iso = checkpoint['observed_at']
        audit_payload = {
            'observed_at': obs_iso,
            'account_number': str(cfg_d.get('account_number') or ''),
            'reason': str(reason or 'operator_authorized_resume'),
            'resume_equity': checkpoint['resume_equity'],
            'pre_resume_day_start': checkpoint['pre_resume_day_start'],
            'pre_resume_week_start': checkpoint.get('pre_resume_week_start'),
            'weekly_reset': bool(checkpoint.get('weekly_reset')),
            'intraday_resume_day': checkpoint['intraday_resume_day'],
            'intraday_resume_count': checkpoint['intraday_resume_count'],
            'daily_halt_floor': checkpoint['daily_halt_floor'],
            'weekly_halt_floor': checkpoint['weekly_halt_floor'],
            'drawdown_halt_floor': checkpoint['drawdown_halt_floor'],
            'finra_4210_floor': checkpoint['finra_4210_floor'],
            'cash_floor_usd': checkpoint['cash_floor_usd'],
            'prior_halt': eff_halt_state,
            'remaining_halt_keys': sorted(remaining_reasons.keys()),
        }
        c.execute('INSERT OR REPLACE INTO state VALUES (?,?)', ('risk_marks', json.dumps(checkpoint['risk_marks'])))
        c.execute('INSERT OR REPLACE INTO state VALUES (?,?)', ('halt_reasons', json.dumps(remaining_reasons)))
        c.execute('INSERT OR REPLACE INTO state VALUES (?,?)', ('halt', json.dumps(new_halt_summary)))
        c.execute(
            'INSERT OR IGNORE INTO events VALUES (?,?,?,?)',
            (f'halt_resume:{obs_iso}', 'operator_halt_resume', json.dumps(audit_payload), obs_iso),
        )
    return {'resumed': new_halt_summary is None, 'remaining_halt_reasons': remaining_reasons, **checkpoint}
