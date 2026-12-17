"""Public filings, federal awards and cybersecurity evidence on a rotating universe."""
import json
import math
import os
import re
import time
import urllib.error
import xml.etree.ElementTree as ET
from datetime import datetime,timezone,timedelta
from zoneinfo import ZoneInfo
from .discovery_common import Worker,fetch,finite
from .types import parse_timestamp,utcnow


_LEGAL_SUFFIX_TOKENS = {
    'inc', 'incorporated', 'corp', 'corporation', 'co', 'company', 'ltd', 'limited',
    'plc', 'llc', 'lp', 'holdings', 'holding', 'group', 'the', 'nv', 'sa', 'ag',
    'se', 'de', 'del', 'new', 'common', 'stock', 'class', 'adr', 'ads', 'shs'
}

_INDUSTRY_DESCRIPTOR_TOKENS = {
    'technologies', 'technology', 'systems', 'system', 'solutions', 'platforms',
    'software', 'networks', 'network', 'communications', 'enterprises',
    'international', 'micro', 'devices', 'laboratories', 'labs'
}

_VENDOR_ISSUER_ALIASES = {
    'google': [['alphabet']],
    'android': [['alphabet']],
    'ibm': [['international', 'business', 'machines'], ['ibm']],
    'red hat': [['international', 'business', 'machines'], ['red', 'hat']],
    'vmware': [['broadcom'], ['vmware']],
    'splunk': [['cisco'], ['splunk']],
    'f5': [['f5']],
    'hp': [['hp'], ['hewlett', 'packard']],
    'hpe': [['hewlett', 'packard', 'enterprise']],
    'checkpoint': [['check', 'point']],
    'check point': [['check', 'point']],
}


def _normalize_utc_optional(ts_raw):
    """Normalizes an explicit timestamp string to UTC ISO; returns None when absent or date-only."""
    s = str(ts_raw or '').strip()
    if not s or len(s) <= 10:
        return None
    try:
        try:
            dt = parse_timestamp(s)
        except ValueError:
            dt = parse_timestamp(s + '+00:00')
        return dt.astimezone(timezone.utc).isoformat()
    except Exception:
        return None


def evidence_observed_at(date, now=None):
    """Preserve source event date as observed_at so historical filings do not reset to utcnow()."""
    now_dt = now or datetime.now(timezone.utc)
    s = str(date or '').strip()
    if not s:
        return now_dt.isoformat() if now else utcnow()
    if len(s) <= 10:
        et_day_iso = now_dt.astimezone(ZoneInfo('America/New_York')).date().isoformat()
        if s[:10] in (now_dt.date().isoformat(), et_day_iso):
            return now_dt.isoformat() if now else utcnow()
        return datetime.fromisoformat(s[:10]).replace(tzinfo=timezone.utc).isoformat()
    try:
        try:
            dt = parse_timestamp(s)
        except ValueError:
            dt = parse_timestamp(s + '+00:00')
        return dt.astimezone(timezone.utc).isoformat()
    except Exception:
        return datetime.fromisoformat(s[:10]).replace(tzinfo=timezone.utc).isoformat()


def evidence_expiry(date, window_days=30):
    """Expiration follows the source event date; rereading cannot renew a catalyst."""
    return (datetime.fromisoformat(date[:10]).replace(tzinfo=timezone.utc)+timedelta(days=window_days+1)).isoformat()


def vendor_matches_issuer(vendor, company_name):
    """Strict word-boundary and primary-issuer matching to prevent CISA vendor substring false positives."""
    v_raw = str(vendor or '').strip().lower()
    c_raw = str(company_name or '').strip().lower()
    if not v_raw or not c_raw:
        return False
    v_tokens = [t for t in re.findall(r'[a-z0-9]+', v_raw) if t]
    c_tokens = [t for t in re.findall(r'[a-z0-9]+', c_raw) if t]
    if not v_tokens or not c_tokens:
        return False
    v_legal = [t for t in v_tokens if t not in _LEGAL_SUFFIX_TOKENS] or v_tokens
    c_legal = [t for t in c_tokens if t not in _LEGAL_SUFFIX_TOKENS] or c_tokens
    v_key = ' '.join(v_legal)
    if v_key in _VENDOR_ISSUER_ALIASES:
        for alias in _VENDOR_ISSUER_ALIASES[v_key]:
            if c_legal[:len(alias)] == alias and set(c_legal[len(alias):]).issubset(_INDUSTRY_DESCRIPTOR_TOKENS):
                return True
    if len(v_raw) < 4:
        return False
    if v_legal == c_legal:
        return True
    if c_legal[:len(v_legal)] == v_legal and set(c_legal[len(v_legal):]).issubset(_INDUSTRY_DESCRIPTOR_TOKENS):
        return True
    if v_legal[:len(c_legal)] == c_legal and set(v_legal[len(c_legal):]).issubset(_INDUSTRY_DESCRIPTOR_TOKENS):
        return True
    return False


_CSUITE_TITLE_RE = re.compile(
    r'\b(?:ceo|chief\s+executive|cfo|chief\s+financial|coo|chief\s+operating|'
    r'cto|chief\s+technology|cio|chief\s+information|cmo|chief\s+marketing|'
    r'president|chair(?:man|person|woman)|general\s+counsel|evp|svp|'
    r'chief\s+[a-z]+\s+officer)\b',
    re.I,
)


def _parse_sec_fact_duration_days(fct):
    """Computes reporting-period duration in days from start_date/end_date or period range,
    falling back to explicit duration_days for mock compatibility."""
    if not isinstance(fct, dict):
        return 0
    explicit = fct.get('duration_days')
    if explicit is not None:
        try:
            d_exp = int(explicit)
            if d_exp > 0:
                return d_exp
        except (TypeError, ValueError):
            pass
    s_raw = str(fct.get('start_date') or fct.get('period_start') or '')[:10]
    e_raw = str(fct.get('end_date') or fct.get('period_end') or '')[:10]
    if (not s_raw or not e_raw) and '/' in str(fct.get('period') or ''):
        p_parts = str(fct.get('period')).split('/', 1)
        s_raw = s_raw or p_parts[0].strip()[:10]
        e_raw = e_raw or p_parts[1].strip()[:10]
    if s_raw and e_raw:
        try:
            s_dt = datetime.fromisoformat(s_raw).date()
            e_dt = datetime.fromisoformat(e_raw).date()
            return max(0, (e_dt - s_dt).days)
        except ValueError:
            pass
    return 0


def parse_form4_xml_open_market_buys(raw_xml, *, filing_date=''):
    """Parses SEC Form 4 XML and extracts open-market cash purchases (transactionCode == 'P')."""
    if not raw_xml:
        return None
    try:
        xml_bytes = raw_xml.encode('utf-8') if isinstance(raw_xml, str) else raw_xml
        root = ET.fromstring(xml_bytes)
    except Exception:
        return None

    def _txt(node, path):
        el = node.find(path)
        return (el.text or '').strip() if el is not None else ''

    owner_el = root.find('.//reportingOwner')
    owner_name = _txt(owner_el, './reportingOwnerId/rptOwnerName') if owner_el is not None else ''
    owner_cik = _txt(owner_el, './reportingOwnerId/rptOwnerCik') if owner_el is not None else ''
    rel_el = owner_el.find('./reportingOwnerRelationship') if owner_el is not None else None
    is_officer = (_txt(rel_el, './isOfficer').lower() in ('1', 'true')) if rel_el is not None else False
    is_director = (_txt(rel_el, './isDirector').lower() in ('1', 'true')) if rel_el is not None else False
    officer_title = _txt(rel_el, './officerTitle') if rel_el is not None else ''
    is_csuite = bool(is_officer and _CSUITE_TITLE_RE.search(officer_title))
    is_10b5_1 = (_txt(root, './aff10b5One').lower() in ('1', 'true'))

    total_buy_usd = 0.0
    total_shares = 0.0
    latest_tx_date = ''
    tx_count = 0
    for tx in root.findall('.//nonDerivativeTable/nonDerivativeTransaction'):
        code = _txt(tx, './transactionCoding/transactionCode').upper()
        if code != 'P':
            continue
        ad_code = (_txt(tx, './transactionAmounts/transactionAcquiredDisposedCode/value') or 'A').upper()
        if ad_code == 'D':
            continue
        shares = finite(_txt(tx, './transactionAmounts/transactionShares/value'), 0.0) or 0.0
        price = finite(_txt(tx, './transactionAmounts/transactionPricePerShare/value'), 0.0) or 0.0
        if shares <= 0.0 or price <= 0.0:
            continue
        tx_date = _txt(tx, './transactionDate/value')[:10]
        total_buy_usd += shares * price
        total_shares += shares
        tx_count += 1
        if tx_date and tx_date > latest_tx_date:
            latest_tx_date = tx_date

    if tx_count <= 0 or total_buy_usd <= 0.0:
        return None
    return {
        'owner_name': owner_name or 'Unknown Insider',
        'owner_cik': owner_cik,
        'is_officer': is_officer,
        'is_director': is_director,
        'is_csuite': is_csuite,
        'officer_title': officer_title,
        'is_10b5_1': is_10b5_1,
        'tx_date': latest_tx_date or str(filing_date or '')[:10],
        'filing_date': str(filing_date or latest_tx_date)[:10],
        'buy_usd': round(total_buy_usd, 2),
        'shares': round(total_shares, 4),
        'tx_count': tx_count,
    }


def evaluate_form4_cluster(parsed_filings, *, today=None, window_days=14):
    """Aggregates open-market Form 4 purchases within 14d into a decayed positive cluster catalyst
    when a single exec/insider buys >= $100k OR >= 2 distinct insiders buy on the open market."""
    today_d = today or datetime.now(ZoneInfo('America/New_York')).date()
    by_insider = {}
    latest_ev_date = ''
    for item in (parsed_filings or []):
        if not isinstance(item, dict):
            continue
        buy_usd = float(item.get('buy_usd') or 0.0)
        if buy_usd <= 0.0:
            continue
        ev_d_str = str(item.get('filing_date') or item.get('tx_date') or '')[:10]
        if not ev_d_str:
            continue
        try:
            ev_d = datetime.fromisoformat(ev_d_str).date()
        except ValueError:
            continue
        age_d = (today_d - ev_d).days
        if age_d < -1 or age_d > int(window_days):
            continue
        ins_key = str(item.get('owner_cik') or '').strip() or re.sub(r'\s+', ' ', str(item.get('owner_name') or '')).strip().upper()
        if not ins_key:
            continue
        cur = by_insider.get(ins_key)
        if cur is None:
            by_insider[ins_key] = {
                'name': str(item.get('owner_name') or ins_key),
                'title': str(item.get('officer_title') or ('Director' if item.get('is_director') else 'Insider')),
                'is_officer': bool(item.get('is_officer')),
                'is_director': bool(item.get('is_director')),
                'is_csuite': bool(item.get('is_csuite')),
                'buy_usd': buy_usd,
                'shares': float(item.get('shares') or 0.0),
                'tx_date': str(item.get('tx_date') or ev_d_str)[:10],
                'filing_date': ev_d_str,
            }
        else:
            cur['buy_usd'] = round(cur['buy_usd'] + buy_usd, 2)
            cur['shares'] = round(cur['shares'] + float(item.get('shares') or 0.0), 4)
            cur['is_officer'] = cur['is_officer'] or bool(item.get('is_officer'))
            cur['is_director'] = cur['is_director'] or bool(item.get('is_director'))
            cur['is_csuite'] = cur['is_csuite'] or bool(item.get('is_csuite'))
            if ev_d_str > cur['filing_date']:
                cur['filing_date'] = ev_d_str
            if str(item.get('tx_date') or '')[:10] > cur['tx_date']:
                cur['tx_date'] = str(item.get('tx_date') or '')[:10]
        if ev_d_str > latest_ev_date:
            latest_ev_date = ev_d_str

    if not by_insider or not latest_ev_date:
        return None
    insiders = sorted(by_insider.values(), key=lambda x: x['buy_usd'], reverse=True)
    distinct_insiders = len(insiders)
    total_buy_usd = round(sum(x['buy_usd'] for x in insiders), 2)
    exec_buys = [x['buy_usd'] for x in insiders if x['is_csuite'] or x['is_officer'] or x['is_director']]
    max_single_exec_usd = max(exec_buys) if exec_buys else max(x['buy_usd'] for x in insiders)
    csuite_count = sum(1 for x in insiders if x['is_csuite'])

    if not (max_single_exec_usd >= 100_000.0 or (distinct_insiders >= 2 and total_buy_usd >= 10_000.0)):
        return None

    age_days = max(0.0, float((today_d - datetime.fromisoformat(latest_ev_date).date()).days))
    decay_14d = math.exp(-age_days / 7.0)
    if (distinct_insiders >= 2 and total_buy_usd >= 250_000.0) or max_single_exec_usd >= 1_000_000.0:
        base_dir, base_score = 0.60, 0.92
    elif distinct_insiders >= 2 or (csuite_count >= 1 and total_buy_usd >= 250_000.0):
        base_dir, base_score = 0.50, 0.88
    else:
        base_dir, base_score = 0.42, 0.84

    direction = round(base_dir * decay_14d, 4)
    score = round(max(0.35, base_score * (0.50 + 0.50 * decay_14d)), 4)
    return {
        'direction': direction,
        'score': score,
        'filing_date': latest_ev_date,
        'distinct_insiders': distinct_insiders,
        'csuite_count': csuite_count,
        'total_buy_usd': total_buy_usd,
        'max_single_buy_usd': round(max_single_exec_usd, 2),
        'decay_factor': round(decay_14d, 4),
        'window_days': int(window_days),
        'insiders': insiders[:6],
    }


def _is_liquid_osint_catalyst(symbol, universe_map, ranked_map):
    """Checks breaking catalyst liquidity gate (mcap >= $300M, spot >= $5) when metadata exists."""
    r_row = ranked_map.get(symbol) or {}
    u_row = universe_map.get(symbol) or {}
    u_pay = u_row.get('payload') if isinstance(u_row.get('payload'), dict) else {}
    r_scan = r_row.get('scanner') if isinstance(r_row.get('scanner'), dict) else {}
    u_scan = u_pay.get('scanner') if isinstance(u_pay.get('scanner'), dict) else {}
    r_fund = r_row.get('fundamentals') if isinstance(r_row.get('fundamentals'), dict) else {}
    u_fund = u_pay.get('fundamentals') if isinstance(u_pay.get('fundamentals'), dict) else {}

    if r_row.get('liquidity_qualified') is False:
        return False

    mcap = None
    for cand in (
        r_scan.get('Market cap'), r_scan.get('market_cap'), r_fund.get('market_cap'),
        u_scan.get('Market cap'), u_scan.get('market_cap'), u_fund.get('market_cap'),
    ):
        v = finite(cand)
        if v is not None and v > 0.0:
            mcap = v
            break

    spot = None
    for cand in (
        r_row.get('spot'), r_row.get('last_price'),
        r_scan.get('Last'), r_scan.get('Ask Price'), r_scan.get('Close'),
        u_scan.get('Last'), u_scan.get('Ask Price'), u_scan.get('Close'),
    ):
        v = finite(cand)
        if v is not None and v > 0.0:
            spot = v
            break

    if mcap is not None and mcap < 300_000_000.0:
        return False
    if spot is not None and spot < 5.0:
        return False
    if len(universe_map) > 50 and (spot is None or mcap is None):
        return False
    return True


class OSINTWorker(Worker):
    role='osint'
    def _should_allow_external_network(self, allow_external_network=None):
        """Explicit environment-independent switch for external broker network initialization
        (zero hidden test-environment branches)."""
        if allow_external_network is not None:
            return bool(allow_external_network)
        attr_val = getattr(self, 'allow_external_network', None)
        if attr_val is not None:
            return bool(attr_val)
        cfg_d = getattr(self, 'cfg', None)
        if isinstance(cfg_d, dict) and 'allow_external_network' in cfg_d:
            return bool(cfg_d['allow_external_network'])
        ctrl_d = getattr(self, 'control', None)
        if isinstance(ctrl_d, dict) and 'allow_external_network' in ctrl_d:
            return bool(ctrl_d['allow_external_network'])
        return True

    def cycle(self, *, allow_external_network=None, broker=None, broker_factory=None):
        errors={};counts={'sec_filings':0,'sec_xbrl_facts':0,'sec_prose_excerpts':0,'sec_form4_clusters':0,'federal_awards':0,'cyber_events':0,'politician_trades':0}
        headers={'User-Agent':self.cfg['sec_user_agent']}
        from .news_worker import CORE_OPTION_LIQUID_ETFS, KNOWN_TICKER_NAME_MAP, POLLUTED_ETF_OR_DERIVATIVE_TICKERS
        try:
            from .omni_all_weather_engine import OMNI_APEX_SIGNAL_SYMBOLS, OMNI_APEX_TRADABLE_ETFS
            _omni_etfs = set(OMNI_APEX_SIGNAL_SYMBOLS) | set(OMNI_APEX_TRADABLE_ETFS)
        except Exception:
            _omni_etfs = {'SPY', 'QQQ', 'EFA', 'EEM', 'LQD', 'IEF', 'TLT', 'SHY', 'VIXY', 'SMH', 'GLD', 'XLE', 'UUP', 'XLP', 'XLU', 'TQQQ', 'UPRO', 'QLD', 'SSO', 'SOXL', 'TMF'}
        non_corporate_etfs = (
            set(POLLUTED_ETF_OR_DERIVATIVE_TICKERS)
            | set(CORE_OPTION_LIQUID_ETFS)
            | _omni_etfs
            | {'XLI', 'XLV', 'XLY', 'XOP', 'USO', 'HYG', 'KWEB', 'URA', 'JETS', 'TAN'}
        )
        directory=self.store.get('sec_directory',{})
        if not directory or self.store.get('sec_directory_date')!=datetime.now(timezone.utc).date().isoformat():
            try:
                raw=json.loads(fetch('https://www.sec.gov/files/company_tickers.json',headers=headers))
                directory={r['ticker']:r for r in raw.values() if r.get('ticker') not in POLLUTED_ETF_OR_DERIVATIVE_TICKERS}
                for k_sym, k_title in KNOWN_TICKER_NAME_MAP.items():
                    if k_sym not in directory and k_sym not in POLLUTED_ETF_OR_DERIVATIVE_TICKERS:
                        directory[k_sym]={'cik_str':0,'ticker':k_sym,'title':k_title}
                self.store.set('sec_directory',directory)
                self.store.set('sec_directory_date',datetime.now(timezone.utc).date().isoformat())
            except Exception as exc:errors['sec_directory']=type(exc).__name__+': '+str(exc)[:120]
        try:
            catalog=self.store.get('cisa_catalog')
            if not catalog or self.store.get('cisa_date')!=datetime.now(timezone.utc).date().isoformat():
                catalog=json.loads(fetch('https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json'))
                self.store.set('cisa_catalog',catalog);self.store.set('cisa_date',datetime.now(timezone.utc).date().isoformat())
        except Exception as exc:catalog={};errors['cisa']=type(exc).__name__+': '+str(exc)[:120]
        ranked=self.store.ranked(150)
        ranked_map={r['symbol']:r for r in ranked if isinstance(r,dict) and r.get('symbol')}
        universe={r['symbol']:r for r in self.store.universe()}
        acct_state=self.ledger.get('account',{}) or {}
        held_syms=[
            str(s).upper().strip()
            for s in (
                list((acct_state.get('positions') or {}).keys())
                + [p.get('symbol') for p in (acct_state.get('option_positions') or {}).values() if isinstance(p, dict) and p.get('symbol')]
            )
            if s
        ]
        opt_core_syms=[str(s).upper().strip() for s in (self.control.get('options_core_universe') or []) if s]
        opt_health = self.ledger.get('options_health', {}) or self.store.get('options_health', {}) or {}
        dyn_syms=[str(s).upper().strip() for s in (opt_health.get('dynamic_discovery_symbols') or []) if s]
        recently_scanned_osint=set()
        try:
            import sqlite3
            from contextlib import closing
            mem_db_check=self.root/'database/trading_memory.db'
            if mem_db_check.exists():
                recent_osint_cutoff=(datetime.now(timezone.utc)-timedelta(hours=2)).isoformat()
                with closing(sqlite3.connect(mem_db_check,timeout=5)) as c_ro:
                    recently_scanned_osint={
                        str(r[0]) for r in c_ro.execute(
                            "SELECT DISTINCT symbol FROM osint_radar_signals WHERE COALESCE(timestamp, updated_at, '') >= ?",
                            (recent_osint_cutoff,)
                        ).fetchall() if r[0]
                    }
        except Exception:
            recently_scanned_osint=set()
        fast_track_syms=[]
        try:
            cutoff_ft=(datetime.now(timezone.utc)-timedelta(hours=12)).isoformat()
            with self.store.connect() as c_ft:
                ft_rows=c_ft.execute(
                    "SELECT symbol, MAX(ABS(direction * score)) AS ms FROM catalysts "
                    "WHERE observed_at >= ? AND kind NOT LIKE 'sec_%' GROUP BY symbol ORDER BY ms DESC LIMIT 32",
                    (cutoff_ft,)
                ).fetchall()
                fast_track_syms=[
                    str(r[0]).upper().strip() for r in ft_rows
                    if r[0] and str(r[0]).upper().strip() not in recently_scanned_osint
                    and (not directory or str(r[0]).upper().strip() in directory)
                ]
        except Exception:
            pass
        held_set = set(held_syms)
        stale_held_syms = [s for s in dict.fromkeys(held_syms) if s and s not in recently_scanned_osint]
        # 75% Core+Dynamic-First budget (~45m full 39-symbol refresh) + 1-2/6 liquid breaking catalyst slots
        core_dyn_all = [
            s for s in dict.fromkeys(held_syms + opt_core_syms + dyn_syms)
            if s and (s in held_set or not directory or s in directory)
        ]
        core_dyn_set = set(core_dyn_all)
        liquid_breaking_pool = [
            s for s in dict.fromkeys(fast_track_syms + [r['symbol'] for r in ranked if r.get('symbol')])
            if s and s not in core_dyn_set
            and s not in recently_scanned_osint
            and (not directory or s in directory)
            and _is_liquid_osint_catalyst(s, universe, ranked_map)
        ]
        batch_sz=max(1,int(self.cfg['osint_batch_symbols']))
        # Reserve 1-2/6 slots (~25%) for liquid breaking catalysts when available; 4-5/6 (~75%) pinned to Core+Dynamic
        cat_target = min(len(liquid_breaking_pool), max(1, batch_sz - int((batch_sz * 3 + 2) // 4))) if batch_sz >= 3 else 0
        core_target = max(1, batch_sz - cat_target)
        held_prio_n = min(len(stale_held_syms), max(2, core_target // 2))
        chosen_core = list(stale_held_syms[:held_prio_n])
        rem_core_slots = max(0, core_target - len(chosen_core))
        if rem_core_slots > 0 and core_dyn_all:
            stale_core_dyn = [s for s in core_dyn_all if s not in chosen_core and s not in recently_scanned_osint]
            fresh_core_dyn = [s for s in core_dyn_all if s not in chosen_core and s in recently_scanned_osint]
            rot_core = self.rotation(stale_core_dyn or fresh_core_dyn, rem_core_slots, key='osint_core_cursor')
            chosen_core.extend(s for s in rot_core if s not in chosen_core)
            if len(chosen_core) < core_target and fresh_core_dyn and stale_core_dyn:
                extra_core = self.rotation(fresh_core_dyn, core_target - len(chosen_core), key='osint_core_fresh_cursor')
                chosen_core.extend(s for s in extra_core if s not in chosen_core)
        chosen_cat = self.rotation(liquid_breaking_pool, cat_target, key='osint_catalyst_cursor') if (cat_target > 0 and liquid_breaking_pool) else []
        selected = list(dict.fromkeys(chosen_core + chosen_cat))[:batch_sz]
        if len(selected) < batch_sz:
            fallback_pool = [
                s for s in dict.fromkeys(
                    core_dyn_all + liquid_breaking_pool + [r['symbol'] for r in ranked] + list(universe)
                )
                if s and s not in selected and (s in held_set or not directory or s in directory)
            ]
            if fallback_pool:
                selected.extend(self.rotation(fallback_pool, batch_sz - len(selected)))
                selected = list(dict.fromkeys(selected))[:batch_sz]
        today=datetime.now(ZoneInfo('America/New_York')).date()
        max_date_iso=max(today, datetime.now(timezone.utc).date()).isoformat()
        start=(today-timedelta(days=30)).isoformat()
        form4_start=(today-timedelta(days=14)).isoformat()
        pol_start=(today-timedelta(days=45)).isoformat()
        fresh_cutoff=(today-timedelta(days=3)).isoformat()
        expiry=(datetime.now(timezone.utc)+timedelta(days=2)).isoformat()
        cisa_ok = bool('cisa' not in errors and isinstance(catalog, dict) and 'vulnerabilities' in catalog)
        sym_stats={
            s:{
                'sec':0,'form4_clusters':0,'awards':0,'cyber':0,'politician':0,
                'bias':0.0,'sec_bias':0.0,'pol_bias':0.0,'veto':False,'veto_reason':'','notes':[],
                'sec_ok':False,'sanctions_ok':False,'politician_ok':None,'award_ok':None,'cisa_ok':cisa_ok,
            }
            for s in selected
        }
        if broker is not None:
            self._broker = broker
        if getattr(self, '_broker', None) is None and self._should_allow_external_network(allow_external_network) and (self.root/'rh_credentials.json').exists():
            try:
                shared_rps = float((self.control.get('broker') or {}).get('requests_per_second') or self.control.get('requests_per_second') or 3.0)
                if callable(broker_factory):
                    b = broker_factory(self.root/'rh_credentials.json', allow_writes=False, requests_per_second=1, shared_requests_per_second=shared_rps)
                else:
                    from .broker import Broker
                    b = Broker(self.root/'rh_credentials.json', allow_writes=False, requests_per_second=1, shared_requests_per_second=shared_rps)
                if hasattr(b, 'initialize'):
                    b.initialize()
                self._broker = b
            except Exception:
                pass
        processed_mcp_filings = dict(self.store.get('processed_mcp_filings', {}) or {})
        cutoff_mcp_fil = (today - timedelta(days=35)).isoformat()
        processed_mcp_filings = {k: v for k, v in processed_mcp_filings.items() if str(v or '') >= cutoff_mcp_fil}
        processed_form4_xml = dict(self.store.get('processed_form4_xml', {}) or {})
        cutoff_f4_cache = (today - timedelta(days=20)).isoformat()
        processed_form4_xml = {
            k: v for k, v in processed_form4_xml.items()
            if isinstance(v, dict) and str(v.get('filing_date') or '') >= cutoff_f4_cache
        }
        mcp_sec_budget = 0
        mcp_sec_budget_cap = max(4, batch_sz)
        awards_retry_backoff = max(0.0, float(self.cfg.get('osint_awards_retry_backoff_seconds', 0.75)))
        for symbol in selected:
            st=sym_stats[symbol]
            is_non_corp_etf = symbol in non_corporate_etfs
            issuer=directory.get(symbol);name=(issuer or {}).get('title') or universe.get(symbol,{}).get('name','')
            if issuer and issuer.get('cik_str'):
                try:
                    time.sleep(.25)
                    cik=str(issuer['cik_str']).zfill(10)
                    data=json.loads(fetch('https://data.sec.gov/submissions/CIK'+cik+'.json',headers=headers))
                    recent=data.get('filings',{}).get('recent',{})
                    has_fresh_positive_earnings=False
                    form4_candidates=[]
                    forms_list = recent.get('form',[])
                    dates_list = recent.get('filingDate',[])
                    accept_list = recent.get('acceptanceDateTime',[])
                    accs_list = recent.get('accessionNumber',[])
                    pdocs_list = recent.get('primaryDocument',[])
                    items_list = recent.get('items',[])
                    sec_first_rec = utcnow()
                    for i,form in enumerate(forms_list):
                        date=dates_list[i] if i<len(dates_list) else ''
                        accept_raw=accept_list[i] if i<len(accept_list) else ''
                        filing_accepted_at=_normalize_utc_optional(accept_raw)
                        accession=accs_list[i] if i<len(accs_list) else ''
                        pdoc=pdocs_list[i] if i<len(pdocs_list) else ''
                        if form in ('4','4/A') and form4_start<=date<=max_date_iso and accession and pdoc:
                            form4_candidates.append((date, accession, pdoc))
                            continue
                        if not start<=date<=max_date_iso or form not in ('8-K','8-K/A','10-Q','10-K','6-K','S-3','S-1','424B5'):continue
                        url='https://www.sec.gov/Archives/edgar/data/'+str(int(cik))+'/'+accession.replace('-','')+'/'+pdoc
                        raw_items=items_list[i] if i<len(items_list) else ''
                        items=','.join(str(x) for x in raw_items) if isinstance(raw_items,list) else str(raw_items or '')
                        has_severe_adverse=any(k in items for k in ['1.03','3.01','4.02'])
                        has_adverse_item=has_severe_adverse or any(k in items for k in ['1.05','2.04','2.05','2.06'])
                        has_dilutive_item=('3.02' in items) or ('1.02' in items and '1.01' not in items)
                        is_dilution=form in ('S-3','S-1','424B5') or has_dilutive_item
                        is_routine_officer_502=('5.02' in items) and not any(k in items for k in ('2.02','1.01'))
                        # No blind positive credit for blank 6-K/8-K without substantive item/prose
                        pos_item_hits=0 if is_routine_officer_502 else sum(1 for k in ['2.02','7.01','8.01','1.01'] if k in items)
                        has_pos_item=(pos_item_hits>0)
                        if '2.02' in items and not has_severe_adverse and date>=fresh_cutoff:
                            has_fresh_positive_earnings=True
                        # Compound 8-K synergy (e.g. 2.02+7.01 Earnings+RegFD Guidance or 7.01+8.01 Clinical+Material Event)
                        is_compound_8k=(pos_item_hits>=2)
                        try:
                            age_days=max(0.0, float((today - datetime.fromisoformat(date).date()).days))
                        except ValueError:
                            age_days=0.0
                        sec_decay=math.exp(-age_days/10.0)
                        if has_severe_adverse or is_dilution or (has_adverse_item and '2.02' not in items):
                            direction=round(-0.50 * sec_decay, 4)
                        elif has_pos_item and date>=fresh_cutoff:
                            base_pos=0.42 if is_compound_8k else 0.30
                            direction=round(base_pos * sec_decay, 4)
                        elif has_pos_item:
                            base_pos=0.22 if is_compound_8k else 0.15
                            direction=round(base_pos * sec_decay, 4)
                        else:
                            direction=0.0
                        usable_at_sec = (
                            max(parse_timestamp(sec_first_rec), parse_timestamp(filing_accepted_at)).astimezone(timezone.utc).isoformat()
                            if filing_accepted_at
                            else sec_first_rec
                        )
                        sec_obs_at = filing_accepted_at or (None if date==today.isoformat() else evidence_observed_at(date))
                        self.store.catalyst(symbol,'sec_'+form,direction,.9,{'source':'sec.gov','cik':cik,'filing_date':date,
                            'form':form,'items':items,'url':url,'accession':accession,'source_domain':'sec.gov',
                            'producer_kind':'osint_sec','first_received_at':sec_first_rec,
                            'filing_accepted_at':filing_accepted_at,'usable_at':usable_at_sec,
                            'recency_decay':round(sec_decay,4),'interpretation':'Document metadata; read filing before judging economic impact'},
                            evidence_expiry(date),key='sec:'+accession+':'+symbol,observed_at=sec_obs_at)
                        counts['sec_filings']+=1
                        st['sec']+=1
                        st['sec_bias']=max(-0.85,min(0.65,st['sec_bias']+direction))
                        if date>=fresh_cutoff and (has_severe_adverse or (has_adverse_item and '2.02' not in items and not has_fresh_positive_earnings)):
                            st['veto']=True
                            st['veto_reason']=f"SEC {form} adverse item ({items}) on {date}"
                        if len(st['notes'])<3:
                            st['notes'].append(f"SEC {form} ({date})")
                    st['bias']+=st['sec_bias']
                    if has_fresh_positive_earnings and st['veto'] and not any(k in st['veto_reason'] for k in ('1.03','3.01','4.02')):
                        st['veto']=False
                        st['veto_reason']=''
                    # SEC Form 4 C-Suite Open-Market Purchase (transactionCode == 'P') Cluster Parser
                    if form4_candidates:
                        parsed_f4=[]
                        fetched_f4=0
                        for f4_date, f4_acc, f4_pdoc in form4_candidates[:10]:
                            cache_key=f"{symbol}:{f4_acc}"
                            cached_f4=processed_form4_xml.get(cache_key)
                            if cached_f4 is not None:
                                if cached_f4.get('buy_usd', 0.0) > 0.0:
                                    parsed_f4.append(cached_f4)
                                continue
                            raw_doc=str(f4_pdoc or '').split('/')[-1].strip()
                            if not raw_doc.lower().endswith('.xml') or fetched_f4 >= 6:
                                continue
                            try:
                                time.sleep(0.15)
                                f4_url='https://www.sec.gov/Archives/edgar/data/'+str(int(cik))+'/'+f4_acc.replace('-','')+'/'+raw_doc
                                f4_raw=fetch(f4_url, headers=headers, timeout=10)
                                fetched_f4 += 1
                                f4_info=parse_form4_xml_open_market_buys(f4_raw, filing_date=f4_date)
                                if f4_info:
                                    f4_info['accession']=f4_acc
                                    f4_info['url']=f4_url
                                    processed_form4_xml[cache_key]=f4_info
                                    parsed_f4.append(f4_info)
                                else:
                                    processed_form4_xml[cache_key]={'filing_date':f4_date,'buy_usd':0.0}
                            except Exception:
                                continue
                        f4_cluster=evaluate_form4_cluster(parsed_f4, today=today, window_days=14)
                        if f4_cluster:
                            f4_dt=f4_cluster['filing_date']
                            f4_rec=utcnow()
                            self.store.catalyst(
                                symbol,
                                'sec_form4_cluster',
                                f4_cluster['direction'],
                                f4_cluster['score'],
                                {
                                    'source':'sec.gov',
                                    'source_domain':'sec.gov',
                                    'producer_kind':'osint_sec_form4',
                                    'cik':cik,
                                    'filing_date':f4_dt,
                                    'filing_accepted_at':None,
                                    'first_received_at':f4_rec,
                                    'usable_at':f4_rec,
                                    'distinct_insiders':f4_cluster['distinct_insiders'],
                                    'csuite_count':f4_cluster['csuite_count'],
                                    'total_buy_usd':f4_cluster['total_buy_usd'],
                                    'max_single_buy_usd':f4_cluster['max_single_buy_usd'],
                                    'decay_factor':f4_cluster['decay_factor'],
                                    'window_days':f4_cluster['window_days'],
                                    'insiders':f4_cluster['insiders'],
                                },
                                evidence_expiry(f4_dt, window_days=14),
                                key=f"sec_form4_cluster:{symbol}:{f4_dt}",
                                observed_at=None if f4_dt==today.isoformat() else evidence_observed_at(f4_dt),
                            )
                            counts['sec_form4_clusters']+=1
                            st['sec']+=1
                            st['form4_clusters']+=1
                            st['bias']+=f4_cluster['direction']
                            if len(st['notes'])<3:
                                st['notes'].append(f"Form 4 cluster: {f4_cluster['distinct_insiders']} insider(s) ${f4_cluster['total_buy_usd']/1000.0:.0f}k ({f4_dt})")
                    st['sec_ok']=True
                    if symbol in universe:self.store.add_symbol(symbol,'sec_identity',name,payload={'cik':cik})
                except Exception as exc:
                    st['sec_ok']=False
                    errors['sec_'+symbol]=type(exc).__name__+': '+str(exc)[:120]
            elif is_non_corp_etf:
                # Registered ETFs/trusts without a 1934-Act operating-company CIK in company_tickers.json
                # are not corporate SEC filing errors (prevents false PARTIAL / EntryReadiness blocks on held OMNI ETFs).
                st['sec_ok']=None
            elif not issuer:
                st['sec_ok']=False
                errors['sec_'+symbol]='Issuer CIK not yet resolved'
            b_osint = getattr(self, '_broker', None)
            b_osint_schemas = getattr(b_osint, 'schemas', {}) or {}
            if b_osint is not None and 'get_sec_filing_index' in b_osint_schemas and mcp_sec_budget < mcp_sec_budget_cap:
                try:
                    mcp_sec_budget += 1
                    idx_res = b_osint.call('get_sec_filing_index', {
                        'symbol': symbol,
                        'form_type': ['8-K', '10-Q', '10-K'],
                        'since': start,
                    }) or {}
                    idx_body = idx_res.get('data') if isinstance(idx_res.get('data'), dict) else idx_res
                    filings_list = idx_body.get('filings') or idx_body.get('results') or []
                    for f_row in (filings_list if isinstance(filings_list, list) else [])[:4]:
                        if not isinstance(f_row, dict):
                            continue
                        fid = str(f_row.get('filing_id') or f_row.get('id') or '').strip()
                        f_form = str(f_row.get('form_type') or f_row.get('form') or '').upper().strip()
                        f_date = str(f_row.get('date_filed') or f_row.get('filing_date') or f_row.get('filed_at') or f_row.get('date') or '')[:10]
                        f_url = str(f_row.get('url') or f_row.get('filing_url') or '')
                        if not f_url and f_row.get('cik') and f_row.get('accession_number'):
                            try:
                                f_url = f"https://www.sec.gov/Archives/edgar/data/{int(str(f_row['cik']).strip())}/{str(f_row['accession_number']).replace('-', '')}/"
                            except Exception:
                                f_url = ''
                        if not fid or not f_date or fid in processed_mcp_filings:
                            continue
                        if f_form in ('10-Q', '10-K') and 'get_sec_filing_facts' in b_osint_schemas:
                            processed_mcp_filings[fid] = f_date
                            facts_res = b_osint.call('get_sec_filing_facts', {
                                'filing_ids': [fid],
                                'concepts': [
                                    'Revenues',
                                    'RevenueFromContractWithCustomerExcludingAssessedTax',
                                    'NetIncomeLoss',
                                    'OperatingIncomeLoss',
                                ],
                            }) or {}
                            facts_body = facts_res.get('data') if isinstance(facts_res.get('data'), dict) else facts_res
                            raw_facts = facts_body.get('facts') or facts_body.get('results') or []
                            rev_by_concept = {}
                            ni_pts = {}
                            for fct in (raw_facts if isinstance(raw_facts, list) else []):
                                if not isinstance(fct, dict) or fct.get('axises') or fct.get('axes'):
                                    continue
                                cname = str(fct.get('concept') or fct.get('name') or '')
                                val_raw = fct.get('value') if 'value' in fct else fct.get('amount')
                                try:
                                    f_val = float(str(val_raw).replace(',', '').strip())
                                except Exception:
                                    continue
                                p_end = str(fct.get('end_date') or fct.get('period_end') or fct.get('period') or f_date)[:10]
                                dur_d = _parse_sec_fact_duration_days(fct)
                                if cname in ('Revenues', 'RevenueFromContractWithCustomerExcludingAssessedTax'):
                                    rev_by_concept.setdefault(cname, {})[(dur_d, p_end)] = (dur_d, p_end, f_val)
                                elif cname in ('NetIncomeLoss', 'OperatingIncomeLoss'):
                                    ni_pts[(cname, dur_d, p_end)] = (cname, dur_d, p_end, f_val)
                            rev_pts = []
                            for cname in ('Revenues', 'RevenueFromContractWithCustomerExcludingAssessedTax'):
                                pts_c = list((rev_by_concept.get(cname) or {}).values())
                                if len(pts_c) >= 2:
                                    rev_pts = pts_c
                                    break
                            if not rev_pts:
                                merged_rev = {}
                                for d_map in rev_by_concept.values():
                                    merged_rev.update(d_map)
                                rev_pts = list(merged_rev.values())
                            ni_list = list(ni_pts.values())
                            if rev_pts or ni_list:
                                rev_growth = None
                                if len(rev_pts) >= 2:
                                    # Match comparable period durations (e.g. ~90d quarterly vs prior-year ~90d quarter)
                                    q_pts = [r for r in rev_pts if 60 <= r[0] <= 125]
                                    a_pts = [r for r in rev_pts if 330 <= r[0] <= 395]
                                    if f_form.startswith('10-Q') and len(q_pts) >= 2:
                                        cmp_pool = q_pts
                                    elif f_form.startswith('10-K') and len(a_pts) >= 2:
                                        cmp_pool = a_pts
                                    else:
                                        cmp_pool = rev_pts
                                    cmp_pool.sort(key=lambda t: (t[1], t[0]))
                                    latest_dur, latest_end, latest_rev = cmp_pool[-1]
                                    prior_cands = [
                                        r for r in cmp_pool[:-1]
                                        if r[1] < latest_end and (latest_dur == 0 or abs(r[0] - latest_dur) <= 20)
                                    ]
                                    if prior_cands:
                                        yoy_cands = []
                                        try:
                                            lat_d = datetime.fromisoformat(latest_end).date()
                                            for r in prior_cands:
                                                gap_d = (lat_d - datetime.fromisoformat(r[1]).date()).days
                                                if 300 <= gap_d <= 430:
                                                    yoy_cands.append(r)
                                        except ValueError:
                                            yoy_cands = []
                                        prior_rev = (yoy_cands[-1] if yoy_cands else prior_cands[-1])[2]
                                        if abs(prior_rev) > 1e5:
                                            rev_growth = (latest_rev - prior_rev) / abs(prior_rev)
                                latest_ni = None
                                if ni_list:
                                    ni_q = [r for r in ni_list if 60 <= r[1] <= 125]
                                    ni_a = [r for r in ni_list if 330 <= r[1] <= 395]
                                    ni_pool = ni_q if (f_form.startswith('10-Q') and ni_q) else (ni_a if (f_form.startswith('10-K') and ni_a) else ni_list)
                                    ni_net = [r for r in ni_pool if r[0] == 'NetIncomeLoss'] or ni_pool
                                    latest_ni = sorted(ni_net, key=lambda t: (t[2], t[1]))[-1][3]
                                x_dir = 0.0
                                if rev_growth is not None:
                                    if rev_growth >= 0.12 and (latest_ni is None or latest_ni > 0):
                                        x_dir = 0.36
                                    elif rev_growth >= 0.04:
                                        x_dir = 0.20
                                    elif rev_growth <= -0.08:
                                        x_dir = -0.32
                                elif latest_ni is not None:
                                    x_dir = 0.15 if latest_ni > 0 else -0.18
                                if abs(x_dir) > 0.01:
                                    xbrl_rec = utcnow()
                                    f_accepted_at = _normalize_utc_optional(
                                        f_row.get('accepted_at') or f_row.get('acceptance_datetime') or f_row.get('filed_at')
                                    )
                                    xbrl_usable = (
                                        max(parse_timestamp(xbrl_rec), parse_timestamp(f_accepted_at)).astimezone(timezone.utc).isoformat()
                                        if f_accepted_at
                                        else xbrl_rec
                                    )
                                    self.store.catalyst(
                                        symbol,
                                        'sec_xbrl_facts',
                                        round(x_dir, 4),
                                        0.88,
                                        {
                                            'source': 'robinhood_sec_xbrl',
                                            'source_domain': 'sec.gov',
                                            'producer_kind': 'osint_sec_xbrl',
                                            'filing_id': fid,
                                            'form': f_form,
                                            'filing_date': f_date,
                                            'filing_accepted_at': f_accepted_at,
                                            'first_received_at': xbrl_rec,
                                            'usable_at': xbrl_usable,
                                            'revenue_growth': round(rev_growth, 4) if rev_growth is not None else None,
                                            'latest_income': latest_ni,
                                        },
                                        evidence_expiry(f_date, window_days=30),
                                        key=f"sec_xbrl:{fid}:{symbol}",
                                        observed_at=f_accepted_at or (None if f_date == today.isoformat() else evidence_observed_at(f_date)),
                                    )
                                    counts['sec_xbrl_facts'] += 1
                                    st['sec'] += 1
                                    st['bias'] += x_dir * 0.85
                                    if len(st['notes']) < 3:
                                        rg_s = f"{rev_growth * 100:+.1f}%" if rev_growth is not None else "XBRL"
                                        st['notes'].append(f"SEC {f_form} XBRL ({rg_s})")
                        elif f_form.startswith('8-K') and f_date >= fresh_cutoff and 'get_sec_filing' in b_osint_schemas:
                            if f_row.get('has_content') is False:
                                continue
                            processed_mcp_filings[fid] = f_date
                            toc_res = b_osint.call('get_sec_filing', {'filing_id': fid}) or {}
                            toc_body = toc_res.get('data') if isinstance(toc_res.get('data'), dict) else toc_res
                            toc_obj = toc_body.get('table_of_contents')
                            if isinstance(toc_obj, dict):
                                sections = toc_obj.get('sections') or []
                            elif isinstance(toc_obj, list):
                                sections = toc_obj
                            else:
                                sections = toc_body.get('sections') or toc_body.get('items') or []
                            chosen_sec_id = ''
                            chosen_sec_title = f_form
                            _material_8k_tokens = (
                                '2.02', '7.01', '8.01', '1.01', '4.02', '2.05', '3.01', '1.05', '2.06', '3.02',
                                'item-202', 'item-701', 'item-801', 'item-101', 'item-402', 'item-205', 'item-301', 'item-105', 'item-206', 'item-302',
                            )
                            _skip_boilerplate = ('registrant-information', 'filing-obligation', 'securities-registered', 'signatures', 'signature')
                            for sec in (sections if isinstance(sections, list) else []):
                                if not isinstance(sec, dict):
                                    continue
                                s_id = str(sec.get('id') or sec.get('section_id') or '').strip()
                                s_title = str(sec.get('title') or sec.get('name') or sec.get('label') or '')
                                probe_s = (s_title + ' ' + s_id).lower()
                                if s_id and any(it in probe_s for it in _material_8k_tokens):
                                    chosen_sec_id = s_id
                                    chosen_sec_title = s_title or s_id
                                    break
                            if not chosen_sec_id and isinstance(sections, list):
                                for sec in sections:
                                    if not isinstance(sec, dict):
                                        continue
                                    s_id = str(sec.get('id') or sec.get('section_id') or '').strip()
                                    s_title = str(sec.get('title') or sec.get('name') or f_form)
                                    if s_id and not any(bp in s_id.lower() for bp in _skip_boilerplate):
                                        chosen_sec_id = s_id
                                        chosen_sec_title = s_title
                                        break
                                if not chosen_sec_id and sections and isinstance(sections[0], dict):
                                    chosen_sec_id = str(sections[0].get('id') or sections[0].get('section_id') or '').strip()
                                    chosen_sec_title = str(sections[0].get('title') or f_form)
                            if chosen_sec_id:
                                body_res = b_osint.call('get_sec_filing', {'filing_id': fid, 'section': chosen_sec_id}) or {}
                                body_obj = body_res.get('data') if isinstance(body_res.get('data'), dict) else body_res
                                sec_obj = body_obj.get('section') if isinstance(body_obj.get('section'), dict) else {}
                                prose_txt = str(
                                    sec_obj.get('content')
                                    or sec_obj.get('text')
                                    or body_obj.get('text')
                                    or body_obj.get('content')
                                    or body_obj.get('body')
                                    or ''
                                ).strip()
                                chosen_sec_title = str(sec_obj.get('section_title') or chosen_sec_title or f_form)
                                if len(prose_txt) >= 80:
                                    co_label = name or symbol
                                    self.store.add_article({
                                        'source': 'sec_edgar_mcp',
                                        'title': f"{co_label} ({symbol}) SEC {f_form} {chosen_sec_title} ({f_date})",
                                        'body': prose_txt[:3800],
                                        'url': f_url,
                                        'published_at': evidence_observed_at(f_date),
                                        'received_at': utcnow(),
                                        'symbols': [symbol],
                                    })
                                    counts['sec_prose_excerpts'] += 1
                        else:
                            processed_mcp_filings[fid] = f_date
                except Exception as exc_mcp_sec:
                    if 'Broker rejected tool request' not in str(exc_mcp_sec):
                        errors['sec_mcp_' + symbol] = type(exc_mcp_sec).__name__ + ': ' + str(exc_mcp_sec)[:100]
            if getattr(self, '_broker', None) is not None and 'get_politician_trades' in getattr(self._broker, 'schemas', {}):
                try:
                    pol_res=self._broker.call('get_politician_trades',{'equity_symbol':symbol}) or {}
                    raw_trades=pol_res.get('trades') if isinstance(pol_res.get('trades'),list) else ((pol_res.get('data') or {}).get('trades') if isinstance(pol_res.get('data'),dict) else [])
                    st['politician_ok']=True
                    pol_first_rec=utcnow()
                    # Filter politician trades to amt_max >= $50,000 AND (today - transaction_date) <= 45d, deduplicated per politician
                    dedup_pol = {}
                    for trade in (raw_trades or [])[:25]:
                        if not isinstance(trade, dict):
                            continue
                        t_sym=str(trade.get('symbol') or symbol).strip().upper()
                        if t_sym!=symbol:continue
                        tx_date=str(trade.get('transaction_date') or '')[:10]
                        if not tx_date:continue
                        try:
                            tx_age_days=(today - datetime.fromisoformat(tx_date).date()).days
                        except ValueError:
                            continue
                        if tx_age_days < -1 or tx_age_days > 45:continue
                        # D5 / H4: NEVER fall back to transaction_date or midnight UTC when disclosed_at / disclosure_date is absent!
                        raw_disc=str(trade.get('disclosed_at') or trade.get('disclosure_date') or '').strip()
                        if raw_disc:
                            disclosed_at=_normalize_utc_optional(raw_disc) or evidence_observed_at(raw_disc)
                            disc_date=raw_disc[:10]
                            ev_date=disc_date
                        else:
                            disclosed_at=None
                            disc_date=''
                            ev_date=pol_first_rec[:10]
                        tx_type=str(trade.get('transaction_type') or '').strip().upper()
                        if 'BUY' in tx_type or 'PURCHASE' in tx_type:
                            p_dir=0.35
                        elif 'SELL' in tx_type or 'SALE' in tx_type:
                            p_dir=-0.25
                        else:
                            continue
                        amt_range=trade.get('amount_range') if isinstance(trade.get('amount_range'),dict) else {}
                        try:
                            amt_max=float(str(amt_range.get('max') or '0').replace('$','').replace(',','').strip() or 0.0)
                        except Exception:
                            amt_max=0.0
                        if amt_max < 50_000.0:continue
                        pol_name=str(trade.get('politician_name') or 'Unknown').strip()
                        pol_key=re.sub(r'\s+',' ',pol_name).lower()
                        prev_p=dedup_pol.get(pol_key)
                        if prev_p is None or (amt_max, tx_date) > (prev_p['amt_max'], prev_p['tx_date']):
                            dedup_pol[pol_key]={
                                'trade':trade,'tx_date':tx_date,'disc_date':disc_date,'disclosed_at':disclosed_at,
                                'ev_date':ev_date,'tx_type':tx_type,'p_dir':p_dir,'amt_range':amt_range,'amt_max':amt_max,
                                'pol_name':pol_name,
                            }
                    for rec_p in dedup_pol.values():
                        amt_max=rec_p['amt_max']
                        p_dir=rec_p['p_dir']
                        p_sc=0.75 if amt_max>=100000.0 else 0.65
                        pol_name=rec_p['pol_name']
                        tx_date=rec_p['tx_date']
                        disc_date=rec_p['disc_date']
                        disclosed_at=rec_p['disclosed_at']
                        ev_date=rec_p['ev_date']
                        tx_type=rec_p['tx_type']
                        trade=rec_p['trade']
                        if disclosed_at:
                            pol_usable=max(parse_timestamp(pol_first_rec), parse_timestamp(disclosed_at)).astimezone(timezone.utc).isoformat()
                            pol_obs_at=pol_first_rec if disc_date==today.isoformat() else disclosed_at
                        else:
                            # Absent disclosure date -> conservative availability = immutable first_received_at
                            pol_usable=pol_first_rec
                            pol_obs_at=pol_first_rec
                        self.store.catalyst(
                            symbol,
                            'politician_trade',
                            p_dir,
                            p_sc,
                            {
                                'source':'robinhood_politician_trades',
                                'source_domain':'robinhood.com',
                                'producer_kind':'osint_politician',
                                'politician_name':pol_name,
                                'party':trade.get('party',''),
                                'transaction_type':tx_type,
                                'transaction_date':tx_date,
                                'disclosure_date':disc_date,
                                'disclosed_at':disclosed_at,
                                'first_received_at':pol_first_rec,
                                'usable_at':pol_usable,
                                'amount_range':rec_p['amt_range'],
                            },
                            evidence_expiry(ev_date, window_days=45),
                            key=f"pol:{symbol}:{pol_name}:{tx_date}:{tx_type}",
                            observed_at=pol_obs_at,
                        )
                        counts['politician_trades']+=1
                        st['politician']+=1
                        st['pol_bias']=max(-0.55,min(0.65,st['pol_bias']+p_dir*0.75))
                        if len(st['notes'])<3:
                            st['notes'].append(f"Politician {tx_type} ({disc_date or ev_date})")
                    st['bias']+=st['pol_bias']
                except Exception as exc:
                    st['politician_ok']=False
                    if 'Broker rejected tool request: get_politician_trades' not in str(exc):
                        errors['politician_'+symbol]=type(exc).__name__+': '+str(exc)[:120]
            if not name or is_non_corp_etf:continue
            try:
                payload={'filters':{'recipient_search_text':[name],'award_type_codes':['A','B','C','D'],
                           'time_period':[{'start_date':start,'end_date':today.isoformat()}]},
                         'fields':['Award ID','Recipient Name','Award Amount','Description','Start Date','Awarding Agency'],
                         'page':1,'limit':5,'sort':'Award Amount','order':'desc'}
                _aw_retryable_codes = (429, 502, 503, 504)
                for _aw_attempt in range(2):
                    try:
                        data=json.loads(fetch('https://api.usaspending.gov/api/v2/search/spending_by_award/',body=payload,timeout=25))
                        break
                    except urllib.error.HTTPError as exc_aw_h:
                        if getattr(exc_aw_h, 'code', None) in _aw_retryable_codes and _aw_attempt == 0:
                            if awards_retry_backoff > 0.0:
                                time.sleep(awards_retry_backoff)
                            continue
                        raise
                    except (TimeoutError, urllib.error.URLError, OSError):
                        if _aw_attempt == 0:
                            if awards_retry_backoff > 0.0:
                                time.sleep(awards_retry_backoff)
                            continue
                        raise
                if not isinstance(data.get('results'),list):raise ValueError('Award results missing')
                st['award_ok']=True
                aw_rec=utcnow()
                for award in data['results']:
                    award_date=str(award.get('Start Date') or '')[:10]
                    if not start<=award_date<=today.isoformat():continue
                    award_amt=float(award.get('Award Amount') or 0.0)
                    if award_amt<=25000.0:continue
                    aw_dir=0.55 if award_amt>=5_000_000.0 else (0.40 if award_amt>=500_000.0 else 0.22)
                    aw_sc=0.85 if award_amt>=5_000_000.0 else (0.70 if award_amt>=500_000.0 else 0.55)
                    self.store.catalyst(symbol,'federal_award_match',aw_dir,aw_sc,{'source':'usaspending.gov','source_domain':'usaspending.gov','matched_name':name,
                        'producer_kind':'osint_award','award_date':award_date,'first_received_at':aw_rec,'usable_at':aw_rec,
                        'award':award,'identity_requires_review':True},evidence_expiry(award_date),key='award:'+symbol+':'+str(award.get('Award ID')),
                        observed_at=None if award_date==today.isoformat() else evidence_observed_at(award_date))
                    counts['federal_awards']+=1
                    st['awards']+=1
                    st['bias']+=aw_dir*0.85
                    if len(st['notes'])<3:
                        st['notes'].append(f"USAspending award ({award_date})")
            except TimeoutError:
                st['award_ok']=False
            except urllib.error.HTTPError as exc_aw:
                st['award_ok']=False
                if getattr(exc_aw, 'code', None) != 504:
                    errors['awards_'+symbol]=type(exc_aw).__name__+': '+str(exc_aw)[:120]
            except Exception as exc:
                st['award_ok']=False
                errors['awards_'+symbol]=type(exc).__name__+': '+str(exc)[:120]
            cisa_rec=utcnow()
            for event in (catalog or {}).get('vulnerabilities',[]):
                vendor=event.get('vendorProject','')
                date_added=str(event.get('dateAdded') or '')[:10]
                if start<=date_added<=today.isoformat() and vendor_matches_issuer(vendor,name):
                    self.store.catalyst(symbol,'cyber_vendor_match',-.3,.6,{'source':'cisa.gov','source_domain':'cisa.gov','date_added':date_added,'event':event,
                        'producer_kind':'osint_cisa','first_received_at':cisa_rec,'usable_at':cisa_rec,
                        'identity_requires_review':True,'interpretation':'Affected vendor product; not proof of a company breach'},
                        evidence_expiry(date_added),key='cisa:'+symbol+':'+event['cveID'],observed_at=None if date_added==today.isoformat() else evidence_observed_at(date_added))
                    counts['cyber_events']+=1
                    st['cyber']+=1
                    st['bias']-=0.30
                    if len(st['notes'])<3:
                        st['notes'].append(f"CISA {event.get('cveID','CVE')}")
        self.store.set('processed_mcp_filings', processed_mcp_filings)
        self.store.set('processed_form4_xml', processed_form4_xml)
        veto_expiry_days=float(self.cfg.get('osint_veto_expiry_days', 7) or 7)
        try:
            import sys, sqlite3
            from pathlib import Path
            from contextlib import closing
            for cand_dir in (self.root/'Options_Trading_Campaign', Path(__file__).resolve().parent.parent/'Options_Trading_Campaign'):
                if cand_dir.exists() and str(cand_dir) not in sys.path:
                    sys.path.append(str(cand_dir))
            radar_init_err=''
            try:
                from osint_radar import OSINTRadar
                radar=OSINTRadar(offline_mode=True)
            except Exception as exc_r:
                radar=None
                radar_init_err=type(exc_r).__name__+': '+str(exc_r)[:120]
                errors['osint_radar_init']=radar_init_err
            mem_db=self.root/'database/trading_memory.db'
            now_dt_utc=datetime.now(timezone.utc)
            now_iso=now_dt_utc.isoformat()
            if mem_db.exists():
                with closing(sqlite3.connect(mem_db,timeout=10)) as c,c:
                    c.row_factory=sqlite3.Row
                    c.execute('''CREATE TABLE IF NOT EXISTS osint_radar_signals (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT,
                        symbol TEXT,
                        composite_bias REAL,
                        confidence REAL,
                        risk_veto INTEGER,
                        veto_reason TEXT,
                        active_contracts_count INTEGER,
                        sec_8k_count INTEGER,
                        cyber_threats_count INTEGER,
                        summary TEXT,
                        updated_at TEXT,
                        source_status TEXT DEFAULT 'OK',
                        veto_preserved_from_prior INTEGER DEFAULT 0,
                        source_health_json TEXT
                    )''')
                    existing_cols={r[1] for r in c.execute('PRAGMA table_info(osint_radar_signals)').fetchall()}
                    for col_name, col_def in (
                        ('source_status', "TEXT DEFAULT 'OK'"),
                        ('veto_preserved_from_prior', 'INTEGER DEFAULT 0'),
                        ('source_health_json', 'TEXT'),
                    ):
                        if col_name not in existing_cols:
                            c.execute(f'ALTER TABLE osint_radar_signals ADD COLUMN {col_name} {col_def}')
                    c.execute("UPDATE osint_radar_signals SET timestamp = COALESCE(timestamp, updated_at), active_contracts_count = COALESCE(active_contracts_count, 0), sec_8k_count = COALESCE(sec_8k_count, 0), cyber_threats_count = COALESCE(cyber_threats_count, 0), summary = COALESCE(summary, 'OSINT Radar Scan: Normal') WHERE timestamp IS NULL OR summary IS NULL")

                    # D5: Read prior material vetoes BEFORE inserting new rows or pruning so partial/failed scans NEVER erase an active veto!
                    prior_by_sym={}
                    if selected:
                        ph_sel=','.join('?' for _ in selected)
                        for pr in c.execute(
                            f"SELECT symbol, risk_veto, veto_reason, composite_bias, confidence, COALESCE(timestamp, updated_at, '') AS ts "
                            f"FROM osint_radar_signals WHERE symbol IN ({ph_sel}) ORDER BY id DESC",
                            tuple(selected),
                        ).fetchall():
                            sym_p=str(pr['symbol'] or '').upper().strip()
                            if sym_p and sym_p not in prior_by_sym:
                                prior_by_sym[sym_p]=dict(pr)

                    for symbol in selected:
                        st=sym_stats[symbol]
                        sanctioned,s_reason=False,''
                        if radar is not None:
                            try:
                                sanctioned,s_reason=radar.check_ofac_sanctions(symbol)
                                st['sanctions_ok']=True
                            except Exception as exc_ofac:
                                st['sanctions_ok']=False
                                errors['ofac_'+symbol]=type(exc_ofac).__name__+': '+str(exc_ofac)[:120]
                        else:
                            st['sanctions_ok']=False

                        if sanctioned:
                            self.store.catalyst(symbol,'ofac_sdn_veto',-1.0,2.5,{
                                'source':'ofac.treasury.gov','source_domain':'ofac.treasury.gov',
                                'producer_kind':'osint_ofac','reason':s_reason,
                                'first_received_at':now_iso,'usable_at':now_iso,
                            },expiry,key='ofac:'+symbol,observed_at=now_iso)

                        sec_failed = (st.get('sec_ok') is False)
                        sanctions_failed = not bool(st.get('sanctions_ok'))
                        failed_sources = [
                            src_k for src_k, ok_v in (
                                ('sec', st.get('sec_ok')),
                                ('sanctions', st.get('sanctions_ok')),
                                ('politician', st.get('politician_ok')),
                                ('awards', st.get('award_ok')),
                                ('cisa', st.get('cisa_ok')),
                            ) if ok_v is False
                        ]
                        if sec_failed and sanctions_failed:
                            source_status='UNKNOWN'
                        elif failed_sources:
                            source_status='DEGRADED'
                        else:
                            source_status='OK'

                        fresh_veto=bool(sanctioned or st['veto'])
                        fresh_reason=s_reason if sanctioned else st['veto_reason']
                        comp_bias=-3.0 if sanctioned else max(-2.5,min(2.5,round(st['bias'],4)))
                        veto_preserved=False

                        prior_rec=prior_by_sym.get(symbol)
                        prior_has_veto=bool(prior_rec and int(prior_rec.get('risk_veto') or 0)==1)
                        prior_unexpired=False
                        if prior_has_veto:
                            pts=str(prior_rec.get('ts') or '').strip()
                            if pts:
                                try:
                                    p_age_days=(now_dt_utc - parse_timestamp(pts).astimezone(timezone.utc)).total_seconds()/86400.0
                                    prior_unexpired=(p_age_days <= veto_expiry_days)
                                except Exception:
                                    prior_unexpired=True
                            else:
                                prior_unexpired=True

                        if fresh_veto:
                            is_veto=True
                            v_reason=fresh_reason
                        elif prior_has_veto and prior_unexpired and (sec_failed or sanctions_failed):
                            # Partial or failed scan: RETAIN last known material veto until positive clearance or expiry!
                            is_veto=True
                            v_reason=str(prior_rec.get('veto_reason') or 'Preserved prior OSINT veto (partial scan)')
                            veto_preserved=True
                            prior_bias=finite(prior_rec.get('composite_bias'), -1.0)
                            comp_bias=min(comp_bias, float(prior_bias if prior_bias is not None else -1.0))
                        else:
                            is_veto=False
                            v_reason=''

                        conf=0.95 if is_veto else (0.78 if (st['sec'] or st['form4_clusters'] or st['awards'] or st['cyber'] or st['politician']) else (0.35 if source_status!='OK' else 0.55))
                        ofac_tag='VETO' if sanctioned else ('CLEAN' if st['sanctions_ok'] else 'UNKNOWN')
                        sec_tag=str(st['sec']) if st['sec_ok'] else ('N/A' if st['sec_ok'] is None else 'UNKNOWN')
                        if st['notes']:
                            summary_str='; '.join(st['notes'])
                            if source_status!='OK':
                                summary_str+=f" [STATUS={source_status} OFAC={ofac_tag}]"
                        else:
                            summary_str=f"SEC={sec_tag} Form4={st['form4_clusters']} Awards={st['awards']} CISA={st['cyber']} OFAC={ofac_tag} STATUS={source_status}"
                        if veto_preserved:
                            summary_str=f"[VETO_PRESERVED] {v_reason}; {summary_str}"
                        source_health_payload={
                            'sec_ok':st.get('sec_ok'),
                            'sanctions_ok':st.get('sanctions_ok'),
                            'politician_ok':st.get('politician_ok'),
                            'award_ok':st.get('award_ok'),
                            'cisa_ok':st.get('cisa_ok'),
                            'source_status':source_status,
                            'failed_sources':failed_sources,
                            'veto_preserved_from_prior':veto_preserved,
                        }
                        c.execute(
                            '''INSERT INTO osint_radar_signals (
                                timestamp, symbol, composite_bias, confidence, risk_veto, veto_reason,
                                active_contracts_count, sec_8k_count, cyber_threats_count, summary, updated_at,
                                source_status, veto_preserved_from_prior, source_health_json
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                            (
                                now_iso,symbol,comp_bias,conf,1 if is_veto else 0,v_reason or '',
                                st['awards'],st['sec'],st['cyber'],summary_str,now_iso,
                                source_status,1 if veto_preserved else 0,json.dumps(source_health_payload),
                            )
                        )
                    prune_cutoff=(now_dt_utc-timedelta(days=7)).isoformat()
                    c.execute(
                        "DELETE FROM osint_radar_signals WHERE COALESCE(timestamp, updated_at, '') < ?",
                        (prune_cutoff,)
                    )
                    c.execute(
                        "DELETE FROM osint_radar_signals WHERE id NOT IN (SELECT MAX(id) FROM osint_radar_signals GROUP BY symbol)"
                    )
        except Exception as exc:
            errors['osint_radar_sync']=type(exc).__name__+': '+str(exc)[:120]
        return self.health(status='partial' if errors else 'healthy',selected_symbols=selected,
            sec_issuer_directory=len(directory),**counts,errors=errors)

