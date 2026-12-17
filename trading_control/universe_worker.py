"""Broker-wide discovery, point-in-time evidence and rotating historical enrichment."""
import hashlib
import json
import math
import statistics
from datetime import datetime,timezone,timedelta
from zoneinfo import ZoneInfo
from .discovery_common import Worker,finite
from .types import utcnow,parse_timestamp


SCANNER_PROVENANCE_TAGS = (
    'unusual_options',
    'intraday_momentum_options',
    'positive_movers',
    'negative_movers',
    'unusual_volume',
    'intraday_rvol_1h',
)
OPTION_SCANNER_TAGS = ('unusual_options', 'intraday_momentum_options')

_STALE_SCANNER_DYNAMIC_KEYS = (
    '% Change', 'pct_change', 'Net change', 'net_change',
    'Relative volume', 'relative_volume', 'IV rank', 'iv_rank',
    'Volume', 'volume', 'Last', 'Ask Price', 'Close', 'Price',
    'last_price', 'spot',
)


def is_scanner_snapshot_fresh(scanner_at, *, now=None, is_rth=None):
    """Strict scanner_at TTL check: <= 4h during RTH, <= 24h off-hours."""
    if not scanner_at:
        return False
    now_utc = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if is_rth is None:
        try:
            from .calendar import market_session
            sess = market_session(now_utc, include_extended=True)
            is_rth = (sess.get('market_hours') == 'regular_hours')
        except Exception:
            is_rth = False
    max_age_s = 4.0 * 3600.0 if is_rth else 24.0 * 3600.0
    try:
        dt = parse_timestamp(str(scanner_at)).astimezone(timezone.utc)
    except (ValueError, TypeError):
        return False
    age_s = (now_utc - dt).total_seconds()
    return -300.0 <= age_s <= max_age_s


def sanitize_stale_scanner(scan):
    """Zeroes out stale intraday scanner metrics while preserving static issuer descriptors (Name, Market cap)."""
    if not isinstance(scan, dict) or not scan:
        return {}
    cleaned = {k: v for k, v in scan.items() if k not in _STALE_SCANNER_DYNAMIC_KEYS}
    return cleaned


def screen_definitions():
    base=[{'filter_type':'FILTER_TYPE_INSTRUMENT_TYPE','predicate':'=','values':['STOCK']},
          {'filter_type':'FILTER_TYPE_VOLUME','predicate':'>','values':['200000'],'interval':'1d'},
          {'filter_type':'FILTER_TYPE_ASK_PRICE','predicate':'>','values':['3']}]
    mcap_500m={'filter_type':'FILTER_TYPE_MARKET_CAP','predicate':'>=','values':['500000000']}
    opt_liq=[
        mcap_500m,
        {'filter_type':'FILTER_TYPE_TOTAL_OPTIONS_VOLUME','predicate':'>=','values':['2500']},
        {'filter_type':'FILTER_TYPE_TOTAL_OPEN_INTEREST','predicate':'>=','values':['5000']},
    ]
    return {
        'positive_movers':base+[mcap_500m,{'filter_type':'FILTER_TYPE_PERCENT_CHANGE_FROM_CLOSE','predicate':'>','values':['0.02'],'interval':'1d','plot':'Close'}],
        'negative_movers':base+[mcap_500m,{'filter_type':'FILTER_TYPE_PERCENT_CHANGE_FROM_CLOSE','predicate':'<','values':['-0.02'],'interval':'1d','plot':'Close'}],
        'unusual_volume':base+[mcap_500m,{'filter_type':'FILTER_TYPE_RELATIVE_VOLUME','predicate':'>','values':['1.5'],'interval':'1d','length':30}],
        'intraday_rvol_1h':base+[mcap_500m,{'filter_type':'FILTER_TYPE_RELATIVE_VOLUME','predicate':'>','values':['1.5'],'interval':'1h','length':14}],
        'unusual_options':base+opt_liq+[{'filter_type':'FILTER_TYPE_RELATIVE_OPTIONS_VOLUME','predicate':'>','values':['1.5'],'interval':'1d','length':30}],
        'intraday_momentum_options':base+opt_liq+[
            {'filter_type':'FILTER_TYPE_RELATIVE_OPTIONS_VOLUME','predicate':'>','values':['1.4'],'interval':'1d','length':30},
            {'filter_type':'FILTER_TYPE_RELATIVE_VOLUME','predicate':'>','values':['1.3'],'interval':'1d','length':30},
            {'filter_type':'FILTER_TYPE_PERCENT_CHANGE_FROM_CLOSE','predicate':'>','values':['0.015'],'interval':'1d','plot':'Close'},
        ],
        'liquid_universe':base}


def score_universe_candidate(
    symbol,
    scan=None,
    features=None,
    events=None,
    hist_bars=None,
    fundamentals=None,
    ar_info=None,
    *,
    min_price=3.0,
    min_market_cap=100_000_000.0,
    min_dollar_volume=1_000_000.0,
):
    """
    Computes liquidity-gated discovery score while penalizing penny stocks (<$3),
    nano/microcaps (<$100M market cap), illiquid dollar volume (<$1M), and extreme crash outliers
    (e.g., PARA -89%, ADIG -50%, CJMB $1.05 -46%) when price/cap/volume fields exist.
    """
    scan = scan if isinstance(scan, dict) else {}
    events = list(events or [])
    hist_bars = list(hist_bars or [])
    fundamentals = fundamentals if isinstance(fundamentals, dict) else {}

    change = finite(scan.get('% Change'), 0.0)
    relative_volume = finite(scan.get('Relative volume'), 1.0)

    # Signed/crash-guarded move scoring instead of blind abs(change)*150
    if change >= 0.0:
        move_pts = min(30.0, change * 150.0)
    elif change > -0.20:
        move_pts = min(24.0, abs(change) * 125.0)
    else:
        move_pts = max(0.0, 6.0 - abs(change) * 25.0)

    rvol_pts = min(30.0, max(0.0, relative_volume - 1.0) * 10.0)
    event_pts = min(30.0, len(events) * 5.0)
    score = move_pts + rvol_pts + event_pts

    if isinstance(features, dict) and 'momentum_20' in features:
        mom20 = finite(features.get('momentum_20'), 0.0)
        if mom20 >= 0.0:
            score += min(10.0, mom20 * 50.0)
        elif mom20 > -0.25:
            score += min(4.0, abs(mom20) * 15.0)

    last_px = finite(
        scan.get('Last') or scan.get('Ask Price') or scan.get('Close') or scan.get('Price')
    )
    if (last_px is None or last_px <= 0.0) and hist_bars:
        last_px = finite(hist_bars[-1].get('close'))

    if isinstance(ar_info, dict) and last_px and last_px > 0.0:
        m_tgt = finite(ar_info.get('mean_target'))
        b_rat = finite(ar_info.get('buy_ratio'))
        if m_tgt and m_tgt > last_px * 1.15 and (b_rat is None or b_rat >= 0.65):
            score += min(6.0, ((m_tgt / last_px) - 1.0) * 12.0)

    mkt_cap = finite(
        scan.get('Market cap')
        if scan.get('Market cap') is not None
        else (scan.get('market_cap') if scan.get('market_cap') is not None else fundamentals.get('market_cap'))
    )
    bar_vol = finite(scan.get('Volume'))
    if (bar_vol is None or bar_vol <= 0.0) and hist_bars:
        bar_vol = finite(hist_bars[-1].get('volume'))

    liquidity_qualified = True
    penalty_reasons = []
    if last_px is not None and last_px > 0.0 and last_px < float(min_price):
        liquidity_qualified = False
        penalty_reasons.append('below_min_price')
        score = min(score * 0.08, 4.5)
    if mkt_cap is not None and mkt_cap > 0.0 and mkt_cap < float(min_market_cap):
        liquidity_qualified = False
        penalty_reasons.append('below_min_market_cap')
        score = min(score * 0.12, 7.5)
    if last_px is not None and last_px > 0.0 and bar_vol is not None and bar_vol > 0.0:
        if (last_px * bar_vol) < float(min_dollar_volume):
            liquidity_qualified = False
            penalty_reasons.append('below_min_dollar_volume')
            score = min(score * 0.15, 8.0)
    if change <= -0.25:
        liquidity_qualified = False
        penalty_reasons.append('severe_crash_outlier')
        score = min(score * 0.15, 9.0)

    return round(max(0.0, score), 3), liquidity_qualified, penalty_reasons


def enrich_discovery_candidate(
    report,
    *,
    live_scanners=None,
    hist_bars=None,
    options_core_set=None,
    now=None,
    is_rth=None,
):
    """
    Attaches clean, typed, direction-aware metadata onto a discovery candidate dict
    for downstream 3-slot dynamic option discovery (`options_worker`) and high-score
    intraday equity selection (`service.py`), enforcing strict scanner_at TTL and
    NEVER inferring unusual_options=True from historical universe.sources.
    """
    if not isinstance(report, dict):
        return report
    scan = report.get('scanner') if isinstance(report.get('scanner'), dict) else {}
    hist_bars = list(hist_bars or [])
    opt_core = {str(s).upper().strip() for s in (options_core_set or ())}
    sym = str(report.get('symbol') or '').upper().strip()

    live_list = [str(x).strip() for x in (live_scanners or []) if x]
    scanner_at = report.get('scanner_at')
    scanner_stale = bool(report.get('scanner_stale', False))
    if scanner_at is not None and not is_scanner_snapshot_fresh(scanner_at, now=now, is_rth=is_rth):
        scanner_stale = True
        scan = sanitize_stale_scanner(scan)
        report['scanner'] = scan
        if not live_list:
            live_list = []
        else:
            # Explicit stale scanner_at invalidates stale live_scanners too
            live_list = []
    elif scanner_stale and not live_list:
        scan = sanitize_stale_scanner(scan)
        report['scanner'] = scan

    live_tags = sorted({t for t in live_list if t in SCANNER_PROVENANCE_TAGS})
    # Strict live-only provenance: NEVER carry stale historical universe.sources into scanner_tags or unusual_options!
    scanner_tags = list(live_tags)

    # Normalize spot / last_price
    spot = finite(
        scan.get('Last')
        or scan.get('Ask Price')
        or scan.get('Close')
        or scan.get('Price')
        or scan.get('last_price')
        or scan.get('spot')
    )
    if (spot is None or spot <= 0.0) and hist_bars:
        spot = finite(hist_bars[-1].get('close'))
    spot_val = round(float(spot), 4) if (spot is not None and spot > 0.0) else None

    # Normalize intraday % change (decimal fraction, e.g., +0.045 = +4.5%, -0.052 = -5.2%)
    pct_chg = finite(scan.get('% Change') if '% Change' in scan else scan.get('pct_change'))
    if pct_chg is None and len(hist_bars) >= 2:
        prev_c = finite(hist_bars[-2].get('close'))
        cur_c = finite(hist_bars[-1].get('close'))
        if prev_c and prev_c > 0.0 and cur_c and cur_c > 0.0:
            pct_chg = (cur_c - prev_c) / prev_c
    pct_chg_val = round(float(pct_chg), 6) if pct_chg is not None else 0.0

    # Normalize volume and relative volume surge
    vol = finite(scan.get('Volume') if 'Volume' in scan else scan.get('volume'))
    if (vol is None or vol <= 0.0) and hist_bars:
        vol = finite(hist_bars[-1].get('volume'))
    vol_val = round(float(vol), 2) if (vol is not None and vol > 0.0) else 0.0

    rvol = finite(scan.get('Relative volume') if 'Relative volume' in scan else scan.get('relative_volume'), 1.0)
    rvol_val = round(float(rvol), 4) if (rvol is not None and rvol > 0.0) else 1.0

    dollar_vol = round(float(spot_val * vol_val), 2) if (spot_val is not None and vol_val > 0.0) else 0.0

    # Option scanner provenance & optionable liquidity hint (strictly from fresh live_tags, never historical sources)
    unusual_opts = bool(any(t in OPTION_SCANNER_TAGS for t in live_tags))
    liq_ok = bool(report.get('liquidity_qualified', True))
    has_liq_opt = int(report.get('has_liquid_options') or 0)
    is_core_opt = sym in opt_core

    if unusual_opts or has_liq_opt == 1 or is_core_opt:
        optionable_hint = bool(spot_val is None or spot_val >= 3.0)
    else:
        optionable_hint = bool(
            liq_ok
            and spot_val is not None
            and spot_val >= 5.0
            and vol_val >= 200_000.0
            and dollar_vol >= 2_000_000.0
        )

    # Direction bias (supports BOTH upside Call/Equity and downside Put setups)
    if pct_chg_val >= 0.01 or (pct_chg_val >= 0.0 and any(t in ('positive_movers', 'intraday_momentum_options') for t in live_tags)):
        direction_bias = 'bullish'
    elif pct_chg_val <= -0.01 or (pct_chg_val <= 0.0 and 'negative_movers' in live_tags):
        direction_bias = 'bearish'
    else:
        direction_bias = 'neutral'

    report['scanner_stale'] = scanner_stale
    report['scanner_tags'] = scanner_tags
    report['live_scanner_tags'] = live_tags
    report['pct_change'] = pct_chg_val
    report['spot'] = spot_val
    report['last_price'] = spot_val
    report['volume'] = vol_val
    report['relative_volume'] = rvol_val
    report['dollar_volume'] = dollar_vol
    report['unusual_options'] = unusual_opts
    report['optionable_hint'] = optionable_hint
    report['direction_bias'] = direction_bias
    report['is_core_option_symbol'] = is_core_opt
    return report


def select_balanced_discovery_candidates(candidates, *, limit=36):
    """
    Selects a direction-balanced candidate slate for `control.db:state['discovery_candidates']`
    so BOTH top upside (bullish) and top downside (bearish) movers plus live unusual-options
    and intraday-momentum-options hits are represented every cycle.
    """
    pool = [c for c in (candidates or []) if isinstance(c, dict) and c.get('symbol')]
    if not pool:
        return []
    pool_sorted = sorted(pool, key=lambda r: float(r.get('discovery_score') or 0.0), reverse=True)
    cap = max(1, int(limit))
    selected = []
    seen = set()

    def _add_bucket(items, quota):
        added = 0
        for it in items:
            sym = str(it.get('symbol') or '')
            if not sym or sym in seen:
                continue
            seen.add(sym)
            selected.append(it)
            added += 1
            if added >= quota or len(selected) >= cap:
                break

    # 1. Option-scanner & optionable hits (prioritizing non-core dynamic discovery candidates first)
    opt_hits = [
        c for c in pool_sorted
        if c.get('optionable_hint') and (c.get('unusual_options') or any(t in OPTION_SCANNER_TAGS for t in (c.get('scanner_tags') or [])))
    ]
    opt_hits.sort(
        key=lambda r: (
            0 if not r.get('is_core_option_symbol') else 1,
            0 if r.get('live_scanner_tags') else 1,
            -float(r.get('discovery_score') or 0.0),
        )
    )
    _add_bucket(opt_hits, min(10, cap))

    # 2. Top bullish / upside movers (positive_movers or pct_change >= +1.5%)
    bull_hits = [
        c for c in pool_sorted
        if c.get('direction_bias') == 'bullish'
        or float(c.get('pct_change') or 0.0) >= 0.015
        or 'positive_movers' in (c.get('scanner_tags') or [])
    ]
    _add_bucket(bull_hits, min(10, cap))

    # 3. Top bearish / downside movers (negative_movers or pct_change <= -1.5%, excluding crash traps <= -25%)
    bear_hits = [
        c for c in pool_sorted
        if (
            c.get('direction_bias') == 'bearish'
            or float(c.get('pct_change') or 0.0) <= -0.015
            or 'negative_movers' in (c.get('scanner_tags') or [])
        )
        and float(c.get('pct_change') or 0.0) > -0.25
    ]
    _add_bucket(bear_hits, min(10, cap))

    # 4. Backfill remaining slots by top overall discovery_score
    _add_bucket(pool_sorted, cap)

    selected.sort(key=lambda r: float(r.get('discovery_score') or 0.0), reverse=True)
    return selected[:cap]


def empirical_features(bars):
    if len(bars)<21:return None
    prices=[b['close'] for b in bars]
    returns=[math.log(b/a) for a,b in zip(prices,prices[1:])]
    recent=returns[-20:]
    return {'momentum_5':prices[-1]/prices[-6]-1,'momentum_20':prices[-1]/prices[-21]-1,
            'realized_volatility':statistics.stdev(recent)*math.sqrt(252),
            'sample_count':len(returns),'last_bar':bars[-1]['as_of'],
            'empirical_5day_returns':[prices[i+5]/prices[i]-1 for i in range(len(prices)-5)]}


class UniverseWorker(Worker):
    role='discover'
    def cycle(self):
        from .news_worker import is_non_equity_instrument, KNOWN_TICKER_NAME_MAP
        sec_dir=self.store.get('sec_directory',{}) or {}
        existing_names={r['symbol']:r['name'] for r in self.store.universe(max_age_days=365) if r.get('name')}
        def _lookup_name(sym, row=None):
            if isinstance(row,dict):
                for k in ('name','company_name','simple_name','title'):
                    if row.get(k):return str(row[k]).strip()
            return existing_names.get(sym) or (sec_dir.get(sym) or {}).get('title') or KNOWN_TICKER_NAME_MAP.get(sym,'')
        options_core = list(self.control.get('options_core_universe', []))
        options_core_set = set(options_core)
        all_init_syms = set(self.control.get('symbols', [])) | set(self.ledger.get('account', {}).get('positions', {})) | options_core_set
        init_syms = [
            {
                'symbol': symbol,
                'source': 'options_core_universe' if symbol in options_core_set else 'configured_or_held',
                'name': _lookup_name(symbol),
                'payload': {'has_liquid_options': 1 if symbol in options_core_set else 0}
            }
            for symbol in all_init_syms
        ]
        self.store.add_symbols_batch(init_syms)
        errors={};coverage={}
        # Fresh fields are sourced from the broker scanner; IV rank is never synthesized.
        columns=[{'display_name':'IV rank','expression':'ivRank'},{'display_name':'Market cap'},
                 {'display_name':'Relative volume','expression':'dayVolume / volumeAvg(candleCount=30, candlePeriod="1d", session="all")'}]
        scan_batch = []
        live_scanners_by_sym = {}
        for name,filters in screen_definitions().items():
            try:
                has_rvol_filter = any(f.get('filter_type') == 'FILTER_TYPE_RELATIVE_VOLUME' for f in filters)
                chosen_columns=[c for c in columns if not (has_rvol_filter and c['display_name']=='Relative volume')]
                result=self.broker.call('preview_scan',{'filters':filters,'columns':chosen_columns})['result']
                rows=result['results'] or []
                coverage[name]={'total_matches':result['total_items'],'returned':len(rows),'truncated':result['total_items']>len(rows)}
                now_scan = utcnow()
                for row in rows:
                    if row.get('instrument_type')!='EQUITY' or not row.get('ticker'):continue
                    tkr_s = str(row['ticker']).upper().strip()
                    if not tkr_s:continue
                    sc_hits = live_scanners_by_sym.setdefault(tkr_s, [])
                    if name not in sc_hits:
                        sc_hits.append(name)
                    co_name=row.get('columns',{}).get('Name','') or _lookup_name(row['ticker'],row)
                    scan_batch.append({
                        'symbol': row['ticker'],
                        'source': name,
                        'name': co_name,
                        'instrument_id': row.get('instrument_id', ''),
                        'payload': {
                            'scanner': row['columns'],
                            'scanner_at': now_scan,
                            'live_scanners': list(sc_hits),
                            'live_scanners_at': now_scan,
                        },
                    })
            except Exception as exc:errors[name]=type(exc).__name__+': '+str(exc)[:120]
        # Rotate market-cap slices (>= $100M liquid issuers) when the server caps a wide screen's result count.
        bounds=[('100000000','500000000'),('500000000','2000000000'),
                ('2000000000','10000000000'),('10000000000','100000000000'),('100000000000','100000000000000')]
        pending=self.store.get('scanner_partitions',[])
        selected_partitions=[(*pair,0) for pair in self.rotation(bounds,2,key='market_cap_slice')]
        if pending:selected_partitions.append(tuple(pending.pop(0)))
        for lo,hi,depth in selected_partitions:
            try:
                filters=screen_definitions()['liquid_universe']+[{'filter_type':'FILTER_TYPE_MARKET_CAP','predicate':'BETWEEN','values':[lo,hi]}]
                result=self.broker.call('preview_scan',{'filters':filters,'columns':columns})['result']
                rows=result['results'] or [];name='market_cap_'+lo+'_'+hi
                coverage[name]={'total_matches':result['total_items'],'returned':len(rows),'truncated':result['total_items']>len(rows)}
                if result['total_items']>len(rows) and depth<12:
                    middle=str((int(lo)+int(hi))//2)
                    for part in [[lo,middle,depth+1],[middle,hi,depth+1]]:
                        if part not in pending:pending.append(part)
                now_mc = utcnow()
                for row in rows:
                    if row.get('ticker') and row.get('instrument_type')=='EQUITY':
                        co_name=row['columns'].get('Name','') or _lookup_name(row['ticker'],row)
                        scan_batch.append({
                            'symbol': row['ticker'],
                            'source': name,
                            'name': co_name,
                            'instrument_id': row.get('instrument_id', ''),
                            'payload': {'scanner': row['columns'], 'scanner_at': now_mc},
                        })
            except Exception as exc:errors['market_cap_'+lo]=type(exc).__name__+': '+str(exc)[:100]
        b_schemas = getattr(self.broker, 'schemas', {}) or {}
        if 'get_scans' in b_schemas and 'run_scan' in b_schemas:
            try:
                scans_resp = self.broker.call('get_scans', {}) or {}
                saved_scans = scans_resp.get('scans') or scans_resp.get('results') or []
                now_saved = utcnow()
                for sc_entry in (saved_scans if isinstance(saved_scans, list) else [])[:4]:
                    if not isinstance(sc_entry, dict):
                        continue
                    sid = str(sc_entry.get('id') or sc_entry.get('scan_id') or '').strip()
                    if not sid:
                        continue
                    sc_title = str(sc_entry.get('title') or sc_entry.get('name') or sid)[:48]
                    run_resp = self.broker.call('run_scan', {'scan_id': sid}) or {}
                    run_body = run_resp.get('result') if isinstance(run_resp.get('result'), dict) else run_resp
                    sc_rows = run_body.get('results') or run_body.get('rows') or run_body.get('instruments') or []
                    coverage['saved_scan_' + sid[:12]] = {
                        'title': sc_title,
                        'total_matches': int(run_body.get('total_items') or run_body.get('total_count') or len(sc_rows)),
                        'returned': len(sc_rows),
                    }
                    for row in (sc_rows if isinstance(sc_rows, list) else []):
                        if not isinstance(row, dict):
                            continue
                        tkr = str(row.get('ticker') or row.get('symbol') or '').upper().strip()
                        itype = str(row.get('instrument_type') or row.get('type') or 'EQUITY').upper()
                        if not tkr or itype not in ('EQUITY', 'STOCK'):
                            continue
                        cols_d = row.get('columns') if isinstance(row.get('columns'), dict) else {}
                        co_name = cols_d.get('Name', '') or _lookup_name(tkr, row)
                        scan_batch.append({
                            'symbol': tkr,
                            'source': 'saved_scan',
                            'name': co_name,
                            'instrument_id': str(row.get('instrument_id') or ''),
                            'payload': {'scanner': cols_d, 'saved_scan_title': sc_title, 'scanner_at': now_saved},
                        })
            except Exception as exc:
                errors['saved_scans'] = type(exc).__name__ + ': ' + str(exc)[:100]
        if scan_batch:
            self.store.add_symbols_batch(scan_batch)
        self.store.set('scanner_partitions',pending[:128])
        self.store.record('screens:'+utcnow(),'broker_screens',coverage)
        # Live Market Index Volatility & Benchmark Sensor (VIX, SPX, NDX via get_indexes + get_index_quotes + get_index_historicals)
        if 'get_indexes' in b_schemas and 'get_index_quotes' in b_schemas:
            try:
                idx_cache = self.store.get('index_instrument_map', {}) or {}
                cache_ts = str(idx_cache.get('updated_at') or '')
                id_map = dict(idx_cache.get('ids') or {})
                need_idx_lookup = (not id_map)
                if cache_ts and not need_idx_lookup:
                    try:
                        need_idx_lookup = (datetime.now(timezone.utc) - parse_timestamp(cache_ts)).total_seconds() > 7 * 86400
                    except Exception:
                        need_idx_lookup = False
                if need_idx_lookup:
                    idx_res = self.broker.call('get_indexes', {'symbols': 'VIX,SPX,NDX'})
                    for row_i in (idx_res.get('results') or idx_res.get('indexes') or []):
                        if isinstance(row_i, dict) and row_i.get('symbol') and (row_i.get('id') or row_i.get('instrument_id')):
                            id_map[str(row_i['symbol']).upper()] = str(row_i.get('id') or row_i.get('instrument_id'))
                    if id_map:
                        self.store.set('index_instrument_map', {'updated_at': utcnow(), 'ids': id_map})
                if id_map:
                    ny_tz = ZoneInfo('America/New_York')
                    today_et = datetime.now(ny_tz).date()
                    today_et_s = today_et.isoformat()
                    open_anchors = dict(self.store.get('index_open_anchors', {}) or {})
                    if open_anchors.get('date') != today_et_s:
                        open_anchors = {'date': today_et_s, 'levels': {}}
                    anchor_lvls = dict(open_anchors.get('levels') or {})

                    rev_map = {v: k for k, v in id_map.items()}
                    iq_res = self.broker.call('get_index_quotes', {'instrument_ids': list(id_map.values())})
                    macro_idx = {'observed_at': utcnow()}
                    explicit_prev_found = set()
                    for q_i in (iq_res.get('results') or iq_res.get('quotes') or []):
                        if not isinstance(q_i, dict):
                            continue
                        q_body = q_i.get('quote') if isinstance(q_i.get('quote'), dict) else q_i
                        iid = str(q_body.get('instrument_id') or q_i.get('instrument_id') or '')
                        sym_i = str(q_body.get('symbol') or rev_map.get(iid) or '').upper()
                        val_i = finite(q_body.get('value') or q_body.get('last_trade_price') or q_body.get('price') or q_body.get('mark_price'))
                        prev_i = finite(
                            q_body.get('previous_close')
                            or q_body.get('adjusted_previous_close')
                            or q_body.get('previous_close_value')
                            or q_body.get('previous_close_price')
                            or q_body.get('open')
                            or q_body.get('open_value')
                        )
                        if sym_i and val_i and val_i > 0:
                            if sym_i not in anchor_lvls:
                                anchor_lvls[sym_i] = float(val_i)
                            if prev_i and prev_i > 0:
                                chg_i = (val_i - prev_i) / prev_i
                                explicit_prev_found.add(sym_i)
                            else:
                                chg_i = 0.0
                            macro_idx[sym_i.lower() + '_level'] = round(float(val_i), 4)
                            macro_idx[sym_i.lower() + '_change'] = round(float(chg_i), 6)
                    if 'get_index_historicals' in b_schemas:
                        try:
                            ih_start = (datetime.now(timezone.utc) - timedelta(days=5)).strftime('%Y-%m-%dT%H:%M:%SZ')
                            ih_res = self.broker.call('get_index_historicals', {
                                'instrument_ids': list(id_map.values())[:10],
                                'start_time': ih_start,
                                'interval': '5minute',
                            }) or {}
                            for ser_i in (ih_res.get('results') or ih_res.get('historicals') or []):
                                if not isinstance(ser_i, dict):
                                    continue
                                iid_h = str(ser_i.get('instrument_id') or ser_i.get('id') or '')
                                sym_h = str(ser_i.get('symbol') or rev_map.get(iid_h) or '').upper()
                                raw_bars_h = ser_i.get('bars') or ser_i.get('data_points') or []
                                closes_h = []
                                prev_sess_close = None
                                today_first_open = None
                                for b_h in (raw_bars_h if isinstance(raw_bars_h, list) else []):
                                    if not isinstance(b_h, dict) or b_h.get('interpolated') is True:
                                        continue
                                    cv = finite(b_h.get('close_value') if 'close_value' in b_h else (b_h.get('close_price') if 'close_price' in b_h else b_h.get('close')))
                                    if cv is None or cv <= 0:
                                        continue
                                    closes_h.append(float(cv))
                                    b_ts_raw = b_h.get('begins_at') or b_h.get('timestamp')
                                    if b_ts_raw:
                                        try:
                                            b_dt_et = parse_timestamp(str(b_ts_raw)).astimezone(ny_tz)
                                            if b_dt_et.date() < today_et:
                                                prev_sess_close = float(cv)
                                            elif b_dt_et.date() == today_et and today_first_open is None:
                                                ov = finite(b_h.get('open_value') if 'open_value' in b_h else (b_h.get('open_price') if 'open_price' in b_h else b_h.get('open')), cv)
                                                today_first_open = float(ov if ov and ov > 0 else cv)
                                        except Exception:
                                            pass
                                if sym_h and sym_h not in explicit_prev_found:
                                    cur_lvl = finite(macro_idx.get(sym_h.lower() + '_level')) or (closes_h[-1] if closes_h else None)
                                    ref_prev = prev_sess_close or today_first_open or finite(anchor_lvls.get(sym_h))
                                    if cur_lvl and cur_lvl > 0 and ref_prev and ref_prev > 0 and abs(cur_lvl - ref_prev) > 0:
                                        macro_idx[sym_h.lower() + '_change'] = round(float((cur_lvl - ref_prev) / ref_prev), 6)
                                        explicit_prev_found.add(sym_h)
                                if sym_h == 'VIX' and len(closes_h) >= 4:
                                    v15 = (closes_h[-1] - closes_h[-4]) / max(closes_h[-4], 1e-4)
                                    v60 = ((closes_h[-1] - closes_h[-13]) / max(closes_h[-13], 1e-4)) if len(closes_h) >= 13 else v15
                                    macro_idx['vix_velocity_15m'] = round(float(v15), 5)
                                    macro_idx['vix_velocity_60m'] = round(float(v60), 5)
                                    macro_idx['vix_spike_alert'] = bool(v15 >= 0.045 or v60 >= 0.080)
                                elif sym_h in ('SPX', 'NDX') and len(closes_h) >= 4:
                                    lb = min(len(closes_h) - 1, 12)
                                    slope_60m = (closes_h[-1] - closes_h[-1 - lb]) / max(closes_h[-1 - lb], 1e-4)
                                    macro_idx[sym_h.lower() + '_intraday_slope'] = round(float(slope_60m), 6)
                            if 'ndx_intraday_slope' in macro_idx and 'spx_intraday_slope' in macro_idx:
                                macro_idx['ndx_spx_divergence'] = round(float(macro_idx['ndx_intraday_slope'] - macro_idx['spx_intraday_slope']), 6)
                        except Exception as exc_ih:
                            errors['index_historicals'] = type(exc_ih).__name__ + ': ' + str(exc_ih)[:100]
                    # Proxy fallback via discovery.db:bars + live account quotes or session open anchor when index historicals unavailable
                    acct_q_map = ((self.ledger.get('account') or {}).get('quotes') or {}) if hasattr(self.ledger, 'get') else {}
                    proxy_etf_map = {'SPX': 'SPY', 'NDX': 'QQQ', 'VIX': 'VIXY'}
                    for idx_sym, etf_sym in proxy_etf_map.items():
                        chg_key = idx_sym.lower() + '_change'
                        lvl_key = idx_sym.lower() + '_level'
                        if idx_sym in explicit_prev_found or lvl_key not in macro_idx:
                            continue
                        cur_lvl = finite(macro_idx.get(lvl_key))
                        anch_v = finite(anchor_lvls.get(idx_sym))
                        if cur_lvl and anch_v and anch_v > 0 and abs(cur_lvl - anch_v) > 1e-9:
                            macro_idx[chg_key] = round(float((cur_lvl - anch_v) / anch_v), 6)
                            continue
                        try:
                            p_hist = self.store.history(etf_sym)
                            q_etf = acct_q_map.get(etf_sym) if isinstance(acct_q_map, dict) else None
                            etf_live = finite((q_etf or {}).get('last') or (q_etf or {}).get('bid'))
                            etf_prev = finite(p_hist[-1].get('close')) if p_hist else None
                            if etf_live and etf_prev and etf_prev > 0:
                                macro_idx[chg_key] = round(float((etf_live - etf_prev) / etf_prev), 6)
                        except Exception:
                            pass
                    if anchor_lvls != (open_anchors.get('levels') or {}):
                        self.store.set('index_open_anchors', {'date': today_et_s, 'levels': anchor_lvls})
                    if len(macro_idx) > 1:
                        self.store.set('macro_indices', macro_idx)
                        self.ledger.set('macro_indices', macro_idx)
            except Exception as exc:
                errors['macro_indices'] = type(exc).__name__ + ': ' + str(exc)[:100]

        earnings_imminent_candidates = []
        try:
            raw_ec_schema = b_schemas.get('get_earnings_calendar')
            ec_schema_props = (
                ((raw_ec_schema.get('inputSchema') or {}).get('properties') or {})
                if isinstance(raw_ec_schema, dict)
                else {}
            )
            ec_args = {'days': 14}
            if (not ec_schema_props) or ('filter' in ec_schema_props):
                ec_args['filter'] = 'high_market_cap'
            earnings=self.broker.call('get_earnings_calendar', ec_args).get('results',[]) or []
            earn_sym_items = []
            earn_cat_items = []
            earn_exp_iso = (datetime.now(timezone.utc)+timedelta(hours=24)).isoformat()
            today_ny_earn = datetime.now(ZoneInfo('America/New_York')).date()
            for event in earnings:
                if not event or not event.get('symbol'):continue
                symbol=event['symbol'];co_name=_lookup_name(symbol,event)
                if is_non_equity_instrument(co_name,symbol):continue
                earn_sym_items.append({'symbol':symbol,'source':'earnings_calendar','name':co_name})
                earn_cat_items.append({
                    'symbol':symbol,'kind':'earnings_calendar','direction':0.,'score':.5,
                    'payload':{'source':'robinhood','event':event},'expires_at':earn_exp_iso,
                    'key':'earnings:'+symbol,
                })
                rep_obj = event.get('report') if isinstance(event.get('report'), dict) else {}
                rep_dt_str = str(rep_obj.get('date') or event.get('report_date') or event.get('date') or '')[:10]
                if rep_dt_str:
                    try:
                        days_away = (datetime.fromisoformat(rep_dt_str).date() - today_ny_earn).days
                        if -3 <= days_away <= 7:
                            earnings_imminent_candidates.append(symbol)
                    except Exception:
                        pass
            if earn_sym_items:
                for b_start in range(0, len(earn_sym_items), 200):
                    self.store.add_symbols_batch(earn_sym_items[b_start:b_start + 200])
            if earn_cat_items:
                self.store.catalysts_batch(earn_cat_items, chunk_size=200)
        except Exception as exc:errors['earnings']=type(exc).__name__+': '+str(exc)[:100]

        # Earnings Surprise (PEAD) & Binary IV-Crush Shield via get_earnings_results
        if 'get_earnings_results' in b_schemas:
            earnings_risk_map = dict(self.ledger.get('earnings_risk_map') or {})
            today_d = datetime.now(ZoneInfo('America/New_York')).date()
            now_earn_utc = datetime.now(timezone.utc)
            # Prune stale entries older than 7 days
            earnings_risk_map = {
                k: v for k, v in earnings_risk_map.items()
                if isinstance(v, dict) and str(v.get('updated_at') or '') >= (now_earn_utc - timedelta(days=7)).isoformat()
            }
            _NON_EARNINGS_ETFS = {
                'SPY', 'QQQ', 'IWM', 'SMH', 'XLF', 'XLE', 'XLK', 'TLT', 'IEF', 'SHY', 'BND', 'AGG', 'TMF',
                'GLD', 'SLV', 'IBIT', 'XBI', 'KRE', 'ARKK', 'EEM', 'EWZ', 'FXI', 'GDX', 'XLU', 'XLP', 'XLI',
                'XLV', 'XLY', 'XOP', 'USO', 'UNG', 'HYG', 'LQD', 'KWEB', 'URA', 'JETS', 'TAN',
                'UUP', 'EFA', 'VIXY', 'TQQQ', 'UPRO', 'QLD', 'SSO', 'SOXL',
            }
            acct_earn = self.ledger.get('account', {}) or {}
            held_eq_syms_e = [
                str(s).upper()
                for s in (acct_earn.get('positions') or {}).keys()
                if s and str(s).upper() not in _NON_EARNINGS_ETFS
            ]
            held_opt_raw_e = acct_earn.get('option_positions') or {}
            held_opt_syms_e = [
                str(op.get('symbol')).upper()
                for op in (held_opt_raw_e.values() if isinstance(held_opt_raw_e, dict) else held_opt_raw_e)
                if isinstance(op, dict) and op.get('symbol') and float(op.get('quantity') or 0.0) > 0
            ]
            held_all_e = [s for s in dict.fromkeys(held_opt_syms_e + held_eq_syms_e) if s not in _NON_EARNINGS_ETFS]
            opt_health_e = self.ledger.get('options_health', {}) or self.store.get('options_health', {}) or {}
            dyn_equities_e = [
                str(s).upper()
                for s in (opt_health_e.get('dynamic_discovery_symbols') or [])
                if s and str(s).upper() not in _NON_EARNINGS_ETFS
            ]
            opt_core_equities = [
                str(s).upper()
                for s in dict.fromkeys(held_all_e + list(self.control.get('options_core_universe') or []))
                if s and str(s).upper() not in _NON_EARNINGS_ETFS
            ]
            ctrl_equities = [
                str(s).upper()
                for s in (self.control.get('symbols') or [])
                if s and str(s).upper() not in _NON_EARNINGS_ETFS
            ]
            def _needs_earn_refresh(sym_e: str, max_age_hrs: float) -> bool:
                c_er = earnings_risk_map.get(sym_e)
                if not isinstance(c_er, dict) or not c_er.get('updated_at'):
                    return True
                if 'earnings_date' not in c_er or 'days_to_earnings' not in c_er:
                    return True
                try:
                    return (now_earn_utc - parse_timestamp(str(c_er['updated_at']))).total_seconds() >= max_age_hrs * 3600.0
                except Exception:
                    return True

            held_stale = [s for s in held_all_e if _needs_earn_refresh(s, 12.0)]
            opt_core_missing_or_stale = [s for s in opt_core_equities if _needs_earn_refresh(s, 18.0)]
            dyn_missing_or_stale = [s for s in dyn_equities_e if _needs_earn_refresh(s, 18.0)]
            opt_core_set_e = set(opt_core_equities) | set(ctrl_equities)
            dyn_set_e = set(dyn_equities_e)
            uncached_ctrl = [s for s in ctrl_equities if s not in earnings_risk_map][:4]
            imminent_clean = [str(s).upper() for s in earnings_imminent_candidates if s and str(s).upper() not in _NON_EARNINGS_ETFS]
            imminent_tracked = [s for s in imminent_clean if s in opt_core_set_e or s in dyn_set_e]
            imminent_tracked_set = set(imminent_tracked)
            imminent_other = [s for s in imminent_clean if s not in imminent_tracked_set]
            # Put held + imminent core/watchlist + options_core_universe + dynamic strictly ahead of general calendar names
            prio_earn = (
                held_stale
                + imminent_tracked
                + opt_core_missing_or_stale
                + dyn_missing_or_stale
                + imminent_other
                + uncached_ctrl
            )
            max_earn_checks = int(self.cfg.get('earnings_refresh_batch_cap', 15) or 15)
            checked_earn = 0
            for e_sym in list(dict.fromkeys(prio_earn)):
                if checked_earn >= max_earn_checks:
                    break
                cached_er = earnings_risk_map.get(e_sym)
                if (
                    isinstance(cached_er, dict)
                    and cached_er.get('updated_at')
                    and 'earnings_date' in cached_er
                    and 'days_to_earnings' in cached_er
                ):
                    try:
                        if (now_earn_utc - parse_timestamp(cached_er['updated_at'])).total_seconds() < 6 * 3600:
                            continue
                    except Exception:
                        pass
                try:
                    er_res = self.broker.call('get_earnings_results', {'symbol': e_sym})
                    checked_earn += 1
                    quarters = (er_res.get('results') or er_res.get('earnings') or er_res.get('quarters') or []) if isinstance(er_res, dict) else []
                    imminent_binary = False
                    latest_sue = 0.0
                    latest_rep_date = ''
                    nearest_upcoming_date = ''
                    min_upcoming_days = None
                    for q_row in quarters:
                        if not isinstance(q_row, dict):
                            continue
                        rep_info = q_row.get('report') if isinstance(q_row.get('report'), dict) else q_row
                        r_date_s = str(rep_info.get('date') or q_row.get('report_date') or '')[:10]
                        timing_s = str(rep_info.get('timing') or q_row.get('timing') or '').lower()
                        eps_info = q_row.get('eps') if isinstance(q_row.get('eps'), dict) else q_row
                        act_eps = finite(eps_info.get('actual') if 'actual' in eps_info else q_row.get('actual_eps'))
                        est_eps = finite(eps_info.get('estimate') if 'estimate' in eps_info else q_row.get('estimated_eps'))
                        if not r_date_s:
                            continue
                        r_dt = datetime.fromisoformat(r_date_s).date()
                        d_diff = (r_dt - today_d).days
                        if act_eps is None and d_diff >= 0:
                            if min_upcoming_days is None or d_diff < min_upcoming_days:
                                min_upcoming_days = int(d_diff)
                                nearest_upcoming_date = r_date_s
                            if 0 <= d_diff <= 1:
                                imminent_binary = True
                        elif act_eps is not None and est_eps is not None and -4 <= d_diff <= 0:
                            sue = (act_eps - est_eps) / (abs(est_eps) + 0.05)
                            if r_date_s >= latest_rep_date:
                                latest_rep_date = r_date_s
                                latest_sue = round(max(-3.0, min(3.0, sue)), 4)
                    earnings_risk_map[e_sym] = {
                        'binary_earnings_imminent': imminent_binary,
                        'post_earnings_sue': latest_sue,
                        'latest_report_date': latest_rep_date,
                        'earnings_date': nearest_upcoming_date or latest_rep_date,
                        'days_to_earnings': min_upcoming_days,
                        'updated_at': utcnow(),
                    }
                    if abs(latest_sue) >= 0.15:
                        pead_dir = max(-1.0, min(1.0, latest_sue * 0.55))
                        pead_score = min(0.92, 0.55 + abs(latest_sue) * 0.15)
                        self.store.catalyst(
                            e_sym, 'earnings_pead', round(pead_dir, 4), round(pead_score, 4),
                            {'source': 'robinhood', 'sue': latest_sue, 'report_date': latest_rep_date},
                            (datetime.now(timezone.utc) + timedelta(hours=48)).isoformat(),
                            key=f"pead:{e_sym}:{latest_rep_date}"
                        )
                except Exception as exc:
                    errors['earnings_results_' + e_sym] = type(exc).__name__ + ': ' + str(exc)[:80]
            self.ledger.set('earnings_risk_map', earnings_risk_map)
        known={r['symbol'] for r in self.store.universe()}
        # Verify newly extracted news symbols with the broker instead of trusting text as instruments.
        unknown=sorted({x['symbol'] for x in self.store.active_catalysts()}-known)
        for symbol in unknown[:8]:
            try:
                data=self.broker.call('search',{'query':symbol,'asset_type':'instrument','limit':5})
                for row in data.get('results',[]) or []:
                    if row['symbol']==symbol and not is_non_equity_instrument(row.get('name',''),symbol):
                        self.store.add_symbol(symbol,'news_verified',row['name'] or _lookup_name(symbol,row),row['instrument_id'])
            except Exception as exc:errors['news_lookup_'+symbol]=type(exc).__name__
        universe=self.store.universe()
        priority=[r['symbol'] for r in self.store.active_catalysts() if r['kind']!='earnings_calendar']
        all_symbols=list(dict.fromkeys(options_core+priority+[r['symbol'] for r in universe]))
        batch_cap=int(self.cfg['history_batch_symbols'])
        from datetime import time as _dt_time
        from .calendar import is_nyse_holiday, get_nyse_early_close_time
        now_et = datetime.now(ZoneInfo('America/New_York'))
        d_et = now_et.date()
        ec_et = get_nyse_early_close_time(d_et)
        settle_bar_cutoff = _dt_time(ec_et.hour if ec_et else 16, 15)
        is_today_bar_settled = (d_et.weekday() < 5 and not is_nyse_holiday(d_et) and now_et.time() >= settle_bar_cutoff)
        max_settled_bar_date = d_et if is_today_bar_settled else (d_et - timedelta(days=1))
        stale_core=[]
        exp_iso = None
        now_ep_uw = datetime.now(timezone.utc).timestamp()
        raw_defer_map = self.store.get('stale_core_bar_defer', {}) or {}
        stale_defer_map = {
            str(k): v for k, v in raw_defer_map.items()
            if isinstance(v, dict) and float(v.get('until') or 0.0) > now_ep_uw
        } if isinstance(raw_defer_map, dict) else {}
        stale_check_syms = list(dict.fromkeys(['SPY', 'QQQ'] + list(options_core or [])))
        if stale_check_syms:
            exp_prev = d_et if is_today_bar_settled else (d_et - timedelta(days=1))
            while exp_prev.weekday()>=5 or is_nyse_holiday(exp_prev):
                exp_prev-=timedelta(days=1)
            exp_iso=exp_prev.isoformat()
            core_hist=self.store.histories_batch(stale_check_syms)
            for s in stale_check_syms:
                if core_hist.get(s) and str(core_hist[s][-1].get('as_of') or '')[:10] >= exp_iso:
                    stale_defer_map.pop(s, None)
                    continue
                d_ent = stale_defer_map.get(s)
                if isinstance(d_ent, dict) and str(d_ent.get('exp_iso') or '') == exp_iso and float(d_ent.get('until') or 0.0) > now_ep_uw:
                    continue
                stale_core.append(s)
        stale_core_set = set(stale_core)
        active_deferred_set = {
            s for s, d_ent in stale_defer_map.items()
            if isinstance(d_ent, dict) and str(d_ent.get('exp_iso') or '') == exp_iso and float(d_ent.get('until') or 0.0) > now_ep_uw
        } if exp_iso else set()
        rot_slots = max(0, batch_cap - len(stale_core))
        rot_pool = [s for s in all_symbols if s not in stale_core_set and s not in active_deferred_set]
        if not rot_pool:
            rot_pool = [s for s in all_symbols if s not in stale_core_set]
        rot_syms = self.rotation(rot_pool, rot_slots) if (rot_slots > 0 and rot_pool) else []
        selected = list(dict.fromkeys(stale_core + rot_syms))[:max(batch_cap, len(stale_core))]
        defer_ttl_s = float(self.cfg.get('stale_core_bar_defer_seconds', 1200.0) or 1200.0)
        start=(datetime.now(timezone.utc)-timedelta(days=400)).strftime('%Y-%m-%dT00:00:00Z')
        collected=0;enriched=0
        for offset in range(0,len(selected),10):
            batch=selected[offset:offset+10]
            try:
                data=self.broker.call('get_equity_historicals',{'symbols':batch,'interval':'day','bounds':'regular','start_time':start})
                bar_rows = []
                now_bar = utcnow()
                settled_hit_syms = set()
                for item in data.get('results',[]) or []:
                    it_sym = str(item.get('symbol') or '').upper()
                    had_unsettled_target = False
                    for bar in item.get('bars',[]) or []:
                        at=bar.get('begins_at') or bar.get('timestamp');close=finite(bar.get('close_price'));vol=finite(bar.get('volume'),0)
                        is_interp = bool(bar.get('interpolated'))
                        if at and exp_iso and str(at)[:10] >= exp_iso and (is_interp or not vol or vol <= 0):
                            had_unsettled_target = True
                        if not at or not close or close<=0 or vol<=0 or is_interp or parse_timestamp(at).date()>max_settled_bar_date:continue
                        o_px = finite(bar.get('open_price'), close)
                        h_px = finite(bar.get('high_price'), max(close, o_px))
                        l_px = finite(bar.get('low_price'), min(close, o_px))
                        bar_rows.append({
                            'symbol': item['symbol'],
                            'as_of': at,
                            'close': close,
                            'volume': vol,
                            'received_at': now_bar,
                            'open': o_px,
                            'high': h_px,
                            'low': l_px,
                        })
                        if exp_iso and str(at)[:10] >= exp_iso:
                            settled_hit_syms.add(it_sym)
                    if it_sym and exp_iso and it_sym in stale_core_set and it_sym not in settled_hit_syms:
                        # Defer symbols whose d_et/exp_iso bar is interpolated, vol<=0, or not yet published so rot_syms isn't starved
                        stale_defer_map[it_sym] = {'exp_iso': exp_iso, 'until': now_ep_uw + defer_ttl_s}
                    elif it_sym in settled_hit_syms:
                        stale_defer_map.pop(it_sym, None)
                if exp_iso:
                    for b_sym in batch:
                        b_u = str(b_sym or '').upper()
                        if b_u in stale_core_set and b_u not in settled_hit_syms and b_u not in stale_defer_map:
                            stale_defer_map[b_u] = {'exp_iso': exp_iso, 'until': now_ep_uw + defer_ttl_s}
                if bar_rows:
                    collected += self.store.upsert_bars(bar_rows)
                fundamentals=self.broker.call('get_equity_fundamentals',{'symbols':batch}).get('results',[]) or []
                fund_batch = []
                now_fund = utcnow()
                for row in fundamentals:
                    if row and row.get('symbol'):
                        fund_batch.append({
                            'symbol': row['symbol'],
                            'source': 'fundamentals',
                            'name': _lookup_name(row['symbol'], row),
                            'payload': {'fundamentals': row, 'fundamentals_at': now_fund},
                        })
                if fund_batch:
                    enriched += self.store.add_symbols_batch(fund_batch)
            except Exception as exc:errors['history_'+str(offset)]=type(exc).__name__+': '+str(exc)[:100]
        if stale_defer_map != (raw_defer_map if isinstance(raw_defer_map, dict) else {}):
            try:
                self.store.set('stale_core_bar_defer', stale_defer_map)
            except Exception:
                pass
        # Analyst Consensus Price Targets & Buy/Hold/Sell Dispersion (get_equity_analyst_ratings, max 75 per call)
        analyst_map = dict(self.ledger.get('analyst_consensus_map') or {})
        analyst_query_syms = list(dict.fromkeys([s for s in self.control['symbols'] if s not in ('SPY', 'QQQ')] + selected))[:75]
        if 'get_equity_analyst_ratings' in b_schemas and analyst_query_syms:
            try:
                ar_res = self.broker.call('get_equity_analyst_ratings', {'symbols': analyst_query_syms})
                ar_rows = (ar_res.get('results') or ar_res.get('ratings') or []) if isinstance(ar_res, dict) else []
                ar_sym_batch = []
                for ar in ar_rows:
                    if not isinstance(ar, dict) or not ar.get('symbol'):
                        continue
                    if 'ratings' in ar and ar.get('ratings') is None:
                        continue
                    a_sym = str(ar['symbol']).upper()
                    summary = (
                        ar.get('ratings') if isinstance(ar.get('ratings'), dict)
                        else (ar.get('summary') if isinstance(ar.get('summary'), dict) else ar)
                    )
                    num_buy = finite(summary.get('num_buy_ratings') if 'num_buy_ratings' in summary else ar.get('buy'), 0.0) or 0.0
                    num_hold = finite(summary.get('num_hold_ratings') if 'num_hold_ratings' in summary else ar.get('hold'), 0.0) or 0.0
                    num_sell = finite(summary.get('num_sell_ratings') if 'num_sell_ratings' in summary else ar.get('sell'), 0.0) or 0.0
                    tot_r = num_buy + num_hold + num_sell
                    buy_ratio = (num_buy / tot_r) if tot_r > 0 else None
                    targets = (
                        ar.get('price_targets') if isinstance(ar.get('price_targets'), dict)
                        else summary
                    )
                    mean_tgt = finite(
                        targets.get('mean_price_target')
                        or targets.get('average')
                        or targets.get('mean_target')
                        or targets.get('price_target')
                    )
                    high_tgt = finite(
                        targets.get('high_price_target')
                        or targets.get('high')
                        or targets.get('high_target')
                    )
                    low_tgt = finite(
                        targets.get('low_price_target')
                        or targets.get('low')
                        or targets.get('low_target')
                    )
                    if tot_r <= 0 and mean_tgt is None:
                        continue
                    rec_a = {
                        'buy_ratio': round(float(buy_ratio), 4) if buy_ratio is not None else None,
                        'total_ratings': int(tot_r),
                        'mean_target': round(float(mean_tgt), 2) if mean_tgt and mean_tgt > 0 else None,
                        'high_target': round(float(high_tgt), 2) if high_tgt and high_tgt > 0 else None,
                        'low_target': round(float(low_tgt), 2) if low_tgt and low_tgt > 0 else None,
                        'updated_at': utcnow(),
                    }
                    analyst_map[a_sym] = rec_a
                    ar_sym_batch.append({
                        'symbol': a_sym,
                        'source': 'analyst_ratings',
                        'name': _lookup_name(a_sym),
                        'payload': {'analyst_ratings': rec_a},
                    })
                if ar_sym_batch:
                    self.store.add_symbols_batch(ar_sym_batch)
                # Remove legacy empty coverage entries if any existed before ratings unwrap
                analyst_map = {
                    k: v for k, v in analyst_map.items()
                    if isinstance(v, dict) and (int(v.get('total_ratings') or 0) > 0 or v.get('mean_target') is not None)
                }
                if analyst_map:
                    self.ledger.set('analyst_consensus_map', analyst_map)
            except Exception as exc:
                errors['analyst_ratings'] = type(exc).__name__ + ': ' + str(exc)[:100]
        catalysts={}
        for row in self.store.active_catalysts():catalysts.setdefault(row['symbol'],[]).append(row)
        ranked=[]
        universe_rows = self.store.universe()
        hist_map = self.store.histories_batch([r['symbol'] for r in universe_rows])
        now_rep_dt = datetime.now(timezone.utc)
        now_rep = now_rep_dt.isoformat()
        try:
            from .calendar import market_session as _market_session
            is_rth_now = (_market_session(now_rep_dt, include_extended=True).get('market_hours') == 'regular_hours')
        except Exception:
            is_rth_now = False
        provenance_screens_ok = not any(k in errors for k in SCANNER_PROVENANCE_TAGS)
        research_items = []
        core_or_held = set(self.control.get('symbols', [])) | options_core_set | set((self.ledger.get('account', {}) or {}).get('positions', {}))
        for row in universe_rows:
            symbol=row['symbol'];sym_u=str(symbol).upper().strip()
            hist_bars=hist_map.get(symbol, []);features=empirical_features(hist_bars)
            raw_scan=row['payload'].get('scanner',{}) or {}
            scanner_at=row['payload'].get('scanner_at')
            hit_live_this_cycle=(sym_u in live_scanners_by_sym)
            scanner_fresh=hit_live_this_cycle or is_scanner_snapshot_fresh(scanner_at, now=now_rep_dt, is_rth=is_rth_now)
            scan=raw_scan if scanner_fresh else sanitize_stale_scanner(raw_scan)
            events=catalysts.get(symbol,[])
            fundamentals=row['payload'].get('fundamentals')
            ar_info = row['payload'].get('analyst_ratings') or analyst_map.get(symbol) or {}
            if isinstance(ar_info, dict) and hist_bars:
                last_c = float(hist_bars[-1]['close'])
                m_tgt = finite(ar_info.get('mean_target'))
                if last_c > 0 and m_tgt and m_tgt > 0:
                    up_pct = round((m_tgt - last_c) / last_c, 4)
                    ar_info = {**ar_info, 'target_upside_pct': up_pct}
                    if symbol in analyst_map and isinstance(analyst_map[symbol], dict):
                        analyst_map[symbol]['target_upside_pct'] = up_pct
            score, liq_ok, penalty_reasons = score_universe_candidate(
                symbol,
                scan=scan,
                features=features,
                events=events,
                hist_bars=hist_bars,
                fundamentals=fundamentals,
                ar_info=ar_info,
            )
            if symbol in core_or_held:
                liq_ok = True
            has_liq_opt = 1 if (symbol in options_core_set or row.get('payload', {}).get('has_liquid_options') == 1) else 0
            if hit_live_this_cycle:
                live_sc_tags = list(live_scanners_by_sym[sym_u])
            elif provenance_screens_ok:
                live_sc_tags = []
            else:
                ls_at = row.get('payload', {}).get('live_scanners_at') or scanner_at
                if is_scanner_snapshot_fresh(ls_at, now=now_rep_dt, is_rth=is_rth_now):
                    live_sc_tags = list(row.get('payload', {}).get('live_scanners') or [])
                else:
                    live_sc_tags = []
            report={'symbol':symbol,'name':row['name'],'sources':row['sources'],'observed_at':now_rep,
                    'discovery_score':score,'liquidity_qualified':liq_ok,'quality_penalties':penalty_reasons,
                    'has_liquid_options': has_liq_opt,
                    'score_is_probability':False,'features':features,
                    'scanner':scan,'scanner_at':scanner_at,'scanner_stale':(not scanner_fresh),
                    'fundamentals':fundamentals,
                    'analyst_ratings':ar_info if ar_info else None,
                    'catalysts':[{'kind':e['kind'],'direction':e['direction'],'evidence':e['payload']} for e in events[:10]],
                    'status':'research_candidate','execution_eligible':False}
            enrich_discovery_candidate(
                report,
                live_scanners=live_sc_tags,
                hist_bars=hist_bars,
                options_core_set=options_core_set,
                now=now_rep_dt,
                is_rth=is_rth_now,
            )
            research_items.append((symbol, report, now_rep))
            ranked.append(report)
        if research_items:
            self.store.research_batch('equity_research', research_items, updated_at=now_rep)
        if analyst_map:
            self.ledger.set('analyst_consensus_map', analyst_map)
        ranked.sort(key=lambda r:r['discovery_score'],reverse=True)
        qualified_ranked=[r for r in ranked if r.get('liquidity_qualified', True)]
        top=(qualified_ranked if qualified_ranked else ranked)[:self.cfg['max_ranked_symbols']]
        balanced_candidates = select_balanced_discovery_candidates(
            qualified_ranked if qualified_ranked else ranked,
            limit=36,
        )
        bull_cnt = sum(1 for c in balanced_candidates if c.get('direction_bias') == 'bullish')
        bear_cnt = sum(1 for c in balanced_candidates if c.get('direction_bias') == 'bearish')
        opt_hint_cnt = sum(1 for c in balanced_candidates if c.get('optionable_hint'))
        unusual_opt_cnt = sum(1 for c in balanced_candidates if c.get('unusual_options'))
        self.ledger.set('discovery_universe',{'observed_at':utcnow(),'symbols':[r['symbol'] for r in top],
                                          'coverage':coverage,'execution_eligible':False})
        self.ledger.set('discovery_candidates',{
            'observed_at':utcnow(),
            'candidates':balanced_candidates,
            'bullish_count':bull_cnt,
            'bearish_count':bear_cnt,
            'optionable_count':opt_hint_cnt,
            'unusual_options_count':unusual_opt_cnt,
            'execution_eligible':False,
        })
        return self.health(status='partial' if errors else 'healthy',universe_symbols=len(universe),
            researched_symbols=sum(r['features'] is not None for r in ranked),historical_bars_upserted=collected,
            fundamentals_refreshed=enriched,screens=coverage,errors=errors,top_symbols=[r['symbol'] for r in top[:15]],
            optionable_candidates=opt_hint_cnt,unusual_options_candidates=unusual_opt_cnt,
            bullish_candidates=bull_cnt,bearish_candidates=bear_cnt,
            scope='Broker-wide liquid-stock screens, earnings and verified news symbols; server caps reported explicitly')
