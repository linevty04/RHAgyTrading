"""Independent observed-data worker; research cannot delay protection."""
import json
import logging
import math
import os
import statistics
import time
from datetime import datetime,timezone,timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
from .broker import Broker
from .ledger import Ledger
from .locking import exclusive
from .research import (
    DataStore,
    EXECUTION_MARK_CONVENTION,
    compare_models_locked_oos,
    compute_dataset_digest,
    compute_universe_hash,
    compute_window_ohlcv_sha256,
    evaluate_walk_forward,
    extract_10factor_features,
    train_baseline,
)
from .types import parse_timestamp, utcnow

class ResearchService:
    def __init__(self,root,broker=None):
        self.root=Path(root)
        self.cfg=json.loads((self.root/'trading_control/config.json').read_text())
        self.ledger=Ledger(self.root/'database/control.db')
        self.store=DataStore(self.root/'database/observed')
        self._broker=broker

    def _should_skip_rth_historical_pull(self, core_syms, watermark, now_dt=None):
        """Returns (skip, settled_date_iso, next_pull_after_et) when all core watermarks
        are already >= the latest settled NYSE session date (covering both RTH pre-16:20 ET
        and evenings/weekends/holidays after the latest trading bar has settled)."""
        from datetime import time as _dt_time
        from .calendar import is_nyse_holiday, get_nyse_early_close_time
        now_utc = (now_dt or datetime.now(timezone.utc)).astimezone(timezone.utc)
        now_et = now_utc.astimezone(ZoneInfo('America/New_York'))
        et_today = now_et.date()
        ec_et = get_nyse_early_close_time(et_today)
        if ec_et is not None:
            settle_cutoff_et = (datetime.combine(et_today, ec_et) + timedelta(minutes=20)).time()
        else:
            settle_cutoff_et = _dt_time(16, 20)
        is_trading_day = (et_today.weekday() < 5 and not is_nyse_holiday(et_today))
        is_today_settled = bool(is_trading_day and now_et.time() >= settle_cutoff_et)
        if is_today_settled:
            latest_settled = et_today
        else:
            latest_settled = et_today - timedelta(days=1)
            while latest_settled.weekday() >= 5 or is_nyse_holiday(latest_settled):
                latest_settled -= timedelta(days=1)
        settled_iso = latest_settled.isoformat()
        if not core_syms:
            return False, settled_iso, settle_cutoff_et.strftime('%H:%M')
        wm = watermark if isinstance(watermark, dict) else {}
        all_core_current = all(str(wm.get(s) or '')[:10] >= settled_iso for s in core_syms)
        existing_feats = self.ledger.get('momentum_features')
        cand_exists = (self.root / 'database/research/baseline_candidate.json').exists()
        if all_core_current and isinstance(existing_feats, dict) and existing_feats and cand_exists:
            return True, settled_iso, settle_cutoff_et.strftime('%H:%M')
        return False, settled_iso, settle_cutoff_et.strftime('%H:%M')

    def cycle(self, now=None):
        from bisect import bisect_right
        self.cfg=json.loads((self.root/'trading_control/config.json').read_text(encoding='utf-8-sig'))
        if self._broker is None:
            shared_rps=float((self.cfg.get('broker') or {}).get('requests_per_second') or self.cfg.get('requests_per_second') or 3.0)
            b=Broker(self.root/'rh_credentials.json',allow_writes=False,requests_per_second=1,shared_requests_per_second=shared_rps)
            b.initialize()
            self._broker=b
        broker=self._broker
        # Broker-calculated account P&L stays separate from paper strategy outcomes.
        rpnl_tool='get_realized_pnl' if 'get_realized_pnl' in broker.schemas else ('get_realized_profit_loss' if 'get_realized_profit_loss' in broker.schemas else None)
        if rpnl_tool:
            pnl=broker.call(rpnl_tool,{'account_number':self.cfg['account_number'],'span':'month'})
            pnl_all=None
            try:
                pnl_all=broker.call(rpnl_tool,{'account_number':self.cfg['account_number'],'span':'all'})
            except Exception:
                pnl_all=None
            self.ledger.set('broker_realized_pnl',{'at':utcnow(),'span':'month','broker_response':pnl,
                            'broker_response_all':pnl_all,
                            'attribution':'Account level; includes inherited holdings, not a strategy return'})
            if pnl_all is not None:
                self.ledger.set('broker_realized_pnl_all',{'at':utcnow(),'span':'all','broker_response':pnl_all,
                                'attribution':'Account level; includes inherited holdings, not a strategy return'})
        discovery_snapshot=self.ledger.get('discovery_universe',{})
        from .types import age_seconds
        discovery=discovery_snapshot.get('symbols',[])[:64] if 0<=age_seconds(discovery_snapshot.get('observed_at','2000-01-01T00:00:00+00:00'))<=86400 else []
        core_syms=set(self.cfg.get('symbols',[]))|set(self.cfg.get('options_core_universe',[]))|set(self.ledger.get('account',{}).get('positions',{}))
        if bool(self.cfg.get('hmm_regime_forecast_enabled', True)) and len(self.cfg.get('symbols', [])) >= 6:
            try:
                from .downtime_regime_and_iv import DEFAULT_HMM_MACRO_BASKET
                core_syms |= set(DEFAULT_HMM_MACRO_BASKET)
            except Exception:
                pass
        symbols=sorted(core_syms|set(discovery))
        decision_universe_hash=compute_universe_hash(symbols)
        core_universe_hash=compute_universe_hash(sorted(core_syms))
        self.ledger.set('decision_universe_snapshot',{
            'observed_at':utcnow(),
            'symbols':symbols,
            'core_symbols':sorted(core_syms),
            'discovery_symbols':sorted(set(discovery)),
            'decision_universe_hash':decision_universe_hash,
            'core_universe_hash':core_universe_hash,
        })
        watermark=self.ledger.get('bar_watermarks',{})
        prior_bar_fps=self.ledger.get('bar_ohlcv_fingerprints',{})
        if not isinstance(prior_bar_fps, dict):
            prior_bar_fps={}
        # Also seed prior OHLCV map from discovery.db:bars when present so pre-watermark edits are always detected
        disc_prior_ohlcv={}
        try:
            from .discovery_store import DiscoveryStore
            disc_db_pre=self.root/'database/discovery.db'
            if disc_db_pre.exists() and symbols:
                dstore_pre=DiscoveryStore(disc_db_pre, readonly=True)
                with dstore_pre.connect() as c_pre:
                    for idx_p in range(0, len(symbols), 300):
                        chunk_p=symbols[idx_p:idx_p+300]
                        ph_p=','.join('?' for _ in chunk_p)
                        for r_p in c_pre.execute(
                            f'SELECT symbol,as_of,open,high,low,close,volume FROM bars WHERE symbol IN ({ph_p})',
                            tuple(chunk_p),
                        ).fetchall():
                            disc_prior_ohlcv[(r_p['symbol'], r_p['as_of'])]=[
                                r_p['open'], r_p['high'], r_p['low'], r_p['close'], r_p['volume']
                            ]
        except Exception:
            disc_prior_ohlcv={}
        skip_rth, settled_iso, next_after_et = self._should_skip_rth_historical_pull(core_syms, watermark, now_dt=now)
        if skip_rth:
            try:
                from .option_sim_tracker import backfill_option_sim_anchors
                backfill_option_sim_anchors(
                    self.root / 'database/trading_memory.db',
                    control_db_path=self.root / 'database/control.db',
                    discovery_db_path=self.root / 'database/discovery.db',
                    ledger=self.ledger,
                )
            except Exception:
                logging.debug('Option simulation anchor backfill/calibration skipped', exc_info=True)
            try:
                from .equity_sim_tracker import backfill_equity_sim_anchors
                backfill_equity_sim_anchors(
                    self.root / 'database/trading_memory.db',
                    control_db_path=self.root / 'database/control.db',
                    discovery_db_path=self.root / 'database/discovery.db',
                    ledger=self.ledger,
                )
            except Exception:
                logging.debug('Equity simulation anchor backfill/calibration skipped', exc_info=True)
            existing_feats = self.ledger.get('momentum_features') or {}
            cand_doc = self.ledger.get('research_candidate') or {}
            status = {
                'at': utcnow(),
                'new_bars': 0,
                'labeled_samples': 0,
                'status': 'rth_watermark_current',
                'skipped_rth_historical_pull': True,
                'watermark_settled_date': settled_iso,
                'next_pull_after_et': next_after_et,
                'worker_can_place_orders': False,
                'registered_model_status': cand_doc.get('status', 'pilot'),
                'candidate_version': cand_doc.get('active_version') or cand_doc.get('version', ''),
                'symbols_with_features': len(existing_feats) if isinstance(existing_feats, dict) else 0,
                'discovered_symbols_included': len(set(discovery) - set(self.cfg.get('symbols', []))),
            }
            self.ledger.set('research_health', status)
            self.write_health(status)
            return status
        records=[];training=[];training_10d=[];current_features={};clean_by_sym={}
        from datetime import time as _dt_time
        from .calendar import is_nyse_holiday, get_nyse_early_close_time
        now_utc_ref=(now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        now_et_ref=now_utc_ref.astimezone(ZoneInfo('America/New_York'))
        et_today=now_et_ref.date()
        ec_et_ref=get_nyse_early_close_time(et_today)
        if ec_et_ref is not None:
            settle_cutoff_et=(datetime.combine(et_today, ec_et_ref) + timedelta(minutes=20)).time()
        else:
            settle_cutoff_et=_dt_time(16, 20)
        is_today_bar_settled=(
            et_today.weekday() < 5
            and not is_nyse_holiday(et_today)
            and now_et_ref.time() >= settle_cutoff_et
        )
        if is_today_bar_settled:
            max_settled_date = et_today
        else:
            max_settled_date = et_today - timedelta(days=1)
            while max_settled_date.weekday() >= 5 or is_nyse_holiday(max_settled_date):
                max_settled_date -= timedelta(days=1)
        # Anchor 730-day lookback deterministically to max_settled_date (ET) to prevent UTC-midnight row shrinkage
        start = (
            datetime(max_settled_date.year, max_settled_date.month, max_settled_date.day, 0, 0, tzinfo=timezone.utc)
            - timedelta(days=730)
        ).strftime('%Y-%m-%dT00:00:00Z')
        revision_count=0
        for offset in range(0,len(symbols),10):
            data=broker.call('get_equity_historicals',{'symbols':symbols[offset:offset+10],
                'interval':'day','bounds':'regular','start_time':start})
            if not isinstance(data.get('results'), list):
                raise ValueError('Historical payload missing results')
            for item in data.get('results') or []:
                symbol=item['symbol'];bars=item.get('bars') or [];clean=[]
                sym_prior_fp=prior_bar_fps.get(symbol) if isinstance(prior_bar_fps.get(symbol), dict) else {}
                new_sym_fp=dict(sym_prior_fp)
                for bar in bars:
                    timestamp=bar.get('begins_at') or bar.get('timestamp')
                    try:
                        c_px_raw=float(bar.get('close_price',0) or 0)
                        vol_raw=float(bar.get('volume',0) or 0)
                    except (TypeError, ValueError):
                        continue
                    if not timestamp or c_px_raw<=0 or vol_raw<=0 or bool(bar.get('interpolated')):continue
                    dt=parse_timestamp(timestamp)
                    if dt.date()>max_settled_date:continue
                    c_px=c_px_raw
                    o_px=float(bar.get('open_price') or c_px)
                    h_px=float(bar.get('high_price') or max(c_px, o_px))
                    l_px=float(bar.get('low_price') or min(c_px, o_px))
                    cur_vec=[round(o_px,6),round(h_px,6),round(l_px,6),round(c_px,6),round(vol_raw,4)]
                    row={'symbol':symbol,'as_of':timestamp,'received_at':utcnow(),'source':'robinhood',
                         'synthetic':False,'open':o_px,'high':h_px,'low':l_px,'close':c_px,'volume':vol_raw}
                    clean.append(row)
                    if timestamp>watermark.get(symbol,''):
                        records.append(row)
                    else:
                        # R4: Detect and archive pre-watermark bar revisions whenever ANY OHLCV field changed!
                        prev_vec=sym_prior_fp.get(timestamp)
                        if prev_vec is None:
                            prev_vec=disc_prior_ohlcv.get((symbol, timestamp))
                        if prev_vec is not None:
                            changed_rev=False
                            for old_v, new_v in zip(prev_vec, cur_vec):
                                if old_v is None or abs(float(old_v) - float(new_v)) > 1e-6:
                                    changed_rev=True
                                    break
                            if changed_rev:
                                rev_row={**row, 'is_revision': True, 'prior_ohlcv': list(prev_vec)}
                                records.append(rev_row)
                                revision_count+=1
                    new_sym_fp[timestamp]=cur_vec
                prior_bar_fps[symbol]=new_sym_fp
                clean.sort(key=lambda r:r['as_of'])
                if clean:
                    watermark[symbol]=clean[-1]['as_of']
                    clean_by_sym[symbol]=clean
        # Post-close fallback: Robinhood's `interval='day'` feed frequently serves `interpolated=True, volume=0`
        # for most tickers for hours after 16:20 ET even though `interval='5minute', bounds='regular'` already
        # carries all 78 settled RTH candles. Aggregate complete settled RTH 5m bars into the daily bar so
        # `hmm_regime_forecast`, `momentum_features`, `daily_5d` CI grading, and battle plans never lag by 1 session.
        if is_today_bar_settled:
            settled_day_iso = max_settled_date.isoformat()
            settled_as_of = f'{settled_day_iso}T00:00:00Z'
            missing_settled = [
                s_m for s_m in symbols
                if str(watermark.get(s_m) or '')[:10] < settled_day_iso
            ]
            if missing_settled:
                min_rth_bars = 30 if ec_et_ref is not None else 60
                min_last_et = _dt_time(12, 45) if ec_et_ref is not None else _dt_time(15, 45)
                ny_tz_5m = ZoneInfo('America/New_York')
                for off_5m in range(0, len(missing_settled), 10):
                    chunk_5m = missing_settled[off_5m:off_5m+10]
                    try:
                        data_5m = broker.call('get_equity_historicals', {
                            'symbols': chunk_5m,
                            'interval': '5minute',
                            'bounds': 'regular',
                            'start_time': settled_as_of,
                        })
                    except Exception:
                        break
                    if not isinstance(data_5m, dict) or not isinstance(data_5m.get('results'), list):
                        continue
                    for item_5m in data_5m.get('results') or []:
                        sym_5m = item_5m.get('symbol')
                        if not sym_5m:
                            continue
                        rth_5m = []
                        for b5 in (item_5m.get('bars') or []):
                            ts5 = b5.get('begins_at') or b5.get('timestamp')
                            try:
                                c5 = float(b5.get('close_price', 0) or 0)
                                v5 = float(b5.get('volume', 0) or 0)
                            except (TypeError, ValueError):
                                continue
                            if not ts5 or c5 <= 0 or v5 <= 0 or bool(b5.get('interpolated')):
                                continue
                            dt5_et = parse_timestamp(ts5).astimezone(ny_tz_5m)
                            if dt5_et.date() != max_settled_date:
                                continue
                            o5 = float(b5.get('open_price') or c5)
                            h5 = float(b5.get('high_price') or max(c5, o5))
                            l5 = float(b5.get('low_price') or min(c5, o5))
                            rth_5m.append((dt5_et, o5, h5, l5, c5, v5))
                        if len(rth_5m) < min_rth_bars:
                            continue
                        rth_5m.sort(key=lambda x: x[0])
                        if rth_5m[-1][0].time() < min_last_et:
                            continue
                        agg_o = rth_5m[0][1]
                        agg_h = max(x[2] for x in rth_5m)
                        agg_l = min(x[3] for x in rth_5m)
                        agg_c = rth_5m[-1][4]
                        agg_v = sum(x[5] for x in rth_5m)
                        if agg_c <= 0 or agg_v <= 0:
                            continue
                        agg_row = {
                            'symbol': sym_5m, 'as_of': settled_as_of, 'received_at': utcnow(),
                            'source': 'robinhood', 'bar_aggregation': '5m_rth_agg', 'synthetic': False,
                            'open': agg_o, 'high': agg_h, 'low': agg_l, 'close': agg_c, 'volume': agg_v,
                        }
                        cl_list = clean_by_sym.setdefault(sym_5m, [])
                        if not any(str(r.get('as_of') or '')[:10] == settled_day_iso for r in cl_list):
                            cl_list.append(agg_row)
                            cl_list.sort(key=lambda r: r['as_of'])
                            watermark[sym_5m] = cl_list[-1]['as_of']
                            records.append(agg_row)
                            sym_fp_m = prior_bar_fps.get(sym_5m) if isinstance(prior_bar_fps.get(sym_5m), dict) else {}
                            sym_fp_m[settled_as_of] = [round(agg_o, 6), round(agg_h, 6), round(agg_l, 6), round(agg_c, 6), round(agg_v, 4)]
                            prior_bar_fps[sym_5m] = sym_fp_m
        for symbol, clean in clean_by_sym.items():
                if len(clean)>=21:
                    prior=[r['close'] for r in clean[-21:]]
                    returns=[math.log(b/a) for a,b in zip(prior,prior[1:])]
                    current_features[symbol]={'observed_at':clean[-1]['as_of'],
                        'features':[prior[-1]/prior[-6]-1,prior[-1]/prior[0]-1,statistics.stdev(returns)]}
                for i in range(21,len(clean)-5):
                    win_bars=clean[i-20:i+1]
                    prior=[r['close'] for r in win_bars]
                    returns=[math.log(b/a) for a,b in zip(prior,prior[1:])]
                    gross=clean[i+5]['close']/clean[i]['close']-1
                    next_open_px=float(clean[i+1].get('open') or 0.0)
                    exit_next_open_px=(
                        float(clean[i+6].get('open') or 0.0)
                        if (i + 6 < len(clean) and float(clean[i+6].get('open') or 0.0) > 0.0)
                        else float(clean[i+5]['close'])
                    )
                    next_open_gross=(exit_next_open_px/next_open_px - 1.0) if (next_open_px > 0.0 and exit_next_open_px > 0.0) else None
                    training.append({
                        'symbol':symbol,'as_of':clean[i]['as_of'],'label_end':clean[i+5]['as_of'],
                        'label_matured':True,
                        'features':[prior[-1]/prior[-6]-1,prior[-1]/prior[0]-1,statistics.stdev(returns)],
                        'open':clean[i]['open'],'high':clean[i]['high'],'low':clean[i]['low'],
                        'close':clean[i]['close'],'volume':clean[i]['volume'],
                        'window_ohlcv_sha256':compute_window_ohlcv_sha256(win_bars),
                        'gross_return':gross,'net_return':gross-.002,
                        'next_open_gross_return':round(next_open_gross,8) if next_open_gross is not None else None,
                        'next_open_net_return':round(next_open_gross-.002,8) if next_open_gross is not None else None,
                        'execution_mark_convention':EXECUTION_MARK_CONVENTION,
                        'observed':True,'synthetic':False,
                    })
        # Compute SPY 10-day benchmark returns and date-wise cross-sectional momentum percentile ranks for 10-factor space
        spy_10d_map={}
        spy_clean=clean_by_sym.get('SPY') or clean_by_sym.get('QQQ') or []
        for idx_s in range(10, len(spy_clean)):
            if spy_clean[idx_s-10]['close'] > 0:
                spy_10d_map[spy_clean[idx_s]['as_of']] = spy_clean[idx_s]['close'] / spy_clean[idx_s-10]['close'] - 1.0
        # P1-10: Compute date-wise cross-sectional momentum percentile ranks strictly over stable core_syms
        # so 10-minute discovery_universe rotation never leaks drift into core_10d features.
        r20_by_date_core={}
        r20_by_date_all={}
        for sym_k, cl_rows in clean_by_sym.items():
            in_core = sym_k in core_syms
            for idx_r in range(20, len(cl_rows)):
                if cl_rows[idx_r-20]['close'] > 0:
                    r20_v = cl_rows[idx_r]['close'] / cl_rows[idx_r-20]['close'] - 1.0
                    as_k = cl_rows[idx_r]['as_of']
                    r20_by_date_all.setdefault(as_k, []).append(r20_v)
                    if in_core:
                        r20_by_date_core.setdefault(as_k, []).append(r20_v)
        for d_key in r20_by_date_core:
            r20_by_date_core[d_key].sort()
        for d_key in r20_by_date_all:
            r20_by_date_all[d_key].sort()
        r20_vals_core = sorted(
            float(v['features'][1]) for s_k, v in current_features.items() if s_k in core_syms
        ) if current_features else []
        r20_vals_all = sorted(float(v['features'][1]) for v in current_features.values()) if current_features else []
        r20_vals_ref = r20_vals_core if len(r20_vals_core) >= 2 else r20_vals_all
        for sym_k, cf_v in current_features.items():
            cl_rows = clean_by_sym.get(sym_k) or []
            if len(cl_rows) >= 21:
                cur_r20 = float(cf_v['features'][1])
                xs_rk = (bisect_right(r20_vals_ref, cur_r20) / len(r20_vals_ref)) if len(r20_vals_ref) >= 2 else 0.5
                spy_r10 = spy_10d_map.get(cl_rows[-1]['as_of'], 0.0)
                try:
                    cf_v['features_10d'] = extract_10factor_features(cl_rows[-21:], spy_10d_ret=spy_r10, xs_mom_rank=xs_rk)
                except Exception:
                    pass
            for i in range(21, len(cl_rows) - 5):
                win_10 = cl_rows[i-20:i+1]
                gross = cl_rows[i+5]['close'] / cl_rows[i]['close'] - 1.0
                as_of_i = cl_rows[i]['as_of']
                spy_r10_i = spy_10d_map.get(as_of_i, 0.0)
                arr_c = r20_by_date_core.get(as_of_i) or ()
                arr_i = arr_c if len(arr_c) >= 2 else (r20_by_date_all.get(as_of_i) or ())
                r20_i = (cl_rows[i]['close'] / cl_rows[i-20]['close'] - 1.0) if cl_rows[i-20]['close'] > 0 else 0.0
                xs_rk_i = (bisect_right(arr_i, r20_i) / len(arr_i)) if len(arr_i) >= 2 else 0.5
                next_open_px = float(cl_rows[i+1].get('open') or 0.0)
                exit_next_open_px = (
                    float(cl_rows[i+6].get('open') or 0.0)
                    if (i + 6 < len(cl_rows) and float(cl_rows[i+6].get('open') or 0.0) > 0.0)
                    else float(cl_rows[i+5]['close'])
                )
                next_open_gross = (exit_next_open_px / next_open_px - 1.0) if (next_open_px > 0.0 and exit_next_open_px > 0.0) else None
                try:
                    f10 = extract_10factor_features(win_10, spy_10d_ret=spy_r10_i, xs_mom_rank=xs_rk_i)
                    training_10d.append({
                        'symbol':sym_k,'as_of':as_of_i,'label_end':cl_rows[i+5]['as_of'],
                        'label_matured':True,
                        'features':f10,
                        'open':cl_rows[i]['open'],'high':cl_rows[i]['high'],'low':cl_rows[i]['low'],
                        'close':cl_rows[i]['close'],'volume':cl_rows[i]['volume'],
                        'window_ohlcv_sha256':compute_window_ohlcv_sha256(win_10),
                        'gross_return':gross,'net_return':gross-.002,
                        'next_open_gross_return':round(next_open_gross,8) if next_open_gross is not None else None,
                        'next_open_net_return':round(next_open_gross-.002,8) if next_open_gross is not None else None,
                        'execution_mark_convention':EXECUTION_MARK_CONVENTION,
                        'observed':True,'synthetic':False,
                    })
                except Exception:
                    pass
        if not training or not current_features:
            raise ValueError('No usable observed history; existing research data preserved')
        self.store.append('bars',records);self.ledger.set('bar_watermarks',watermark);self.ledger.set('bar_ohlcv_fingerprints',prior_bar_fps)
        try:
            from .discovery_store import DiscoveryStore
            disc_db=self.root/'database/discovery.db'
            if disc_db.exists():
                dstore=DiscoveryStore(disc_db)
                bars_to_sync = list(records)
                if not bars_to_sync and clean_by_sym:
                    with dstore.connect() as dconn:
                        ph_s = ','.join('?' for _ in clean_by_sym)
                        missing_ohlc = dconn.execute(
                            f'SELECT 1 FROM bars WHERE symbol IN ({ph_s}) AND open IS NULL LIMIT 1',
                            tuple(clean_by_sym.keys())
                        ).fetchone()
                    if missing_ohlc:
                        bars_to_sync = [r for cl in clean_by_sym.values() for r in cl]
                if bars_to_sync:
                    dstore.upsert_bars(bars_to_sync)
        except Exception:
            pass
        self.ledger.set('momentum_features',current_features)
        folder=self.root/'database/research';folder.mkdir(exist_ok=True)
        core_3d=[r for r in training if r['symbol'] in core_syms]
        use_core_3d=(len(core_3d)>=250 and len({r['as_of'] for r in core_3d})>=180)
        eval_3d=(
            sorted(core_3d, key=lambda r: (r['as_of'], r['symbol']))
            if use_core_3d
            else sorted(training, key=lambda r: (r['as_of'], r['symbol']))
        )
        eval_3d_universe=sorted(core_syms) if use_core_3d else symbols
        digest_3d=compute_dataset_digest(eval_3d, universe_symbols=eval_3d_universe)
        temp=folder/'baseline_dataset.json.tmp'
        temp.write_text(json.dumps(eval_3d,allow_nan=False),encoding='utf-8')
        os.replace(temp,folder/'baseline_dataset.json')
        bm_tmp=folder/'baseline_dataset_manifest.json.tmp'
        bm_tmp.write_text(json.dumps({
            **digest_3d,
            'dataset_file':'baseline_dataset.json',
            'execution_mark_convention':EXECUTION_MARK_CONVENTION,
            'generated_at':utcnow(),
            'revisions_archived':revision_count,
        },indent=2,allow_nan=False),encoding='utf-8')
        os.replace(bm_tmp,folder/'baseline_dataset_manifest.json')
        ds_10d_out=[]
        digest_10d=None
        use_core_10d=False
        if training_10d:
            # P1-10: Persist canonical core_10d dataset so DS-4 GPU CPCV trains & compares on exact same universe
            core_10d_ds = [r for r in training_10d if r['symbol'] in core_syms]
            use_core_10d = (len(core_10d_ds) >= 250 and len({r['as_of'] for r in core_10d_ds}) >= 180)
            ds_10d_out = (
                sorted(core_10d_ds, key=lambda r: (r['as_of'], r['symbol']))
                if use_core_10d
                else sorted(training_10d, key=lambda r: (r['as_of'], r['symbol']))
            )
            ds_10d_universe = sorted(core_syms) if use_core_10d else symbols
            digest_10d = compute_dataset_digest(ds_10d_out, universe_symbols=ds_10d_universe)
            mf_ds_path=folder/'multifactor_10d_dataset.json'
            mf_ds_tmp=folder/'multifactor_10d_dataset.json.tmp'
            mf_ds_tmp.write_text(json.dumps(ds_10d_out,allow_nan=False),encoding='utf-8')
            os.replace(mf_ds_tmp,mf_ds_path)
            mf_man_tmp=folder/'multifactor_10d_dataset_manifest.json.tmp'
            mf_man_tmp.write_text(json.dumps({
                **digest_10d,
                'dataset_file':'multifactor_10d_dataset.json',
                'execution_mark_convention':EXECUTION_MARK_CONVENTION,
                'generated_at':utcnow(),
                'revisions_archived':revision_count,
            },indent=2,allow_nan=False),encoding='utf-8')
            os.replace(mf_man_tmp,folder/'multifactor_10d_dataset_manifest.json')
        # Retrain rolling candidate when new daily bars arrive or when candidate is missing/older than 12h,
        # without overwriting a registered pilot/production model in database/research/baseline_candidate.json.
        min_holdout_sigs=max(1, int(self.cfg.get('min_holdout_signals', 5) or 5))
        entry_threshold=float(self.cfg.get('research_entry_threshold', 0.60) or 0.60)
        candidate=folder/'baseline_candidate.json'
        models_dir=self.root/'models'
        m_cand=models_dir/'baseline_candidate.json'
        mf_cand=folder/'multifactor_10d_candidate.json'
        existing_mf = self.ledger.get('multifactor_10d_model')
        mf_needs_refresh = (
            (not mf_cand.exists())
            or not isinstance(existing_mf, dict)
            or existing_mf.get('status') not in ('pilot', 'production')
            or float(existing_mf.get('walk_forward_mean_net_return') or 0.0) <= 0.0
            or any(float(s) <= 1e-6 for s in (existing_mf.get('scale') or [0.0]))
        )
        existing_reg=None
        existing_cand_doc=None
        existing_stale_days=0
        if candidate.exists():
            try:
                existing_cand_doc=json.loads(candidate.read_text(encoding='utf-8'))
                existing_ver=existing_cand_doc.get('version')
                existing_reg=self.ledger.model(existing_ver) if existing_ver else None
                raw_te=str(existing_cand_doc.get('train_end') or '').strip()
                if raw_te:
                    try:
                        te_dt=parse_timestamp(raw_te)
                    except ValueError:
                        te_dt=datetime.fromisoformat(raw_te[:10])
                    existing_stale_days=max(0,(et_today-te_dt.date()).days)
            except Exception:
                existing_reg=None
                existing_cand_doc=None
                existing_stale_days=0
        is_protected_prod=bool(existing_reg and existing_reg.get('status') in ('pilot','production'))
        stale_prod_needs_refresh=bool(is_protected_prod and existing_stale_days>=60)
        ref_file=m_cand if m_cand.exists() else candidate
        candidate_age=(time.time()-ref_file.stat().st_mtime) if ref_file.exists() else float('inf')
        if (not candidate.exists()) or (not m_cand.exists()) or mf_needs_refresh or stale_prod_needs_refresh or len(records)>0 or candidate_age>=43200.0:
            report=evaluate_walk_forward(
                eval_3d,
                calibrate_platt=True,
                entry_threshold=entry_threshold,
                min_holdout_signals=min_holdout_sigs,
                universe_symbols=eval_3d_universe,
            )
            retrained_model=train_baseline(eval_3d, calibrate_platt=True)
            retrained_model['cohort_id']=report['cohort_id']
            retrained_model['dataset_sha256']=report['dataset_sha256']
            retrained_model['feature_schema_version']=report['feature_schema_version']
            retrained_model['code_hash']=report['code_hash']
            retrained_model['decision_universe_hash']=report['decision_universe_hash']
            retrained_model['execution_mark_convention']=EXECUTION_MARK_CONVENTION
            wf_rets_3d=report.get('walk_forward_net_returns') or []
            wf_mean_3d=float(statistics.mean(wf_rets_3d)) if wf_rets_3d else float('-inf')
            brier_3d=report.get('brier_score')
            # R1: Require BOTH dev gate AND untouched chronological holdout trade ledger gate!
            wf_3d_qualified=bool(report.get('pilot_eligible'))
            if wf_3d_qualified:
                retrained_model['live_eligible']=True
                retrained_model['rejection_reason']=None
            else:
                retrained_model['status']='shadow'
                retrained_model['live_eligible']=False
                retrained_model['rejection_reason']=report.get('rejection_reason') or 'dev_or_holdout_gate_failed'
            retrained_model['holdout_signals']=int(report.get('holdout_signals') or 0)
            retrained_model['holdout_brier']=report.get('holdout_brier')
            retrained_model['holdout_mean_net_return']=report.get('holdout_mean_net_return')
            retrained_model['holdout_next_open_mean_return']=report.get('holdout_next_open_mean_return')
            report_path=folder/'baseline_evaluation.json'
            rep_tmp=report_path.with_suffix('.json.tmp')
            rep_tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
            os.replace(rep_tmp,report_path)
            promote_stale_baseline=bool(stale_prod_needs_refresh and wf_3d_qualified)
            if promote_stale_baseline:
                prev_rep=(existing_reg or {}).get('report') if isinstance(existing_reg, dict) else {}
                reg_payload={
                    'kind': retrained_model.get('kind', 'logistic_baseline'),
                    'brier_score': round(float(brier_3d), 6),
                    'holdout_brier': report.get('holdout_brier'),
                    'holdout_signals': int(report.get('holdout_signals') or 0),
                    'holdout_mean_net_return': report.get('holdout_mean_net_return'),
                    'walk_forward_signals': len(wf_rets_3d),
                    'walk_forward_mean': round(wf_mean_3d, 6),
                    'walk_forward_mean_net_return': round(wf_mean_3d, 6),
                    'cohort_id': report['cohort_id'],
                    'dataset_sha256': report['dataset_sha256'],
                    'feature_schema_version': report['feature_schema_version'],
                    'code_hash': report['code_hash'],
                    'decision_universe_hash': report['decision_universe_hash'],
                    'execution_mark_convention': EXECUTION_MARK_CONVENTION,
                    'fit_samples': retrained_model.get('fit_samples'),
                    'calibration_samples': retrained_model.get('calibration_samples'),
                    'train_end': retrained_model.get('train_end'),
                    'validated_at': utcnow(),
                }
                if isinstance(prev_rep, dict) and isinstance(prev_rep.get('conditional_net_return_by_symbol'), dict):
                    reg_payload['conditional_net_return_by_symbol'] = dict(prev_rep['conditional_net_return_by_symbol'])
                if not self.ledger.model(retrained_model['version']):
                    self.ledger.register_model(retrained_model['version'], 'pilot', reg_payload)
            if (not candidate.exists()) or (not is_protected_prod) or promote_stale_baseline:
                temp=candidate.with_suffix('.json.tmp')
                temp.write_text(json.dumps(retrained_model,indent=2,allow_nan=False),encoding='utf-8')
                os.replace(temp,candidate)
            models_dir.mkdir(parents=True,exist_ok=True)
            m_tmp=m_cand.with_suffix('.json.tmp')
            m_tmp.write_text(json.dumps(retrained_model,indent=2,allow_nan=False),encoding='utf-8')
            os.replace(m_tmp,m_cand)
            if len(training_10d) >= 250:
                try:
                    core_10d = [r for r in training_10d if r['symbol'] in core_syms]
                    # Prefer canonical stable core_10d universe so fit_samples never oscillates with 10-min discovery rotation;
                    # fall back to training_10d only when core_10d lacks >=250 rows / >=180 sessions or fails walk-forward.
                    datasets_10d = []
                    if len(core_10d) >= 250 and len({r['as_of'] for r in core_10d}) >= 180:
                        datasets_10d.append((sorted(core_10d, key=lambda r: (r['as_of'], r['symbol'])), sorted(core_syms)))
                    if len(core_10d) != len(training_10d):
                        datasets_10d.append((sorted(training_10d, key=lambda r: (r['as_of'], r['symbol'])), symbols))
                    elif not datasets_10d:
                        datasets_10d.append((sorted(core_10d, key=lambda r: (r['as_of'], r['symbol'])), sorted(core_syms)))
                    chosen_mf = None
                    chosen_rep = None
                    chosen_ds = None
                    for ds_10d, ds_uni in datasets_10d:
                        cand_mf = train_baseline(ds_10d, calibrate_platt=True)
                        scales_ok = len(cand_mf.get('scale') or []) == 10 and all(float(s) > 1e-6 for s in cand_mf['scale'])
                        wf_rep = None
                        wf_ok = False
                        wf_mean = float('-inf')
                        ds_dig = compute_dataset_digest(ds_10d, universe_symbols=ds_uni)
                        if len({r['as_of'] for r in ds_10d}) >= 180:
                            wf_rep = evaluate_walk_forward(
                                ds_10d,
                                calibrate_platt=True,
                                entry_threshold=entry_threshold,
                                min_holdout_signals=min_holdout_sigs,
                                universe_symbols=ds_uni,
                            )
                            wf_rets = wf_rep.get('walk_forward_net_returns') or []
                            if wf_rets:
                                wf_mean = float(statistics.mean(wf_rets))
                            # R1: Strictly require BOTH development AND untouched chronological holdout trade ledger gate!
                            wf_ok = bool(scales_ok and wf_rep.get('pilot_eligible'))
                        cand_mf['cohort_id'] = wf_rep['cohort_id'] if wf_rep else ds_dig['cohort_id']
                        cand_mf['dataset_sha256'] = wf_rep['dataset_sha256'] if wf_rep else ds_dig['dataset_sha256']
                        cand_mf['feature_schema_version'] = ds_dig['feature_schema_version']
                        cand_mf['code_hash'] = ds_dig['code_hash']
                        cand_mf['decision_universe_hash'] = ds_dig['decision_universe_hash']
                        cand_mf['execution_mark_convention'] = EXECUTION_MARK_CONVENTION
                        if wf_ok:
                            chosen_mf = dict(cand_mf)
                            chosen_mf['status'] = 'pilot'
                            chosen_mf['live_eligible'] = True
                            chosen_mf['rejection_reason'] = None
                            chosen_mf['walk_forward_brier'] = round(float(wf_rep['brier_score']), 6)
                            chosen_mf['walk_forward_signals'] = len(wf_rep.get('walk_forward_net_returns') or [])
                            chosen_mf['walk_forward_mean_net_return'] = round(wf_mean, 6)
                            chosen_mf['holdout_brier'] = wf_rep.get('holdout_brier')
                            chosen_mf['holdout_signals'] = int(wf_rep.get('holdout_signals') or 0)
                            chosen_mf['holdout_mean_net_return'] = wf_rep.get('holdout_mean_net_return')
                            chosen_mf['holdout_next_open_mean_return'] = wf_rep.get('holdout_next_open_mean_return')
                            chosen_rep = wf_rep
                            chosen_ds = ds_10d
                            break
                        if chosen_mf is None:
                            rej_mf = dict(cand_mf)
                            # Keep uncalibrated/degenerate-scale fits as 'research'; evaluated models rejected
                            # by the holdout/dev admission gate are explicitly held in 'shadow' (live_eligible=False).
                            rej_mf['status'] = 'shadow' if (scales_ok and wf_rep is not None) else 'research'
                            rej_mf['live_eligible'] = False
                            rej_mf['rejection_reason'] = (
                                ('invalid_feature_scale' if not scales_ok else wf_rep.get('rejection_reason'))
                                if wf_rep is not None
                                else ('invalid_feature_scale' if not scales_ok else 'insufficient_sessions')
                            ) or 'holdout_gate_failed'
                            if wf_rep is not None:
                                rej_mf['walk_forward_brier'] = round(float(wf_rep['brier_score']), 6) if wf_rep.get('brier_score') is not None else None
                                rej_mf['walk_forward_signals'] = len(wf_rep.get('walk_forward_net_returns') or [])
                                rej_mf['walk_forward_mean_net_return'] = round(wf_mean, 6) if math.isfinite(wf_mean) else None
                                rej_mf['holdout_brier'] = wf_rep.get('holdout_brier')
                                rej_mf['holdout_signals'] = int(wf_rep.get('holdout_signals') or 0)
                                rej_mf['holdout_mean_net_return'] = wf_rep.get('holdout_mean_net_return')
                                rej_mf['holdout_next_open_mean_return'] = wf_rep.get('holdout_next_open_mean_return')
                            chosen_mf = rej_mf
                            chosen_rep = wf_rep
                            chosen_ds = ds_10d

                    # Keep disk dataset + manifest strictly paired with the exact evaluated dataset!
                    if chosen_ds is not None and chosen_rep is not None:
                        mf_ds_path=folder/'multifactor_10d_dataset.json'
                        mf_ds_tmp=folder/'multifactor_10d_dataset.json.tmp'
                        mf_ds_tmp.write_text(json.dumps(chosen_ds,allow_nan=False),encoding='utf-8')
                        os.replace(mf_ds_tmp,mf_ds_path)
                        mf_man_tmp=folder/'multifactor_10d_dataset_manifest.json.tmp'
                        mf_man_tmp.write_text(json.dumps({
                            'cohort_id':chosen_rep['cohort_id'],
                            'dataset_sha256':chosen_rep['dataset_sha256'],
                            'feature_schema_version':chosen_rep['feature_schema_version'],
                            'code_hash':chosen_rep['code_hash'],
                            'decision_universe_hash':chosen_rep['decision_universe_hash'],
                            'dataset_file':'multifactor_10d_dataset.json',
                            'execution_mark_convention':EXECUTION_MARK_CONVENTION,
                            'row_count':len(chosen_ds),
                            'generated_at':utcnow(),
                            'revisions_archived':revision_count,
                        },indent=2,allow_nan=False),encoding='utf-8')
                        os.replace(mf_man_tmp,folder/'multifactor_10d_dataset_manifest.json')

                    existing_mf_valid = (
                        isinstance(existing_mf, dict)
                        and existing_mf.get('status') in ('pilot', 'production')
                        and bool(existing_mf.get('version'))
                        and self.ledger.model(existing_mf['version']) is not None
                        and float(existing_mf.get('walk_forward_mean_net_return') or 0.0) > 0.0
                        and all(float(s) > 1e-6 for s in (existing_mf.get('scale') or [0.0]))
                    )
                    if chosen_mf is not None and chosen_mf.get('status') == 'pilot':
                        existing_is_gpu_resmlp = (
                            existing_mf_valid
                            and str(existing_mf.get('kind') or '') == 'gpu_resmlp_ensemble_10d'
                        )
                        # R2: Evaluate challenger vs incumbent on the EXACT SAME locked holdout OOS rows!
                        locked_cmp = None
                        if existing_mf_valid and chosen_ds and chosen_rep and chosen_rep.get('holdout_start'):
                            try:
                                locked_holdout = [r for r in chosen_ds if r['as_of'] >= chosen_rep['holdout_start']]
                                if locked_holdout and chosen_rep.get('model'):
                                    locked_cmp = compare_models_locked_oos(
                                        chosen_rep['model'],
                                        existing_mf,
                                        locked_holdout,
                                        entry_threshold=entry_threshold,
                                        cost_bps=20,
                                        min_brier_improvement=0.001,
                                    )
                                    chosen_rep['locked_oos_comparison'] = locked_cmp
                                    chosen_mf['locked_oos_comparison'] = locked_cmp
                            except Exception:
                                locked_cmp = None

                        if existing_is_gpu_resmlp:
                            gpu_age_days = 0
                            raw_gte = str(existing_mf.get('train_end') or '').strip()
                            if raw_gte:
                                try:
                                    gpu_age_days = max(0, (et_today - parse_timestamp(raw_gte).date()).days)
                                except Exception:
                                    try:
                                        gpu_age_days = max(0, (et_today - datetime.fromisoformat(raw_gte[:10]).date()).days)
                                    except Exception:
                                        gpu_age_days = 0
                            meaningful_mf_advance = bool(
                                (locked_cmp is not None and locked_cmp['challenger_beats_incumbent'])
                                or gpu_age_days >= 30
                            )
                        else:
                            if not existing_mf_valid:
                                meaningful_mf_advance = True
                            elif locked_cmp is not None:
                                meaningful_mf_advance = bool(
                                    locked_cmp['challenger_beats_incumbent']
                                    or (
                                        str(chosen_mf.get('train_end') or '') > str(existing_mf.get('train_end') or '')
                                        and float(locked_cmp['brier_delta']) <= 0.0005
                                    )
                                )
                            else:
                                meaningful_mf_advance = bool(
                                    str(chosen_mf.get('train_end') or '') > str(existing_mf.get('train_end') or '')
                                )
                        if not meaningful_mf_advance:
                            chosen_mf = existing_mf
                        elif self.ledger.model(chosen_mf['version']) is None:
                            self.ledger.register_model(chosen_mf['version'], 'pilot', {
                                'kind': chosen_mf['kind'],
                                'brier_score': chosen_mf['walk_forward_brier'],
                                'holdout_brier': chosen_mf.get('holdout_brier'),
                                'holdout_signals': chosen_mf.get('holdout_signals'),
                                'holdout_mean_net_return': chosen_mf.get('holdout_mean_net_return'),
                                'walk_forward_signals': chosen_mf['walk_forward_signals'],
                                'walk_forward_mean': chosen_mf['walk_forward_mean_net_return'],
                                'walk_forward_mean_net_return': chosen_mf['walk_forward_mean_net_return'],
                                'cohort_id': chosen_mf.get('cohort_id'),
                                'dataset_sha256': chosen_mf.get('dataset_sha256'),
                                'feature_schema_version': chosen_mf.get('feature_schema_version'),
                                'code_hash': chosen_mf.get('code_hash'),
                                'decision_universe_hash': chosen_mf.get('decision_universe_hash'),
                                'execution_mark_convention': EXECUTION_MARK_CONVENTION,
                                'locked_oos_comparison': locked_cmp,
                                'fit_samples': chosen_mf.get('fit_samples'),
                                'calibration_samples': chosen_mf.get('calibration_samples'),
                                'train_end': chosen_mf.get('train_end'),
                                'validated_at': utcnow(),
                            })
                    elif existing_mf_valid:
                        # Preserve active promoted 10D incumbent (including DS-4 GPU ResMLP) if linear walk-forward/holdout fails
                        chosen_mf = existing_mf
                    if chosen_rep is not None:
                        mf_eval_path = folder / 'multifactor_10d_evaluation.json'
                        mf_eval_tmp = mf_eval_path.with_suffix('.json.tmp')
                        mf_eval_tmp.write_text(json.dumps(chosen_rep, indent=2, allow_nan=False), encoding='utf-8')
                        os.replace(mf_eval_tmp, mf_eval_path)
                    if chosen_mf is not None:
                        mf_path = folder / 'multifactor_10d_candidate.json'
                        mf_tmp = mf_path.with_suffix('.json.tmp')
                        mf_tmp.write_text(json.dumps(chosen_mf, indent=2, allow_nan=False), encoding='utf-8')
                        os.replace(mf_tmp, mf_path)
                        if (
                            chosen_mf.get('status') in ('pilot', 'production')
                            or not isinstance(existing_mf, dict)
                            or existing_mf.get('status') not in ('pilot', 'production')
                            or float(existing_mf.get('walk_forward_mean_net_return') or 0.0) <= 0.0
                        ):
                            self.ledger.set('multifactor_10d_model', chosen_mf)
                except Exception:
                    logging.exception('10-factor candidate training/validation failed')
        model=json.loads(candidate.read_text(encoding='utf-8'))
        retrained_cand_ver=model['version']
        shadow_target=candidate
        if m_cand.exists():
            try:
                m_doc=json.loads(m_cand.read_text(encoding='utf-8'))
                retrained_cand_ver=m_doc.get('version') or model['version']
                if retrained_cand_ver != model['version']:
                    shadow_target=m_cand
            except Exception:
                retrained_cand_ver=model['version']
        registration=self.ledger.model(model['version'])
        registered_status=registration['status'] if registration else 'shadow'
        self.ledger.set('research_candidate',{'path':str(shadow_target.relative_to(self.root)),
                        'active_model_path':str(candidate.relative_to(self.root)),
                        'version':retrained_cand_ver,'active_version':model['version'],
                        'retrained_candidate_version':retrained_cand_ver,
                        'cohort_id':model.get('cohort_id') or digest_3d['cohort_id'],
                        'dataset_sha256':model.get('dataset_sha256') or digest_3d['dataset_sha256'],
                        'execution_mark_convention':EXECUTION_MARK_CONVENTION,
                        'status':registered_status,'frozen':False})
        try:
            from .option_sim_tracker import backfill_option_sim_anchors
            backfill_option_sim_anchors(
                self.root / 'database/trading_memory.db',
                control_db_path=self.root / 'database/control.db',
                discovery_db_path=self.root / 'database/discovery.db',
                ledger=self.ledger,
            )
        except Exception:
            logging.debug('Option simulation anchor backfill/calibration skipped', exc_info=True)
        try:
            from .equity_sim_tracker import backfill_equity_sim_anchors
            backfill_equity_sim_anchors(
                self.root / 'database/trading_memory.db',
                control_db_path=self.root / 'database/control.db',
                discovery_db_path=self.root / 'database/discovery.db',
                ledger=self.ledger,
            )
        except Exception:
            logging.debug('Equity simulation anchor backfill/calibration skipped', exc_info=True)
        status={'at':utcnow(),'new_bars':len(records),'revisions_archived':revision_count,'labeled_samples':len(training),
                'labeled_10d_samples':len(training_10d),
                'cohort_id':digest_3d['cohort_id'],'dataset_sha256':digest_3d['dataset_sha256'],
                'decision_universe_hash':decision_universe_hash,
                'execution_mark_convention':EXECUTION_MARK_CONVENTION,
                'status':'observed_data_collected','worker_can_place_orders':False,
                'registered_model_status':registered_status,'candidate_version':model['version'],
                'symbols_with_features':len(current_features),'discovered_symbols_included':len(set(discovery)-set(self.cfg['symbols']))}
        self.ledger.set('research_health',status)
        self.write_health(status)
        return status

    def write_health(self,status):
        folder=self.root/'logs';folder.mkdir(exist_ok=True)
        target=folder/'research_health.json'
        temp=folder/'research_health.json.tmp'
        payload=json.dumps(status,indent=2)
        temp.write_text(payload,encoding='utf-8')
        for attempt in range(5):
            try:
                os.replace(temp,target)
                return
            except PermissionError:
                time.sleep(0.02*(attempt+1))
        try:
            target.write_text(payload,encoding='utf-8')
            temp.unlink(missing_ok=True)
        except OSError:
            pass

    @staticmethod
    def _sleep_responsive(total_seconds, watched_files, startup_mtime, step_seconds=10.0, stop_flag_path=None):
        deadline = time.monotonic() + max(0.0, float(total_seconds))
        eff_step = min(float(step_seconds), 2.0) if stop_flag_path is not None else float(step_seconds)
        while time.monotonic() < deadline:
            if stop_flag_path is not None and Path(stop_flag_path).exists():
                return True
            try:
                if max(p.stat().st_mtime for p in watched_files if p.exists()) > startup_mtime + 0.5:
                    return True
            except Exception:
                pass
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            time.sleep(min(eff_step, rem))
        return False

    def run(self):
        watched_files=set(Path(__file__).resolve().parent.glob('*.py'))
        startup_mtime=max(p.stat().st_mtime for p in watched_files if p.exists())
        stop_flag=self.root/'logs'/'graceful_stop.flag'
        with exclusive(self.root/'logs/control_research.lock'):
            while True:
                if stop_flag.exists():
                    logging.info('Graceful stop requested for control_research; exiting cleanly')
                    return
                try:
                    if max(p.stat().st_mtime for p in watched_files if p.exists()) > startup_mtime + 0.5:
                        logging.info('Detected update to trading_control code; exiting for supervisor respawn')
                        return
                except Exception:
                    pass
                ok=False
                try:
                    logging.info('Research: %s',self.cycle())
                    ok=True
                except Exception as exc:
                    logging.exception('Research failed; no fallback data generated')
                    self._broker=None
                    status={'at':utcnow(),'status':'degraded','error':str(exc)[:250]}
                    self.ledger.set('research_health',status)
                    self.write_health(status)
                if stop_flag.exists():
                    logging.info('Graceful stop requested after control_research cycle; exiting cleanly')
                    return
                if self._sleep_responsive(1800 if ok else 60, watched_files, startup_mtime, step_seconds=10.0, stop_flag_path=stop_flag):
                    if stop_flag.exists():
                        logging.info('Graceful stop requested during control_research sleep; exiting cleanly')
                    else:
                        logging.info('Detected update to trading_control code; exiting for supervisor respawn')
                    return
