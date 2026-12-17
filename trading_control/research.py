"""Observed-data research with chronological evaluation and promotion gates.

No module in this file can place an order. Synthetic datasets are never eligible
for model promotion. All performance figures use completed net trade outcomes.
"""
import hashlib
import inspect
import json
import math
import random
import re
import statistics
from datetime import datetime, timezone, timedelta
from pathlib import Path
from .types import parse_timestamp, utcnow

FEATURE_SCHEMA_VERSION = 'v2_canonical_ohlcv_10f'
EXECUTION_MARK_CONVENTION = 'close_to_close_research'


def compute_universe_hash(symbols):
    """Deterministic SHA-256 of the sorted unique decision-time symbol universe."""
    norm = sorted({str(s).upper().strip() for s in (symbols or []) if str(s or '').strip()})
    return hashlib.sha256(json.dumps(norm, separators=(',', ':')).encode('utf-8')).hexdigest()


def compute_window_ohlcv_sha256(window_bars):
    """Hashes every bar's (as_of, open, high, low, close, volume) in a feature window."""
    payload = [
        [
            str(b.get('as_of') or ''),
            round(float(b['open']), 6) if b.get('open') is not None else None,
            round(float(b['high']), 6) if b.get('high') is not None else None,
            round(float(b['low']), 6) if b.get('low') is not None else None,
            round(float(b['close']), 6) if b.get('close') is not None else None,
            round(float(b.get('volume') or 0.0), 4),
        ]
        for b in (window_bars or [])
    ]
    return hashlib.sha256(json.dumps(payload, separators=(',', ':')).encode('utf-8')).hexdigest()


def compute_feature_code_hash():
    """SHA-256 fingerprint of the feature extraction, training, and scoring implementations."""
    h = hashlib.sha256()
    for fn_name in ('extract_10factor_features', 'train_baseline', 'train_nonlinear_10d_ensemble_torch', 'predict'):
        fn = globals().get(fn_name)
        if fn is None:
            continue
        try:
            src = inspect.getsource(fn)
        except Exception:
            src = f'{fn_name}:{getattr(fn, "__qualname__", "")}'
        h.update(fn_name.encode('utf-8'))
        h.update(b':')
        h.update(src.encode('utf-8'))
        h.update(b'\n')
    return h.hexdigest()


def compute_dataset_digest(
    rows,
    *,
    universe_symbols=None,
    feature_schema_version=FEATURE_SCHEMA_VERSION,
    code_hash=None,
):
    """
    R4: Full canonical dataset digest hashing ALL feature vectors, OHLCV inputs,
    label maturity, execution mark convention, feature schema version, code hash,
    and decision_universe_hash. Changing even a single historical high or volume
    with unchanged close produces a distinct dataset_sha256 and cohort_id.
    """
    ordered = sorted(
        (r for r in (rows or []) if isinstance(r, dict)),
        key=lambda r: (str(r.get('symbol') or ''), str(r.get('as_of') or ''), str(r.get('label_end') or '')),
    )
    eff_code_hash = str(code_hash or compute_feature_code_hash())
    inferred_syms = universe_symbols if universe_symbols is not None else sorted(
        {str(r.get('symbol') or '').upper().strip() for r in ordered if r.get('symbol')}
    )
    uni_hash = compute_universe_hash(inferred_syms)
    sessions = sorted({str(r.get('as_of') or '') for r in ordered if r.get('as_of')})

    h = hashlib.sha256()
    header = {
        'feature_schema_version': str(feature_schema_version or FEATURE_SCHEMA_VERSION),
        'code_hash': eff_code_hash,
        'decision_universe_hash': uni_hash,
        'row_count': len(ordered),
        'session_count': len(sessions),
    }
    h.update(json.dumps(header, sort_keys=True, separators=(',', ':')).encode('utf-8'))
    h.update(b'\n')

    for r in ordered:
        feats = [round(float(v), 8) for v in (r.get('features') or [])]
        canon_row = {
            'symbol': str(r.get('symbol') or ''),
            'as_of': str(r.get('as_of') or ''),
            'label_end': str(r.get('label_end') or ''),
            'label_matured': bool(r.get('label_matured', bool(r.get('label_end')))),
            'features': feats,
            'open': round(float(r['open']), 6) if r.get('open') is not None else None,
            'high': round(float(r['high']), 6) if r.get('high') is not None else None,
            'low': round(float(r['low']), 6) if r.get('low') is not None else None,
            'close': round(float(r['close']), 6) if r.get('close') is not None else None,
            'volume': round(float(r['volume']), 4) if r.get('volume') is not None else None,
            'window_ohlcv_sha256': r.get('window_ohlcv_sha256'),
            'gross_return': round(float(r['gross_return']), 8) if r.get('gross_return') is not None else None,
            'net_return': round(float(r['net_return']), 8) if r.get('net_return') is not None else None,
            'next_open_gross_return': (
                round(float(r['next_open_gross_return']), 8) if r.get('next_open_gross_return') is not None else None
            ),
            'next_open_net_return': (
                round(float(r['next_open_net_return']), 8) if r.get('next_open_net_return') is not None else None
            ),
            'execution_mark_convention': str(r.get('execution_mark_convention') or EXECUTION_MARK_CONVENTION),
            'observed': bool(r.get('observed', False)),
            'synthetic': bool(r.get('synthetic', False)),
        }
        h.update(json.dumps(canon_row, sort_keys=True, separators=(',', ':')).encode('utf-8'))
        h.update(b'\n')

    ds_sha = h.hexdigest()
    return {
        'dataset_sha256': ds_sha,
        'cohort_id': f'cohort_{ds_sha[:16]}',
        'feature_schema_version': header['feature_schema_version'],
        'code_hash': eff_code_hash,
        'decision_universe_hash': uni_hash,
        'row_count': len(ordered),
        'session_count': len(sessions),
    }


def verify_bundle_integrity(dataset_rows, evaluation_report, candidate_model, *, universe_symbols=None):
    """Verifies that dataset rows, evaluation report, and candidate model form an immutable bound pair."""
    reasons = []
    recomputed = compute_dataset_digest(dataset_rows, universe_symbols=universe_symbols)
    exp_sha = recomputed['dataset_sha256']
    exp_cid = recomputed['cohort_id']

    for label, obj in (('evaluation_report', evaluation_report), ('candidate_model', candidate_model)):
        if not isinstance(obj, dict):
            reasons.append(f'{label} must be a dict')
            continue
        if obj.get('dataset_sha256') != exp_sha:
            reasons.append(f'{label} dataset_sha256 mismatch')
        if obj.get('cohort_id') != exp_cid:
            reasons.append(f'{label} cohort_id mismatch')

    return {
        'valid': not reasons,
        'reasons': reasons,
        'cohort_id': exp_cid,
        'dataset_sha256': exp_sha,
    }


def promote_model(
    ledger,
    model_version,
    evidence_report,
    target_status='production',
    *,
    cohort_id=None,
    dataset_sha256=None,
    min_holdout_signals=5,
    raise_on_reject=True,
):
    """
    R1: Formal model promotion helper. Production status MUST ONLY be granted
    through this gate after passing promotion_check() and immutable bundle verification.
    """
    t_status = str(target_status or '').strip().lower()
    if t_status not in ('pilot', 'production'):
        raise ValueError(f'Unsupported promotion target status: {target_status}')
    reasons = []
    if not isinstance(evidence_report, dict):
        reasons.append('Evidence report must be a dict')
        evidence_report = {}

    if evidence_report.get('model_version') and str(evidence_report.get('model_version')) != str(model_version):
        reasons.append('Evidence report model_version does not match target model_version')
    if t_status == 'production' and not evidence_report.get('model_version'):
        reasons.append('Production promotion requires explicit model_version in evidence_report')

    if cohort_id is not None and evidence_report.get('cohort_id') != cohort_id:
        reasons.append('Immutable cohort_id binding mismatch')
    if dataset_sha256 is not None and evidence_report.get('dataset_sha256') != dataset_sha256:
        reasons.append('Immutable dataset_sha256 binding mismatch')

    min_hs = max(1, int(min_holdout_signals or 1))
    if t_status == 'production':
        chk = promotion_check(evidence_report)
        if not chk.get('eligible_for_pilot'):
            reasons.extend(chk.get('reasons') or ['promotion_check failed'])
        if 'holdout_signals' in evidence_report and int(evidence_report.get('holdout_signals') or 0) < min_hs:
            reasons.append(f'Holdout trade ledger below minimum ({evidence_report.get("holdout_signals")} < {min_hs})')
    else:
        h_sigs = int(
            evidence_report.get('holdout_signals')
            if evidence_report.get('holdout_signals') is not None
            else len(evidence_report.get('holdout_net_returns') or [])
        )
        if h_sigs == 0:
            reasons.append('empty_holdout_trade_ledger')
        elif h_sigs < min_hs:
            reasons.append(f'insufficient_holdout_signals:{h_sigs}<{min_hs}')
        h_brier = evidence_report.get('holdout_brier')
        if h_brier is None or not math.isfinite(float(h_brier)) or float(h_brier) > 0.255:
            reasons.append('holdout_brier_exceeded')
        h_mean = evidence_report.get('holdout_mean_net_return')
        if h_mean is None or not math.isfinite(float(h_mean)) or float(h_mean) <= 0.0:
            reasons.append('holdout_mean_nonpositive')
        if not evidence_report.get('cohort_id') or not evidence_report.get('dataset_sha256'):
            reasons.append('missing_immutable_cohort_or_dataset_digest')

    if reasons:
        if raise_on_reject:
            raise ValueError('; '.join(reasons))
        return {
            'promoted': False,
            'status': 'shadow',
            'live_eligible': False,
            'model_version': str(model_version),
            'reasons': reasons,
            'rejection_reason': reasons[0],
        }

    reg_report = {
        **evidence_report,
        'model_version': str(model_version),
        'promoted_to': t_status,
        'promoted_at': utcnow(),
        'promoted_via': 'formal_promote_model',
    }
    ledger.register_model(str(model_version), t_status, reg_report)
    return {
        'promoted': True,
        'status': t_status,
        'live_eligible': True,
        'model_version': str(model_version),
        'cohort_id': reg_report.get('cohort_id'),
        'dataset_sha256': reg_report.get('dataset_sha256'),
        'reasons': [],
    }


def compare_models_locked_oos(
    challenger_model,
    incumbent_model,
    locked_oos_rows,
    *,
    entry_threshold=0.60,
    cost_bps=20,
    min_brier_improvement=0.001,
):
    """
    R2: Evaluates challenger vs incumbent on the EXACT SAME locked, deduplicated
    out-of-sample (as_of, symbol) rows. Never compares against a stored Brier
    computed on a different period or protocol.
    """
    dedup = {}
    for r in (locked_oos_rows or []):
        if not isinstance(r, dict) or 'features' not in r:
            continue
        key = (str(r.get('as_of') or ''), str(r.get('symbol') or ''))
        if key not in dedup:
            dedup[key] = r
    eval_rows = [dedup[k] for k in sorted(dedup.keys())]
    if not eval_rows:
        raise ValueError('Locked OOS comparison requires non-empty rows')

    cost_dec = float(cost_bps) / 10000.0
    ch_preds, inc_preds, labels = [], [], []
    ch_rets, inc_rets = [], []
    for r in eval_rows:
        p_ch = float(predict(challenger_model, r['features']))
        p_inc = float(predict(incumbent_model, r['features']))
        y = 1.0 if float(r['net_return']) > 0.0 else 0.0
        nr = (float(r['gross_return']) - cost_dec) if 'gross_return' in r else float(r['net_return'])
        ch_preds.append(p_ch)
        inc_preds.append(p_inc)
        labels.append(y)
        if p_ch >= float(entry_threshold):
            ch_rets.append(nr)
        if p_inc >= float(entry_threshold):
            inc_rets.append(nr)

    ch_brier = float(statistics.mean((p - y) ** 2 for p, y in zip(ch_preds, labels)))
    inc_brier = float(statistics.mean((p - y) ** 2 for p, y in zip(inc_preds, labels)))
    brier_delta = ch_brier - inc_brier
    sessions = sorted({str(r.get('as_of') or '') for r in eval_rows if r.get('as_of')})
    return {
        'protocol': 'locked_identical_oos',
        'locked_row_count': len(eval_rows),
        'locked_session_count': len(sessions),
        'locked_start': sessions[0] if sessions else None,
        'locked_end': sessions[-1] if sessions else None,
        'entry_threshold': float(entry_threshold),
        'challenger_version': challenger_model.get('version'),
        'incumbent_version': incumbent_model.get('version'),
        'challenger_brier': round(ch_brier, 6),
        'incumbent_brier': round(inc_brier, 6),
        'brier_delta': round(brier_delta, 6),
        'challenger_signals': len(ch_rets),
        'incumbent_signals': len(inc_rets),
        'challenger_mean_net_return': round(float(statistics.mean(ch_rets)), 6) if ch_rets else None,
        'incumbent_mean_net_return': round(float(statistics.mean(inc_rets)), 6) if inc_rets else None,
        'challenger_beats_incumbent': bool(brier_delta <= -float(min_brier_improvement)),
    }


def net_expectancy(outcomes):
    if not outcomes:
        raise ValueError('Completed outcomes required')
    return statistics.mean(float(o) for o in outcomes)


def block_bootstrap_lower(outcomes, block_size=10, samples=2000, seed=42):
    if len(outcomes) < 2 * block_size:
        raise ValueError('Insufficient observations for block bootstrap')
    rng = random.Random(seed)
    estimates = []
    n = len(outcomes)
    for _ in range(samples):
        draw = []
        while len(draw) < n:
            start = rng.randrange(n)
            draw.extend(outcomes[(start + j) % n] for j in range(block_size))
        estimates.append(statistics.mean(draw[:n]))
    estimates.sort()
    return estimates[int(0.025 * samples)]


def promotion_check(report):
    reasons = []
    for key in ('real_observed_data', 'untouched_holdout', 'costs_included', 'execution_tests_passed',
                'accounting_reconciled', 'baseline_comparison_passed', 'leakage_checks_passed'):
        if report.get(key) is not True:
            reasons.append(key + ' is not verified')
    outcomes = report.get('out_of_sample_net_pnl', [])
    if not isinstance(outcomes, list) or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in outcomes):
        return {'eligible_for_pilot': False, 'reasons': ['Completed outcomes must be finite numeric P&L']}
    if len(outcomes) < 100:
        reasons.append('At least 100 out-of-sample completed trades required')
    try:
        sessions = {datetime.strptime(s, '%Y-%m-%d').date() for s in report.get('shadow_session_dates', [])}
        valid_sessions = all(s <= datetime.now(timezone.utc).date() for s in sessions)
    except (ValueError, TypeError):
        sessions, valid_sessions = set(), False
    if len(sessions) < 20 or not valid_sessions:
        reasons.append('At least 20 distinct shadow sessions required')
    if len(outcomes) >= 100 and block_bootstrap_lower(outcomes) <= 0:
        reasons.append('95% bootstrap lower bound must exceed zero')
    drawdown = report.get('max_drawdown_fraction', 1)
    if not isinstance(drawdown, (int, float)) or not math.isfinite(drawdown) or not 0 <= drawdown <= 0.15:
        reasons.append('Drawdown ceiling exceeded')
    return {'eligible_for_pilot': not reasons, 'reasons': reasons}


def news_event(article, now=None, ttl_hours=24):
    now = now or datetime.now(timezone.utc)
    published = parse_timestamp(article['published_at'])
    received = parse_timestamp(article['received_at'])
    if published.tzinfo is None or received.tzinfo is None:
        raise ValueError('Timezone-aware source times required')
    if published > now or received > now or now - published > timedelta(hours=ttl_hours):
        return None
    title = re.sub(r'\s+', ' ', article['title'].lower()).strip()
    event_key = hashlib.sha256((published.date().isoformat() + '|' + title).encode()).hexdigest()
    return {**article, 'event_id': event_key, 'weight': math.exp(-math.log(2) * (now-published).total_seconds()/21600),
            'expires_at': (published + timedelta(hours=ttl_hours)).isoformat()}


def chronological_folds(rows, minimum_train=120, test_size=20, embargo=10):
    """Rows must include as_of and label_end; overlapping labels are purged."""
    rows = sorted(rows, key=lambda r: r['as_of'])
    for start in range(minimum_train + embargo, len(rows) - test_size + 1, test_size):
        test = rows[start:start+test_size]
        cutoff = test[0]['as_of']
        train = [r for r in rows[:start-embargo] if r['label_end'] < cutoff]
        if len(train) >= minimum_train:
            yield train, test


class DataStore:
    def __init__(self, root):
        self.root = Path(root)

    def append(self, kind, records):
        if kind not in ('quotes', 'bars', 'news', 'proposals', 'outcomes'):
            raise ValueError('Unknown dataset kind')
        for row in records:
            if row.get('synthetic') or row.get('source') not in ('robinhood', 'licensed', 'observed_paper'):
                raise ValueError('Observed-data store rejects synthetic or unknown provenance')
            timestamp = row.get('received_at') or row.get('as_of')
            dt = parse_timestamp(timestamp)
            if dt.tzinfo is None:
                raise ValueError('Timezone-aware observation required')
            folder = self.root / kind / dt.strftime('%Y-%m')
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / (dt.strftime('%Y-%m-%d') + '.jsonl'), 'a', encoding='utf-8') as f:
                f.write(json.dumps(row, allow_nan=False) + '\n')


def extract_10factor_features(window_bars, spy_10d_ret=0.0, xs_mom_rank=0.5):
    """
    Computes 10 orthogonalized point-in-time quantitative factors from a 21-bar observed window:
    [0] r5 (5d momentum), [1] r20 (20d momentum), [2] rv20 (close-to-close daily vol),
    [3] gk_vol_ratio (Garman-Klass range vol / close vol), [4] overnight_intraday_diff,
    [5] rel_vol_5_20 (5d / 20d volume surge ratio - 1), [6] dist_20d_high (drawdown from 20d high),
    [7] rsi_14_z (standardized Wilder RSI in [-1, 1]), [8] xs_mom_rank (cross-sectional percentile),
    [9] spy_residual_alpha (beta-adjusted 10d idiosyncratic alpha vs SPY).
    """
    if len(window_bars) < 21:
        raise ValueError('At least 21 bars required for 10-factor extraction')
    closes = [float(b['close']) for b in window_bars[-21:]]
    rets = [math.log(b / a) for a, b in zip(closes, closes[1:])]
    r5 = closes[-1] / closes[-6] - 1.0
    r20 = closes[-1] / closes[0] - 1.0
    rv20 = max(1e-5, statistics.stdev(rets))

    # Garman-Klass OHLC range volatility ratio & overnight-vs-intraday return decomposition
    gk_vars = []
    ov_rets = []
    in_rets = []
    prev_c = closes[0]
    for b in window_bars[-20:]:
        c_p = float(b['close'])
        o_p = float(b.get('open') or prev_c)
        h_p = max(c_p, o_p, float(b.get('high') or max(c_p, o_p)))
        l_p = min(c_p, o_p, float(b.get('low') or min(c_p, o_p)))
        if o_p > 0 and l_p > 0 and prev_c > 0:
            hl = math.log(h_p / l_p)
            co = math.log(c_p / o_p)
            gk_v = max(0.0, 0.5 * (hl ** 2) - (2.0 * math.log(2.0) - 1.0) * (co ** 2))
            gk_vars.append(gk_v)
            ov_rets.append(math.log(o_p / prev_c))
            in_rets.append(co)
        prev_c = c_p
    gk_vol = math.sqrt(statistics.mean(gk_vars)) if gk_vars else rv20
    gk_ratio = max(0.25, min(3.5, gk_vol / max(rv20, 1e-5)))
    ov_in_diff = max(-0.35, min(0.35, sum(in_rets[-5:]) - sum(ov_rets[-5:]))) if in_rets else 0.0

    vols = [max(0.0, float(b.get('volume') or 0.0)) for b in window_bars[-20:]]
    mean_v20 = statistics.mean(vols) if vols else 0.0
    rel_vol = max(-0.8, min(4.0, (statistics.mean(vols[-5:]) / mean_v20 - 1.0))) if mean_v20 > 0 else 0.0

    high_20 = max(float(b.get('high') or b['close']) for b in window_bars[-21:])
    dist_high = max(-0.60, min(0.0, closes[-1] / max(high_20, 1e-6) - 1.0))

    rets_14 = rets[-14:]
    gains = sum(max(0.0, r) for r in rets_14) / 14.0
    losses = sum(max(0.0, -r) for r in rets_14) / 14.0
    rsi_z = ((gains / (gains + losses)) * 2.0 - 1.0) if (gains + losses) > 1e-9 else 0.0

    r10 = closes[-1] / closes[-11] - 1.0
    spy_res = max(-0.50, min(0.50, r10 - float(spy_10d_ret or 0.0)))
    return [
        round(r5, 6), round(r20, 6), round(rv20, 6), round(gk_ratio, 6),
        round(ov_in_diff, 6), round(rel_vol, 6), round(dist_high, 6),
        round(rsi_z, 6), round(float(xs_mom_rank), 6), round(spy_res, 6),
    ]


def train_baseline(rows, seed=42, calibrate_platt=False):
    """L2-regularized spectrally conditioned logistic trainer (supports 3-factor baseline and 10-factor space)."""
    import numpy as np
    if len(rows) < 120 or any(r.get('synthetic') or not r.get('observed') for r in rows):
        raise ValueError('At least 120 observed labeled samples required')
    all_x = np.asarray([r['features'] for r in rows], dtype=np.float64)
    all_y = np.asarray([float(r['net_return'] > 0) for r in rows])
    if not np.isfinite(all_x).all() or len(set(all_y)) != 2:
        raise ValueError('Finite features and both outcome classes required')

    ordered_rows = (
        sorted(rows, key=lambda r: str(r.get('as_of') or ''))
        if rows and 'as_of' in rows[0]
        else list(rows)
    )
    fit_rows = list(ordered_rows)
    cal_rows = []
    if calibrate_platt and len(ordered_rows) >= 240:
        cal_n = max(40, len(ordered_rows) // 5)
        cand_fit = list(ordered_rows[:-cal_n])
        cand_cal = list(ordered_rows[-cal_n:])
        if cand_cal and 'as_of' in cand_cal[0] and cand_fit and 'label_end' in cand_fit[0]:
            cal_start = str(cand_cal[0].get('as_of') or '')
            cand_fit = [r for r in cand_fit if str(r.get('label_end') or '') < cal_start]
        if (
            len(cand_fit) >= 120
            and len({float(r['net_return'] > 0) for r in cand_fit}) == 2
            and cand_cal
        ):
            fit_rows = cand_fit
            cal_rows = cand_cal

    x_raw = np.asarray([r['features'] for r in fit_rows], dtype=np.float64)
    y = np.asarray([float(r['net_return'] > 0) for r in fit_rows])
    mean = x_raw.mean(axis=0)
    scale = np.maximum(x_raw.std(axis=0), 1e-8)
    x = np.clip((x_raw - mean) / scale, -8.0, 8.0)

    # Damped Newton-IRLS / L2 Ridge Logistic Optimization in whitened space (exact global optimum in <= 25 steps)
    d_dim = x.shape[1]
    n_obs = float(len(y))
    l2_reg = 0.01 if d_dim <= 3 else 0.08
    w = np.zeros(d_dim, dtype=np.float64)
    intercept = 0.0
    for _ in range(35):
        logits = np.clip(x @ w + intercept, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        diff = (p - y) / n_obs
        grad_w = (x.T @ diff) + l2_reg * w
        grad_b = float(diff.sum())
        wt = np.maximum(p * (1.0 - p), 1e-5) / n_obs
        H_ww = (x.T * wt) @ x + l2_reg * np.eye(d_dim)
        H_wb = x.T * wt
        H_wb_sum = H_wb.sum(axis=1)
        H_bb = max(float(wt.sum()), 1e-6)
        H = np.block([[H_ww, H_wb_sum[:, None]], [H_wb_sum[None, :], np.array([[H_bb]])]])
        g = np.append(grad_w, grad_b)
        if float(np.max(np.abs(g))) < 1e-7:
            break
        try:
            step = np.linalg.solve(H + 1e-6 * np.eye(d_dim + 1), g)
            w -= step[:-1]
            intercept -= float(step[-1])
        except Exception:
            w -= 0.05 * grad_w
            intercept -= 0.05 * grad_b

    model = {'kind': 'logistic_baseline' if d_dim == 3 else 'orthogonal_ridge_logistic_10d',
             'weights': w.tolist(), 'intercept': float(intercept),
             'mean': mean.tolist(), 'scale': scale.tolist(), 'train_end': max(r['label_end'] for r in rows),
             'samples': len(rows), 'fit_samples': len(fit_rows), 'calibration_samples': len(cal_rows),
             'status': 'research'}
    if cal_rows:
        # Strictly out-of-sample chronological tail 20% Platt probability calibration
        x_cal_raw = np.asarray([r['features'] for r in cal_rows], dtype=np.float64)
        x_cal = np.clip((x_cal_raw - mean) / scale, -8.0, 8.0)
        raw_z = np.clip(x_cal @ w + intercept, -20.0, 20.0)
        y_cal = np.asarray([float(r['net_return'] > 0) for r in cal_rows])
        if len(set(y_cal)) == 2:
            pa, pb = 1.0, 0.0
            n_cal = float(len(y_cal))
            for _ in range(35):
                pz = 1.0 / (1.0 + np.exp(-np.clip(pa * raw_z + pb, -25.0, 25.0)))
                err = (pz - y_cal) / n_cal
                ga = float(np.dot(raw_z, err)) + 0.02 * (pa - 1.0)
                gb = float(err.sum()) + 0.005 * pb
                if max(abs(ga), abs(gb)) < 1e-7:
                    break
                wt_c = np.maximum(pz * (1.0 - pz), 1e-5) / n_cal
                haa = float(np.dot(raw_z * raw_z, wt_c)) + 0.02
                hab = float(np.dot(raw_z, wt_c))
                hbb = float(wt_c.sum()) + 0.005
                det = haa * hbb - hab * hab
                if det > 1e-9:
                    pa -= (hbb * ga - hab * gb) / det
                    pb -= (-hab * ga + haa * gb) / det
                else:
                    pa -= 0.15 * ga
                    pb -= 0.15 * gb
            model['platt_a'] = round(float(max(0.25, min(2.5, pa))), 6)
            model['platt_b'] = round(float(max(-1.5, min(1.5, pb))), 6)
    model['version'] = hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()[:16]
    return model


_RESMLP_PACK_CACHE = {}
_NP_MOD = None


def _get_np():
    global _NP_MOD
    if _NP_MOD is None:
        import numpy as _np
        _NP_MOD = _np
    return _NP_MOD


def _unpack_resmlp_model(model):
    np = _get_np()
    members = model.get('ensemble_members') or []
    if not isinstance(members, list) or not members:
        raise ValueError('Nonlinear ensemble model missing ensemble_members')
    d_dim = len(model['weights'])
    cache_key = (
        str(model.get('version') or ''),
        id(members),
        len(members),
        d_dim,
        float(model['intercept']),
        float(members[0].get('b_out', 0.0)),
        float(members[-1].get('alpha_skip', 1.0)),
    )
    packed = _RESMLP_PACK_CACHE.get(cache_key)
    if packed is not None:
        return packed

    w_lin = np.asarray(model['weights'], dtype=np.float64)
    mean_a = np.asarray(model['mean'], dtype=np.float64)
    scale_a = np.asarray(model['scale'], dtype=np.float64)
    intercept_f = float(model['intercept'])
    if (
        w_lin.shape != (d_dim,)
        or mean_a.shape != (d_dim,)
        or scale_a.shape != (d_dim,)
        or not (np.all(np.isfinite(w_lin)) and np.all(np.isfinite(mean_a)) and np.all(np.isfinite(scale_a)) and math.isfinite(intercept_f))
    ):
        raise ValueError('Model and features must be finite')
    if np.any(scale_a <= 0.0):
        raise ValueError('Invalid feature scaling')

    w1_list, b1_list, w2_list, b2_list, wo_list, bo_list, as_list = [], [], [], [], [], [], []
    for m in members:
        w1 = np.asarray(m['W1'], dtype=np.float64)
        b1 = np.asarray(m['b1'], dtype=np.float64).reshape(-1)
        w2 = np.asarray(m['W2'], dtype=np.float64)
        b2 = np.asarray(m['b2'], dtype=np.float64).reshape(-1)
        wo = np.asarray(m['W_out'], dtype=np.float64).reshape(-1)
        bo = float(m['b_out'])
        a_sk = float(m.get('alpha_skip', 1.0))
        if (
            w1.ndim != 2 or w1.shape[1] != d_dim or b1.shape[0] != w1.shape[0]
            or w2.ndim != 2 or w2.shape[1] != w1.shape[0] or b2.shape[0] != w2.shape[0]
            or wo.shape[0] != w2.shape[0]
        ):
            raise ValueError('Ensemble member weight shape mismatch')
        if not (
            np.all(np.isfinite(w1)) and np.all(np.isfinite(b1))
            and np.all(np.isfinite(w2)) and np.all(np.isfinite(b2))
            and np.all(np.isfinite(wo)) and math.isfinite(bo) and math.isfinite(a_sk)
        ):
            raise ValueError('Ensemble member weights must be finite')
        w1_list.append(w1)
        b1_list.append(b1)
        w2_list.append(w2)
        b2_list.append(b2)
        wo_list.append(wo)
        bo_list.append(bo)
        as_list.append(a_sk)

    w1_s = np.ascontiguousarray(np.stack(w1_list, axis=0), dtype=np.float32)
    b1_s = np.ascontiguousarray(np.stack(b1_list, axis=0), dtype=np.float32)
    w2_s = np.ascontiguousarray(np.stack(w2_list, axis=0), dtype=np.float32)
    b2_s = np.ascontiguousarray(np.stack(b2_list, axis=0), dtype=np.float32)
    wo_s = np.ascontiguousarray(np.stack(wo_list, axis=0), dtype=np.float32)
    bo_s = np.ascontiguousarray(np.asarray(bo_list, dtype=np.float32))
    as_s = np.ascontiguousarray(np.asarray(as_list, dtype=np.float32))
    m_cnt, h1_dim, _ = w1_s.shape
    h2_dim = w2_s.shape[1]
    w1_flat = np.ascontiguousarray(w1_s.reshape(m_cnt * h1_dim, d_dim))
    b1_flat = np.ascontiguousarray(b1_s.reshape(m_cnt * h1_dim))
    w2_blk = np.zeros((m_cnt * h2_dim, m_cnt * h1_dim), dtype=np.float32)
    for mi in range(m_cnt):
        w2_blk[mi * h2_dim:(mi + 1) * h2_dim, mi * h1_dim:(mi + 1) * h1_dim] = w2_s[mi]
    b2_flat = np.ascontiguousarray(b2_s.reshape(m_cnt * h2_dim))
    wo_mean_flat = np.ascontiguousarray(wo_s.reshape(m_cnt * h2_dim) / float(m_cnt))
    bo_mean = float(bo_s.mean())
    as_mean = float(as_s.mean())
    inv_scale_a = np.ascontiguousarray((1.0 / scale_a).astype(np.float32))
    pa = float(model['platt_a']) if ('platt_a' in model and 'platt_b' in model) else None
    pb = float(model['platt_b']) if ('platt_a' in model and 'platt_b' in model) else None
    if pa is not None and not (math.isfinite(pa) and math.isfinite(pb)):
        raise ValueError('Model and features must be finite')

    packed = (
        d_dim,
        w_lin.astype(np.float32),
        intercept_f,
        mean_a.astype(np.float32),
        scale_a.astype(np.float32),
        w1_s,
        b1_s,
        w2_s,
        b2_s,
        wo_s,
        bo_s,
        as_s,
        w1_flat,
        b1_flat,
        w2_blk,
        b2_flat,
        wo_mean_flat,
        bo_mean,
        as_mean,
        inv_scale_a,
        pa,
        pb,
    )
    if len(_RESMLP_PACK_CACHE) >= 16:
        _RESMLP_PACK_CACHE.clear()
    _RESMLP_PACK_CACHE[cache_key] = packed
    return packed


def _resmlp_raw_logits_batch_np(x_std, w_lin, intercept_f, w1_s, b1_s, w2_s, b2_s, wo_s, bo_s, as_s):
    import numpy as np
    # x_std: (N, D) -> returns (N,) mean ensemble raw logits
    z_lin = intercept_f + (x_std @ w_lin)
    # (M, H1, D) x (N, D) -> (M, N, H1)
    u1 = np.einsum('mhd,nd->mnh', w1_s, x_std) + b1_s[:, None, :]
    h1 = u1 / (1.0 + np.exp(-np.clip(u1, -30.0, 30.0)))
    # (M, H2, H1) x (M, N, H1) -> (M, N, H2)
    u2 = np.einsum('mkh,mnh->mnk', w2_s, h1) + b2_s[:, None, :]
    h2 = u2 / (1.0 + np.exp(-np.clip(u2, -30.0, 30.0)))
    # (M, H2) . (M, N, H2) -> (M, N)
    mlp_out = np.einsum('mk,mnk->mn', wo_s, h2) + bo_s[:, None]
    logits_m = as_s[:, None] * z_lin[None, :] + mlp_out
    return np.mean(logits_m, axis=0)


def _fit_ridge_logistic_whitened(x, y, l2_reg=0.08):
    import numpy as np
    d_dim = x.shape[1]
    n_obs = float(len(y))
    w = np.zeros(d_dim, dtype=np.float64)
    intercept = 0.0
    for _ in range(35):
        logits = np.clip(x @ w + intercept, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        diff = (p - y) / n_obs
        grad_w = (x.T @ diff) + l2_reg * w
        grad_b = float(diff.sum())
        wt = np.maximum(p * (1.0 - p), 1e-5) / n_obs
        H_ww = (x.T * wt) @ x + l2_reg * np.eye(d_dim)
        H_wb_sum = (x.T * wt).sum(axis=1)
        H_bb = max(float(wt.sum()), 1e-6)
        H = np.block([[H_ww, H_wb_sum[:, None]], [H_wb_sum[None, :], np.array([[H_bb]])]])
        g = np.append(grad_w, grad_b)
        if float(np.max(np.abs(g))) < 1e-7:
            break
        try:
            step = np.linalg.solve(H + 1e-6 * np.eye(d_dim + 1), g)
            w -= step[:-1]
            intercept -= float(step[-1])
        except Exception:
            w -= 0.05 * grad_w
            intercept -= 0.05 * grad_b
    return w, float(intercept)


def _fit_platt_newton(raw_z, y_cal):
    import numpy as np
    raw_z_c = np.clip(np.asarray(raw_z, dtype=np.float64), -20.0, 20.0)
    y_c = np.asarray(y_cal, dtype=np.float64)
    if len(y_c) < 10 or len(set(y_c.tolist())) != 2:
        return 1.0, 0.0
    pa, pb = 1.0, 0.0
    n_cal = float(len(y_c))
    for _ in range(35):
        pz = 1.0 / (1.0 + np.exp(-np.clip(pa * raw_z_c + pb, -25.0, 25.0)))
        err = (pz - y_c) / n_cal
        ga = float(np.dot(raw_z_c, err)) + 0.02 * (pa - 1.0)
        gb = float(err.sum()) + 0.005 * pb
        if max(abs(ga), abs(gb)) < 1e-7:
            break
        wt_c = np.maximum(pz * (1.0 - pz), 1e-5) / n_cal
        haa = float(np.dot(raw_z_c * raw_z_c, wt_c)) + 0.02
        hab = float(np.dot(raw_z_c, wt_c))
        hbb = float(wt_c.sum()) + 0.005
        det = haa * hbb - hab * hab
        if det > 1e-9:
            pa -= (hbb * ga - hab * gb) / det
            pb -= (-hab * ga + haa * gb) / det
        else:
            pa -= 0.15 * ga
            pb -= 0.15 * gb
    return round(float(max(0.25, min(2.5, pa))), 6), round(float(max(-1.5, min(1.5, pb))), 6)


def _train_resmlp_members_torch(
    x_fit, y_fit, w_lin, b_lin, n_members, h1, h2, epochs, seed,
    device_req, batch_size, lr, weight_decay, dropout, stop_flag_path,
):
    import torch
    import torch.nn.functional as F
    import numpy as np

    use_cuda = (device_req == 'cuda') or (device_req == 'auto' and torch.cuda.is_available())
    if use_cuda and not torch.cuda.is_available():
        use_cuda = False
    dev = torch.device('cuda' if use_cuda else 'cpu')
    backend = 'torch_cuda' if use_cuda else 'torch_cpu'

    n_fit, d_dim = x_fit.shape
    n_tr = max(32, int(n_fit * 0.82))
    n_va = max(16, n_fit - n_tr)
    rng = np.random.default_rng(int(seed))

    # Build bagged 82% train / 18% OOB validation index matrices (M, n_tr) & (M, n_va)
    tr_idx_np = np.empty((n_members, n_tr), dtype=np.int64)
    va_idx_np = np.empty((n_members, n_va), dtype=np.int64)
    for m in range(n_members):
        perm = rng.permutation(n_fit)
        tr_idx_np[m] = perm[:n_tr]
        va_idx_np[m] = perm[n_tr:n_tr + n_va] if (n_fit - n_tr) >= n_va else perm[-n_va:]

    aborted = False
    members_out = []
    torch.manual_seed(int(seed))
    if use_cuda:
        torch.cuda.manual_seed_all(int(seed))

    x_t = y_t = z_lin_t = tr_idx_t = va_idx_t = None
    x_tr_g = y_tr_g = zl_tr_g = x_va = y_va = zl_va = None
    W1 = b1 = W2 = b2 = Wo = bo = alpha_skip = None
    try:
        x_t = torch.as_tensor(x_fit, dtype=torch.float32, device=dev)
        y_t = torch.as_tensor(y_fit, dtype=torch.float32, device=dev)
        w_lin_t = torch.as_tensor(w_lin, dtype=torch.float32, device=dev)
        z_lin_t = x_t @ w_lin_t + float(b_lin)
        tr_idx_t = torch.as_tensor(tr_idx_np, dtype=torch.long, device=dev)
        va_idx_t = torch.as_tensor(va_idx_np, dtype=torch.long, device=dev)
        # Pre-gather train & OOB val tensors once per fold (eliminates repeated gather kernels)
        x_tr_g = x_t[tr_idx_t]
        y_tr_g = y_t[tr_idx_t]
        zl_tr_g = z_lin_t[tr_idx_t]
        x_va = x_t[va_idx_t]
        y_va = y_t[va_idx_t]
        zl_va = z_lin_t[va_idx_t]

        # Xavier init for hidden layers, moderate init for residual output head
        s1 = math.sqrt(2.0 / (d_dim + h1))
        s2 = math.sqrt(2.0 / (h1 + h2))
        so = 0.25 / math.sqrt(max(h2, 1))
        W1 = (torch.randn((n_members, h1, d_dim), device=dev, dtype=torch.float32) * s1).requires_grad_(True)
        b1 = torch.zeros((n_members, h1), device=dev, dtype=torch.float32, requires_grad=True)
        W2 = (torch.randn((n_members, h2, h1), device=dev, dtype=torch.float32) * s2).requires_grad_(True)
        b2 = torch.zeros((n_members, h2), device=dev, dtype=torch.float32, requires_grad=True)
        Wo = (torch.randn((n_members, h2), device=dev, dtype=torch.float32) * so).requires_grad_(True)
        bo = torch.zeros((n_members,), device=dev, dtype=torch.float32, requires_grad=True)
        alpha_skip = torch.ones((n_members,), device=dev, dtype=torch.float32, requires_grad=True)

        params = [W1, b1, W2, b2, Wo, bo, alpha_skip]
        eff_epochs = max(5, int(epochs))
        eff_lr = float(lr) * (1.5 if n_tr < 2000 else 1.25)
        opt = torch.optim.AdamW(
            [
                {'params': [W1, W2, Wo], 'weight_decay': float(weight_decay)},
                {'params': [b1, b2, bo, alpha_skip], 'weight_decay': 0.0},
            ],
            lr=eff_lr,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=eff_epochs, eta_min=eff_lr * 0.1)
        if use_cuda:
            # Target ~8-12 GPU mini-batches/epoch to saturate RTX cores cleanly & keep every burst < 3s
            eff_bs = max(64, min(4096, max(int(batch_size), n_tr // 10) if n_tr >= 4096 else max(64, n_tr // 8)))
        else:
            eff_bs = max(32, min(int(batch_size), max(32, n_tr // 10)))

        best_val = [float('inf')] * n_members
        best_snap = [None] * n_members
        no_improve = [0] * n_members

        def _forward_batched(xb, zlb, train_mode):
            # xb: (M, B, D)
            u1 = torch.bmm(xb, W1.transpose(1, 2)) + b1.unsqueeze(1)
            h1_a = F.silu(u1)
            if train_mode and dropout > 0.0:
                h1_a = F.dropout(h1_a, p=float(dropout), training=True)
            u2 = torch.bmm(h1_a, W2.transpose(1, 2)) + b2.unsqueeze(1)
            h2_a = F.silu(u2)
            if train_mode and dropout > 0.0:
                h2_a = F.dropout(h2_a, p=float(dropout), training=True)
            mlp = torch.einsum('mbk,mk->mb', h2_a, Wo) + bo.unsqueeze(1)
            a_clamped = torch.clamp(alpha_skip, 0.25, 2.0).unsqueeze(1)
            return a_clamped * zlb + mlp

        for ep in range(eff_epochs):
            if stop_flag_path is not None and Path(stop_flag_path).exists():
                aborted = True
                break
            perm_b = torch.randperm(n_tr, device=dev)
            x_shuf = x_tr_g[:, perm_b, :]
            y_shuf = y_tr_g[:, perm_b]
            zl_shuf = zl_tr_g[:, perm_b]
            for start in range(0, n_tr, eff_bs):
                end = start + eff_bs
                xb = x_shuf[:, start:end, :]
                yb = y_shuf[:, start:end]
                zlb = zl_shuf[:, start:end]
                opt.zero_grad(set_to_none=True)
                logits = _forward_batched(xb, zlb, True)
                loss_per_m = F.binary_cross_entropy_with_logits(logits, yb, reduction='none').mean(dim=1)
                reg_a = 0.01 * ((alpha_skip - 1.0) ** 2)
                loss = (loss_per_m + reg_a).sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
            sched.step()

            with torch.no_grad():
                v_logits = _forward_batched(x_va, zl_va, False)
                v_loss_m = F.binary_cross_entropy_with_logits(v_logits, y_va, reduction='none').mean(dim=1).detach().cpu().tolist()
                all_done = True
                for m in range(n_members):
                    vl = float(v_loss_m[m])
                    if math.isfinite(vl) and vl < best_val[m] - 1e-5:
                        best_val[m] = vl
                        no_improve[m] = 0
                        best_snap[m] = (
                            W1[m].detach().cpu().numpy().copy(),
                            b1[m].detach().cpu().numpy().copy(),
                            W2[m].detach().cpu().numpy().copy(),
                            b2[m].detach().cpu().numpy().copy(),
                            Wo[m].detach().cpu().numpy().copy(),
                            float(bo[m].detach().cpu().item()),
                            float(max(0.25, min(2.0, alpha_skip[m].detach().cpu().item()))),
                        )
                    else:
                        no_improve[m] += 1
                    if no_improve[m] < 7:
                        all_done = False
                if all_done and ep >= 10:
                    break

        with torch.no_grad():
            for m in range(n_members):
                if best_snap[m] is not None:
                    w1_m, b1_m, w2_m, b2_m, wo_m, bo_m, as_m = best_snap[m]
                else:
                    w1_m = W1[m].detach().cpu().numpy()
                    b1_m = b1[m].detach().cpu().numpy()
                    w2_m = W2[m].detach().cpu().numpy()
                    b2_m = b2[m].detach().cpu().numpy()
                    wo_m = Wo[m].detach().cpu().numpy()
                    bo_m = float(bo[m].detach().cpu().item())
                    as_m = float(max(0.25, min(2.0, alpha_skip[m].detach().cpu().item())))
                members_out.append({
                    'W1': np.round(w1_m.astype(np.float64), 6).tolist(),
                    'b1': np.round(b1_m.astype(np.float64), 6).tolist(),
                    'W2': np.round(w2_m.astype(np.float64), 6).tolist(),
                    'b2': np.round(b2_m.astype(np.float64), 6).tolist(),
                    'W_out': np.round(wo_m.astype(np.float64), 6).tolist(),
                    'b_out': round(float(bo_m), 6),
                    'alpha_skip': round(float(as_m), 6),
                })
    finally:
        del x_t, y_t, z_lin_t, tr_idx_t, va_idx_t, x_tr_g, y_tr_g, zl_tr_g, x_va, y_va, zl_va, W1, b1, W2, b2, Wo, bo, alpha_skip
        if use_cuda:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
    return members_out, backend, aborted


def _train_resmlp_members_numpy(
    x_fit, y_fit, w_lin, b_lin, n_members, h1, h2, epochs, seed,
    batch_size, lr, weight_decay, dropout, stop_flag_path,
):
    import numpy as np

    n_fit, d_dim = x_fit.shape
    n_tr = max(32, int(n_fit * 0.82))
    z_lin_all = x_fit @ w_lin + float(b_lin)
    rng = np.random.default_rng(int(seed))
    eff_epochs = max(5, int(epochs))
    eff_bs = max(32, min(int(batch_size), max(32, n_tr // 10)))
    members_out = []
    aborted = False

    def _sig(u):
        return 1.0 / (1.0 + np.exp(-np.clip(u, -30.0, 30.0)))

    def _bce(logits, y):
        lc = np.clip(logits, -30.0, 30.0)
        return float(np.mean(np.maximum(lc, 0.0) - lc * y + np.log1p(np.exp(-np.abs(lc)))))

    for m in range(n_members):
        if stop_flag_path is not None and Path(stop_flag_path).exists():
            aborted = True
            break
        perm = rng.permutation(n_fit)
        tr_i = perm[:n_tr]
        va_i = perm[n_tr:] if n_tr < n_fit else perm[-max(16, n_fit // 5):]

        x_tr, y_tr, zl_tr = x_fit[tr_i], y_fit[tr_i], z_lin_all[tr_i]
        x_va, y_va, zl_va = x_fit[va_i], y_fit[va_i], z_lin_all[va_i]

        W1 = rng.normal(0.0, math.sqrt(2.0 / (d_dim + h1)), size=(h1, d_dim))
        b1 = np.zeros(h1, dtype=np.float64)
        W2 = rng.normal(0.0, math.sqrt(2.0 / (h1 + h2)), size=(h2, h1))
        b2 = np.zeros(h2, dtype=np.float64)
        Wo = rng.normal(0.0, 0.25 / math.sqrt(max(h2, 1)), size=(h2,))
        bo = 0.0
        a_sk = 1.0

        # AdamW state
        params = [W1, b1, W2, b2, Wo, np.array([bo]), np.array([a_sk])]
        m_adam = [np.zeros_like(p) for p in params]
        v_adam = [np.zeros_like(p) for p in params]
        step_t = 0
        best_val = float('inf')
        best_snap = None
        no_imp = 0

        for ep in range(eff_epochs):
            if stop_flag_path is not None and Path(stop_flag_path).exists():
                aborted = True
                break
            lr_ep = float(lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / eff_epochs)))
            bperm = rng.permutation(len(x_tr))
            for start in range(0, len(x_tr), eff_bs):
                idx = bperm[start:start + eff_bs]
                xb = x_tr[idx]
                yb = y_tr[idx]
                zlb = zl_tr[idx]
                bs = float(len(idx))

                u1 = xb @ params[0].T + params[1]
                s1 = _sig(u1)
                h1_a = u1 * s1
                if dropout > 0.0:
                    mask1 = (rng.random(h1_a.shape) >= dropout).astype(np.float64) / max(1.0 - dropout, 0.1)
                    h1_d = h1_a * mask1
                else:
                    mask1 = None
                    h1_d = h1_a

                u2 = h1_d @ params[2].T + params[3]
                s2 = _sig(u2)
                h2_a = u2 * s2
                if dropout > 0.0:
                    mask2 = (rng.random(h2_a.shape) >= dropout).astype(np.float64) / max(1.0 - dropout, 0.1)
                    h2_d = h2_a * mask2
                else:
                    mask2 = None
                    h2_d = h2_a

                a_val = float(max(0.25, min(2.0, params[6][0])))
                logits = a_val * zlb + (h2_d @ params[4]) + params[5][0]
                p_hat = _sig(logits)
                dz = (p_hat - yb) / bs

                g_wo = dz @ h2_d
                g_bo = np.array([float(np.sum(dz))])
                g_ask = np.array([float(np.dot(dz, zlb)) + 0.02 * (a_val - 1.0)])

                dh2 = np.outer(dz, params[4])
                if mask2 is not None:
                    dh2 *= mask2
                du2 = dh2 * (s2 * (1.0 + u2 * (1.0 - s2)))
                g_w2 = du2.T @ h1_d
                g_b2 = np.sum(du2, axis=0)

                dh1 = du2 @ params[2]
                if mask1 is not None:
                    dh1 *= mask1
                du1 = dh1 * (s1 * (1.0 + u1 * (1.0 - s1)))
                g_w1 = du1.T @ xb
                g_b1 = np.sum(du1, axis=0)

                grads = [g_w1, g_b1, g_w2, g_b2, g_wo, g_bo, g_ask]
                step_t += 1
                bc1 = 1.0 - 0.9 ** step_t
                bc2 = 1.0 - 0.999 ** step_t
                for pi, (p_arr, g_arr) in enumerate(zip(params, grads)):
                    g_c = np.clip(g_arr, -5.0, 5.0)
                    m_adam[pi] = 0.9 * m_adam[pi] + 0.1 * g_c
                    v_adam[pi] = 0.999 * v_adam[pi] + 0.001 * (g_c * g_c)
                    if pi in (0, 2, 4) and weight_decay > 0.0:
                        p_arr *= (1.0 - lr_ep * float(weight_decay))
                    p_arr -= lr_ep * (m_adam[pi] / bc1) / (np.sqrt(v_adam[pi] / bc2) + 1e-8)
                params[6][0] = max(0.25, min(2.0, float(params[6][0])))

            # OOB validation check
            u1_v = x_va @ params[0].T + params[1]
            h1_v = u1_v * _sig(u1_v)
            u2_v = h1_v @ params[2].T + params[3]
            h2_v = u2_v * _sig(u2_v)
            v_logits = float(params[6][0]) * zl_va + (h2_v @ params[4]) + float(params[5][0])
            vl = _bce(v_logits, y_va)
            if math.isfinite(vl) and vl < best_val - 1e-5:
                best_val = vl
                no_imp = 0
                best_snap = (
                    params[0].copy(), params[1].copy(),
                    params[2].copy(), params[3].copy(),
                    params[4].copy(), float(params[5][0]), float(params[6][0]),
                )
            else:
                no_imp += 1
                if no_imp >= 7 and ep >= 10:
                    break

        if best_snap is not None:
            w1_m, b1_m, w2_m, b2_m, wo_m, bo_m, as_m = best_snap
        else:
            w1_m, b1_m, w2_m, b2_m, wo_m = params[0], params[1], params[2], params[3], params[4]
            bo_m, as_m = float(params[5][0]), float(params[6][0])
        members_out.append({
            'W1': np.round(w1_m, 6).tolist(),
            'b1': np.round(b1_m, 6).tolist(),
            'W2': np.round(w2_m, 6).tolist(),
            'b2': np.round(b2_m, 6).tolist(),
            'W_out': np.round(wo_m, 6).tolist(),
            'b_out': round(float(bo_m), 6),
            'alpha_skip': round(float(as_m), 6),
        })
    return members_out, 'numpy_cpu', aborted


def train_nonlinear_10d_ensemble_torch(
    rows,
    n_members=5,
    hidden_dims=(48, 24),
    epochs=35,
    seed=42,
    device='auto',
    *,
    batch_size=512,
    lr=4e-3,
    weight_decay=1e-2,
    dropout=0.15,
    stop_flag_path=None,
    calibrate_platt=True,
):
    """
    DS-4: Trains a bagged Residual SiLU MLP ensemble (`10 -> h1 -> h2 -> 1`) anchored on a
    globally optimal Ridge Logistic linear skip connection with purged chronological Platt
    probability calibration.

    Uses lazy PyTorch (CUDA/CPU) when available and falls back cleanly to an identical
    pure-NumPy AdamW trainer when `torch` is absent (dual-venv parity).
    Serializes to pure JSON (`kind='gpu_resmlp_ensemble_10d'`) scored in pure NumPy < 0.05 ms.
    """
    import numpy as np

    if len(rows) < 120 or any(r.get('synthetic') or not r.get('observed') for r in rows):
        raise ValueError('At least 120 observed labeled samples required')
    all_x = np.asarray([r['features'] for r in rows], dtype=np.float64)
    all_y = np.asarray([float(r['net_return'] > 0) for r in rows], dtype=np.float64)
    if all_x.ndim != 2 or all_x.shape[1] != 10:
        raise ValueError('10-dimensional feature vectors required')
    if not np.isfinite(all_x).all() or len(set(all_y.tolist())) != 2:
        raise ValueError('Finite features and both outcome classes required')

    h_dims = tuple(int(v) for v in hidden_dims)
    if len(h_dims) != 2 or h_dims[0] < 4 or h_dims[1] < 4:
        raise ValueError('hidden_dims must be a 2-tuple of positive integers >= 4')
    h1, h2 = h_dims
    m_cnt = max(1, int(n_members))

    ordered_rows = (
        sorted(rows, key=lambda r: str(r.get('as_of') or ''))
        if rows and 'as_of' in rows[0]
        else list(rows)
    )
    fit_rows = list(ordered_rows)
    cal_rows = []
    if calibrate_platt and len(ordered_rows) >= 240:
        cal_n = max(40, len(ordered_rows) // 5)
        cand_fit = list(ordered_rows[:-cal_n])
        cand_cal = list(ordered_rows[-cal_n:])
        if cand_cal and 'as_of' in cand_cal[0] and cand_fit and 'label_end' in cand_fit[0]:
            cal_start = str(cand_cal[0].get('as_of') or '')
            cand_fit = [r for r in cand_fit if str(r.get('label_end') or '') < cal_start]
        if (
            len(cand_fit) >= 120
            and len({float(r['net_return'] > 0) for r in cand_fit}) == 2
            and cand_cal
        ):
            fit_rows = cand_fit
            cal_rows = cand_cal

    x_raw = np.asarray([r['features'] for r in fit_rows], dtype=np.float64)
    y_fit = np.asarray([float(r['net_return'] > 0) for r in fit_rows], dtype=np.float64)
    mean = x_raw.mean(axis=0)
    scale = np.maximum(x_raw.std(axis=0), 1e-5)
    x_fit = np.clip((x_raw - mean) / scale, -8.0, 8.0)

    w_lin, b_lin = _fit_ridge_logistic_whitened(x_fit, y_fit, l2_reg=0.08)

    dev_req = str(device or 'auto').strip().lower()
    use_torch = False
    if dev_req != 'numpy':
        try:
            import torch as _torch_check
            if isinstance(getattr(_torch_check, '__version__', None), str):
                use_torch = True
        except ImportError:
            use_torch = False

    if use_torch:
        members, backend, aborted = _train_resmlp_members_torch(
            x_fit, y_fit, w_lin, b_lin, m_cnt, h1, h2, epochs, seed,
            dev_req, batch_size, lr, weight_decay, dropout, stop_flag_path,
        )
    else:
        members, backend, aborted = _train_resmlp_members_numpy(
            x_fit, y_fit, w_lin, b_lin, m_cnt, h1, h2, epochs, seed,
            batch_size, lr, weight_decay, dropout, stop_flag_path,
        )

    if not members:
        # Aborted before first member completed — synthesize zero-residual identity skip member
        members = [{
            'W1': np.zeros((h1, 10), dtype=np.float64).tolist(),
            'b1': np.zeros(h1, dtype=np.float64).tolist(),
            'W2': np.zeros((h2, h1), dtype=np.float64).tolist(),
            'b2': np.zeros(h2, dtype=np.float64).tolist(),
            'W_out': np.zeros(h2, dtype=np.float64).tolist(),
            'b_out': 0.0,
            'alpha_skip': 1.0,
        }]

    platt_a, platt_b = 1.0, 0.0
    if cal_rows:
        x_cal_raw = np.asarray([r['features'] for r in cal_rows], dtype=np.float64)
        x_cal = np.clip((x_cal_raw - mean) / scale, -8.0, 8.0)
        y_cal = np.asarray([float(r['net_return'] > 0) for r in cal_rows], dtype=np.float64)
        w1_s = np.stack([np.asarray(m['W1'], dtype=np.float64) for m in members], axis=0)
        b1_s = np.stack([np.asarray(m['b1'], dtype=np.float64) for m in members], axis=0)
        w2_s = np.stack([np.asarray(m['W2'], dtype=np.float64) for m in members], axis=0)
        b2_s = np.stack([np.asarray(m['b2'], dtype=np.float64) for m in members], axis=0)
        wo_s = np.stack([np.asarray(m['W_out'], dtype=np.float64) for m in members], axis=0)
        bo_s = np.asarray([float(m['b_out']) for m in members], dtype=np.float64)
        as_s = np.asarray([float(m['alpha_skip']) for m in members], dtype=np.float64)
        raw_z = _resmlp_raw_logits_batch_np(x_cal, w_lin, b_lin, w1_s, b1_s, w2_s, b2_s, wo_s, bo_s, as_s)
        platt_a, platt_b = _fit_platt_newton(raw_z, y_cal)

    train_end = max(str(r.get('label_end') or r.get('as_of') or '') for r in rows)
    model = {
        'kind': 'gpu_resmlp_ensemble_10d',
        'weights': [round(float(v), 6) for v in w_lin.tolist()],
        'intercept': round(float(b_lin), 6),
        'mean': [round(float(v), 6) for v in mean.tolist()],
        'scale': [round(float(v), 6) for v in scale.tolist()],
        'platt_a': float(platt_a),
        'platt_b': float(platt_b),
        'hidden_dims': [int(h1), int(h2)],
        'n_members': len(members),
        'ensemble_members': members,
        'train_end': train_end,
        'samples': len(rows),
        'fit_samples': len(fit_rows),
        'calibration_samples': len(cal_rows),
        'backend': backend,
        'aborted_by_stop_flag': bool(aborted),
        'cpcv_brier': None,
        'cpcv_top_decile_net_return': None,
        'status': 'research',
    }
    model['version'] = hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()[:16]
    return model


def check_pilot_admission(
    eval_report,
    *,
    min_forward_rows=20,
    min_holdout_signals=5,
    max_brier=0.255,
    min_brier_improvement=0.0005,
    require_locked_forward_comparator=True,
):
    """Canonical pilot admission contract shared by `research.py` and `quant_worker.py` (Finding #14 / R1-R2).

    Enforces:
      1. Untouched forward OOS rows >= `min_forward_rows` (default 20).
      2. Predeclared minimum executable policy-threshold decisions (`forward_oos_signals >= min_holdout_signals`,
         default >= 5 at the actual `0.60` cutoff after costs!) — NEVER promotes with 0 policy trades
         even when CPCV Brier or top-decile rank diagnostics look strong!
      3. Positive forward policy-threshold net mean return (`forward_oos_mean_net_return > 0.0`,
         NEVER substituting top-decile rank return when `forward_oos_signals == 0`).
      4. Non-degrading forward OOS Brier (`<= max_brier`) AND locked incumbent/comparator improvement
         on identical forward OOS rows (`challenger_brier < incumbent_brier - min_brier_improvement`).
      5. Non-aborted run and finite non-degrading CPCV diagnostics when present.
    """
    rep = eval_report if isinstance(eval_report, dict) else {}

    def _fin(v):
        if v is None or isinstance(v, bool):
            return None
        try:
            fv = float(v)
            return fv if math.isfinite(fv) else None
        except (TypeError, ValueError):
            return None

    min_rows = max(1, int(min_forward_rows))
    min_sigs = max(1, int(min_holdout_signals))
    aborted = bool(rep.get('aborted_by_stop_flag'))

    fwd_rows = int(rep.get('forward_oos_unique_rows') if rep.get('forward_oos_unique_rows') is not None else (rep.get('forward_oos_rows') or 0))
    fwd_signals = int(rep.get('forward_oos_signals') if rep.get('forward_oos_signals') is not None else (rep.get('holdout_signals') or 0))
    fwd_brier = _fin(rep.get('forward_oos_brier'))
    fwd_mean_ret = _fin(rep.get('forward_oos_mean_net_return'))
    fwd_lin_brier = _fin(rep.get('linear_forward_oos_brier'))
    cpcv_brier = _fin(rep.get('cpcv_brier'))
    top_dec_ret = _fin(rep.get('cpcv_top_decile_net_return'))
    locked_cmp = rep.get('incumbent_locked_comparison')

    has_locked_forward_comparator = False
    comparison_protocol = 'missing_locked_forward_comparator'
    challenger_cmp_brier = fwd_brier if fwd_brier is not None else cpcv_brier
    active_brier = None

    if isinstance(locked_cmp, dict):
        ch_lb = _fin(locked_cmp.get('challenger_brier'))
        inc_lb = _fin(locked_cmp.get('incumbent_brier'))
        locked_is_fwd = bool(locked_cmp.get('forward_oos', True))
        locked_proto = str(locked_cmp.get('protocol') or 'locked_identical_oos')
        locked_n = int(
            locked_cmp.get('locked_row_count')
            if locked_cmp.get('locked_row_count') is not None
            else (locked_cmp.get('comparison_sample_count') or fwd_rows)
        )
        if (
            ch_lb is not None
            and inc_lb is not None
            and locked_is_fwd
            and locked_proto != 'cpcv_diagnostic_only'
            and fwd_rows >= min_rows
            and locked_n >= min_rows
        ):
            has_locked_forward_comparator = True
            comparison_protocol = locked_proto
            challenger_cmp_brier = ch_lb
            active_brier = inc_lb

    if not has_locked_forward_comparator and fwd_brier is not None and fwd_lin_brier is not None and fwd_rows >= min_rows:
        has_locked_forward_comparator = True
        comparison_protocol = 'locked_forward_oos_vs_linear'
        challenger_cmp_brier = fwd_brier
        active_brier = fwd_lin_brier

    reasons = []
    if aborted:
        reasons.append('aborted_by_stop_flag')
    if fwd_rows < min_rows:
        reasons.append(f'insufficient_forward_oos_rows:{fwd_rows}<{min_rows}')
    if fwd_signals <= 0:
        reasons.append('empty_forward_policy_trade_ledger')
    elif fwd_signals < min_sigs:
        reasons.append(f'insufficient_forward_policy_signals:{fwd_signals}<{min_sigs}')
    if fwd_brier is None or fwd_brier > float(max_brier):
        reasons.append('forward_oos_brier_exceeded')
    if fwd_mean_ret is None or fwd_mean_ret <= 0.0:
        reasons.append('forward_oos_policy_net_return_nonpositive')
    if require_locked_forward_comparator and not has_locked_forward_comparator:
        reasons.append('missing_locked_forward_incumbent_comparison')
    if has_locked_forward_comparator:
        if challenger_cmp_brier is None or active_brier is None or challenger_cmp_brier >= (active_brier - float(min_brier_improvement)):
            reasons.append('failed_locked_incumbent_brier_gate')
        if challenger_cmp_brier is None or challenger_cmp_brier > float(max_brier):
            reasons.append('challenger_cmp_brier_exceeded')
    if cpcv_brier is not None and cpcv_brier > float(max_brier):
        reasons.append('cpcv_brier_exceeded')
    if top_dec_ret is not None and top_dec_ret <= 0.0:
        reasons.append('cpcv_top_decile_nonpositive')

    pilot_eligible = (len(reasons) == 0)
    return {
        'pilot_eligible': pilot_eligible,
        'status': 'pilot_eligible' if pilot_eligible else 'shadow',
        'rejection_reason': reasons[0] if reasons else None,
        'rejection_reasons': reasons,
        'comparison_protocol': comparison_protocol,
        'challenger_cmp_brier': round(challenger_cmp_brier, 6) if challenger_cmp_brier is not None else None,
        'active_brier': round(active_brier, 6) if active_brier is not None else None,
        'forward_oos_unique_rows': fwd_rows,
        'forward_oos_signals': fwd_signals,
        'forward_oos_brier': round(fwd_brier, 6) if fwd_brier is not None else None,
        'forward_oos_mean_net_return': round(fwd_mean_ret, 6) if fwd_mean_ret is not None else None,
        'min_forward_rows': min_rows,
        'min_holdout_signals': min_sigs,
        'has_locked_forward_comparator': has_locked_forward_comparator,
    }


def evaluate_cpcv_nonlinear(
    rows,
    n_splits=5,
    embargo_sessions=5,
    cost_bps=20,
    *,
    n_members=5,
    hidden_dims=(48, 24),
    epochs=35,
    seed=42,
    device='auto',
    stop_flag_path=None,
    lock_root=None,
    lock_caller='quant_meta_train',
    inter_fold_yield_s=0.06,
    entry_threshold=0.60,
    universe_symbols=None,
    incumbent_model=None,
    min_forward_rows=20,
    min_holdout_signals=5,
):
    """
    DS-4 / R2: Combinatorial Purged Cross-Validation (CPCV) diagnostic plus
    strictly forward chronological walk-forward OOS evaluation for the 10-factor
    GPU ResMLP ensemble vs linear Ridge logistic baseline on identical OOS rows.

    - CPCV aggregates each unique (as_of, symbol) ONCE across test folds and reports
      cpcv_brier, cpcv_top_decile_mean, cpcv_unique_rows, cpcv_scored_predictions,
      cpcv_folds, and trial_count separately from strictly forward walk-forward OOS metrics.
    - Never exports 4x-repeated CPCV predictions as walk_forward_signals or walk_forward_mean.
    - When `incumbent_model` is provided, compares challenger vs incumbent on the exact same
      locked OOS rows (never comparing across different periods/protocols).
    """
    from itertools import combinations
    import time as _time
    import numpy as np

    if cost_bps < 0 or int(n_splits) < 2:
        raise ValueError('Invalid CPCV configuration')
    if len(rows) < 200 or any(r.get('synthetic') or not r.get('observed') for r in rows):
        raise ValueError('At least 200 observed labeled observations required for CPCV')

    ordered = sorted(rows, key=lambda r: (str(r.get('as_of') or ''), str(r.get('symbol') or '')))
    digest_info = compute_dataset_digest(ordered, universe_symbols=universe_symbols)
    dates = sorted({str(r['as_of']) for r in ordered})
    s_cnt = int(n_splits)
    if len(dates) < max(s_cnt * 3, 15):
        raise ValueError(f'At least {max(s_cnt * 3, 15)} distinct observation sessions required for CPCV')

    # Partition chronological dates into S contiguous blocks
    blocks = []
    for k in range(s_cnt):
        i0 = (k * len(dates)) // s_cnt
        i1 = ((k + 1) * len(dates)) // s_cnt
        blocks.append((i0, i1, dates[i0:i1]))

    def _build_split(test_block_indices):
        test_date_set = set()
        embargo_date_set = set()
        test_ranges = []
        for bi in test_block_indices:
            i0, i1, b_dates = blocks[bi]
            if not b_dates:
                continue
            test_date_set.update(b_dates)
            test_ranges.append((b_dates[0], b_dates[-1]))
            emb_end = min(len(dates), i1 + max(0, int(embargo_sessions)))
            for ed_i in range(i1, emb_end):
                embargo_date_set.add(dates[ed_i])
        test_rows = []
        train_rows = []
        for r in ordered:
            d_asof = str(r['as_of'])
            d_end = str(r.get('label_end') or d_asof)
            if d_asof in test_date_set:
                test_rows.append(r)
                continue
            if d_asof in embargo_date_set:
                continue
            overlaps = any((d_asof <= t_hi and d_end >= t_lo) for (t_lo, t_hi) in test_ranges)
            if not overlaps:
                train_rows.append(r)
        return train_rows, test_rows

    # Prefer true Combinatorial Purged CV C(S, 2) when splits retain >= 120 purged training samples
    cand_combos = list(combinations(range(s_cnt), 2)) if s_cnt >= 4 else [(k,) for k in range(s_cnt)]
    splits_to_run = []
    for combo in cand_combos:
        tr, te = _build_split(combo)
        if len(tr) >= 120 and len(te) >= 10 and len({float(r['net_return'] > 0) for r in tr}) == 2:
            splits_to_run.append((combo, tr, te))
    if not splits_to_run and s_cnt >= 4:
        for k in range(s_cnt):
            tr, te = _build_split((k,))
            if len(tr) >= 120 and len(te) >= 10 and len({float(r['net_return'] > 0) for r in tr}) == 2:
                splits_to_run.append(((k,), tr, te))
    if not splits_to_run:
        raise ValueError('No valid purged/embargoed CPCV folds with sufficient training samples')

    # Fold-level raw pools (kept purely as diagnostic count) + unique (as_of, symbol) aggregators
    oos_preds_raw = []
    oos_labels_raw = []
    unique_nl_preds = {}
    unique_lin_preds = {}
    unique_meta = {}
    unique_row_ref = {}
    folds_done = 0
    aborted = False
    cost_dec = float(cost_bps) / 10000.0
    thr = float(entry_threshold)

    def _fit_with_optional_lock(tr_sub, seed_sub):
        if lock_root is None:
            return train_nonlinear_10d_ensemble_torch(
                tr_sub,
                n_members=n_members,
                hidden_dims=hidden_dims,
                epochs=epochs,
                seed=seed_sub,
                device=device,
                stop_flag_path=stop_flag_path,
                calibrate_platt=True,
            )
        from .locking import cuda_gpu_burst_lock
        with cuda_gpu_burst_lock(lock_root, timeout=90.0, caller=str(lock_caller)) as gpu_acq:
            eff_dev = device if (gpu_acq or str(device).lower() != 'cuda') else 'cpu'
            return train_nonlinear_10d_ensemble_torch(
                tr_sub,
                n_members=n_members,
                hidden_dims=hidden_dims,
                epochs=epochs,
                seed=seed_sub,
                device=eff_dev,
                stop_flag_path=stop_flag_path,
                calibrate_platt=True,
            )

    def _score_resmlp_batch(fold_model, te_rows):
        packed_f = _unpack_resmlp_model(fold_model)
        w_lin, int_f, mean_a, scale_a = packed_f[1], packed_f[2], packed_f[3], packed_f[4]
        w1_s, b1_s, w2_s, b2_s, wo_s, bo_s, as_s = packed_f[5], packed_f[6], packed_f[7], packed_f[8], packed_f[9], packed_f[10], packed_f[11]
        x_te = np.asarray([r['features'] for r in te_rows], dtype=np.float32)
        x_te_std = np.clip((x_te - mean_a) / scale_a, -8.0, 8.0)
        z_te = _resmlp_raw_logits_batch_np(x_te_std, w_lin, int_f, w1_s, b1_s, w2_s, b2_s, wo_s, bo_s, as_s)
        pa = float(fold_model.get('platt_a', 1.0))
        pb = float(fold_model.get('platt_b', 0.0))
        return 1.0 / (1.0 + np.exp(-np.clip(pa * z_te + pb, -30.0, 30.0)))

    for fold_idx, (_combo, tr_rows, te_rows) in enumerate(splits_to_run):
        if stop_flag_path is not None and Path(stop_flag_path).exists():
            aborted = True
            break
        if fold_idx > 0 and lock_root is not None and float(inter_fold_yield_s) > 0.0:
            _time.sleep(max(0.05, float(inter_fold_yield_s)))
        fold_model = _fit_with_optional_lock(tr_rows, int(seed) + fold_idx * 31)
        if fold_model.get('aborted_by_stop_flag'):
            aborted = True
            break

        try:
            lin_model = train_baseline(tr_rows, seed=int(seed) + fold_idx * 31, calibrate_platt=True)
        except Exception:
            lin_model = None

        p_te = _score_resmlp_batch(fold_model, te_rows)

        for r, p_val in zip(te_rows, p_te.tolist()):
            y_val = 1.0 if float(r['net_return']) > 0.0 else 0.0
            nr = (float(r['gross_return']) - cost_dec) if 'gross_return' in r else float(r['net_return'])
            oos_preds_raw.append(float(p_val))
            oos_labels_raw.append(y_val)
            row_key = (str(r.get('as_of') or ''), str(r.get('symbol') or ''))
            unique_nl_preds.setdefault(row_key, []).append(float(p_val))
            unique_meta[row_key] = (y_val, nr)
            unique_row_ref[row_key] = r
            if lin_model is not None:
                unique_lin_preds.setdefault(row_key, []).append(float(predict(lin_model, r['features'])))
        folds_done += 1

    if not unique_nl_preds:
        raise ValueError('CPCV produced zero out-of-sample predictions')

    # Aggregate each unique (as_of, symbol) ONCE across CPCV folds (eliminating 4x overlap inflation)
    unique_keys = sorted(unique_nl_preds.keys())
    u_nl_probs = [float(statistics.mean(unique_nl_preds[k])) for k in unique_keys]
    u_labels = [unique_meta[k][0] for k in unique_keys]
    u_net_rets = [unique_meta[k][1] for k in unique_keys]

    cpcv_unique_rows = len(unique_keys)
    cpcv_scored_predictions = len(oos_preds_raw)
    cpcv_brier = float(statistics.mean((p - y) ** 2 for p, y in zip(u_nl_probs, u_labels)))
    cpcv_raw_pooled_brier = float(statistics.mean((p - y) ** 2 for p, y in zip(oos_preds_raw, oos_labels_raw)))
    k_top = max(1, int(math.ceil(0.10 * cpcv_unique_rows)))
    order_nl = sorted(range(cpcv_unique_rows), key=lambda i: u_nl_probs[i], reverse=True)[:k_top]
    cpcv_top_decile_net_return = float(statistics.mean(u_net_rets[i] for i in order_nl))

    linear_cpcv_brier = None
    linear_top_decile = None
    if len(unique_lin_preds) == cpcv_unique_rows:
        u_lin_probs = [float(statistics.mean(unique_lin_preds[k])) for k in unique_keys]
        linear_cpcv_brier = float(statistics.mean((p - y) ** 2 for p, y in zip(u_lin_probs, u_labels)))
        order_lin = sorted(range(cpcv_unique_rows), key=lambda i: u_lin_probs[i], reverse=True)[:k_top]
        linear_top_decile = float(statistics.mean(u_net_rets[i] for i in order_lin))

    # Strictly Forward Chronological Walk-Forward OOS Evaluation (past blocks ONLY predict future blocks!)
    fwd_unique = {}
    fwd_lin_unique = {}
    fwd_folds_done = 0
    for bi in range(1, s_cnt):
        if aborted or (stop_flag_path is not None and Path(stop_flag_path).exists()):
            aborted = True
            break
        b_i0, _b_i1, b_dates = blocks[bi]
        if not b_dates:
            continue
        te_start = b_dates[0]
        te_date_set = set(b_dates)
        # Strictly causal past-only training set with purge/embargo before te_start
        emb_cutoff_idx = max(0, b_i0 - max(0, int(embargo_sessions)))
        max_train_date = dates[emb_cutoff_idx - 1] if emb_cutoff_idx > 0 else ''
        tr_fwd = [
            r for r in ordered
            if str(r['as_of']) <= max_train_date and str(r.get('label_end') or r['as_of']) < te_start
        ]
        te_fwd = [r for r in ordered if str(r['as_of']) in te_date_set]
        if len(tr_fwd) < 120 or len(te_fwd) < 10 or len({float(r['net_return'] > 0) for r in tr_fwd}) != 2:
            continue
        if lock_root is not None and float(inter_fold_yield_s) > 0.0:
            _time.sleep(max(0.05, float(inter_fold_yield_s)))
        fwd_model = _fit_with_optional_lock(tr_fwd, int(seed) + 1000 + bi * 37)
        if fwd_model.get('aborted_by_stop_flag'):
            aborted = True
            break
        try:
            fwd_lin = train_baseline(tr_fwd, seed=int(seed) + 1000 + bi * 37, calibrate_platt=True)
        except Exception:
            fwd_lin = None
        p_fwd = _score_resmlp_batch(fwd_model, te_fwd)
        for r, p_val in zip(te_fwd, p_fwd.tolist()):
            rk = (str(r.get('as_of') or ''), str(r.get('symbol') or ''))
            if rk not in fwd_unique:
                y_val = 1.0 if float(r['net_return']) > 0.0 else 0.0
                nr = (float(r['gross_return']) - cost_dec) if 'gross_return' in r else float(r['net_return'])
                fwd_unique[rk] = (float(p_val), y_val, nr)
                if fwd_lin is not None:
                    fwd_lin_unique[rk] = float(predict(fwd_lin, r['features']))
        fwd_folds_done += 1

    fwd_keys = sorted(fwd_unique.keys())
    forward_oos_unique_rows = len(fwd_keys)
    forward_oos_sessions = len({k[0] for k in fwd_keys})
    if fwd_keys:
        f_probs = [fwd_unique[k][0] for k in fwd_keys]
        f_labels = [fwd_unique[k][1] for k in fwd_keys]
        f_rets = [fwd_unique[k][2] for k in fwd_keys]
        forward_oos_brier = float(statistics.mean((p - y) ** 2 for p, y in zip(f_probs, f_labels)))
        f_sig_rets = [nr for p, nr in zip(f_probs, f_rets) if p >= thr]
        forward_oos_signals = len(f_sig_rets)
        forward_oos_mean_net_return = float(statistics.mean(f_sig_rets)) if f_sig_rets else None
        f_k_top = max(1, int(math.ceil(0.10 * len(f_probs))))
        f_order = sorted(range(len(f_probs)), key=lambda i: f_probs[i], reverse=True)[:f_k_top]
        forward_oos_top_decile_mean = float(statistics.mean(f_rets[i] for i in f_order))
        linear_forward_oos_brier = (
            float(statistics.mean((fwd_lin_unique[k] - fwd_unique[k][1]) ** 2 for k in fwd_keys))
            if len(fwd_lin_unique) == len(fwd_keys)
            else None
        )
    else:
        forward_oos_brier = None
        forward_oos_signals = 0
        forward_oos_mean_net_return = None
        forward_oos_top_decile_mean = None
        linear_forward_oos_brier = None

    incumbent_locked_comparison = None
    if isinstance(incumbent_model, dict) and incumbent_model.get('weights'):
        # Finding #14: NEVER conflate CPCV rows with untouched forward OOS rows!
        # Only claim `locked_identical_oos` (`forward_oos=True`) when forward OOS keys exist.
        has_fwd_locked = bool(fwd_keys)
        locked_keys = fwd_keys if has_fwd_locked else unique_keys
        locked_inc_preds = []
        locked_ch_preds = []
        locked_lbls = []
        try:
            for rk in locked_keys:
                row_obj = unique_row_ref.get(rk)
                if row_obj is None:
                    continue
                locked_inc_preds.append(float(predict(incumbent_model, row_obj['features'])))
                if has_fwd_locked and rk in fwd_unique:
                    locked_ch_preds.append(fwd_unique[rk][0])
                    locked_lbls.append(fwd_unique[rk][1])
                else:
                    locked_ch_preds.append(float(statistics.mean(unique_nl_preds[rk])))
                    locked_lbls.append(unique_meta[rk][0])
            if locked_lbls:
                ch_lb = float(statistics.mean((p - y) ** 2 for p, y in zip(locked_ch_preds, locked_lbls)))
                inc_lb = float(statistics.mean((p - y) ** 2 for p, y in zip(locked_inc_preds, locked_lbls)))
                incumbent_locked_comparison = {
                    'protocol': 'locked_identical_oos' if has_fwd_locked else 'cpcv_diagnostic_only',
                    'forward_oos': bool(has_fwd_locked),
                    'locked_identical_oos': bool(has_fwd_locked),
                    'locked_row_count': len(locked_lbls),
                    'comparison_sample_count': len(locked_lbls),
                    'challenger_brier': round(ch_lb, 6),
                    'incumbent_brier': round(inc_lb, 6),
                    'brier_delta': round(ch_lb - inc_lb, 6),
                    'incumbent_version': incumbent_model.get('version'),
                }
        except Exception:
            incumbent_locked_comparison = None

    if lock_root is not None and float(inter_fold_yield_s) > 0.0:
        _time.sleep(max(0.05, float(inter_fold_yield_s)))
    final_model = _fit_with_optional_lock(ordered, seed)
    if final_model.get('aborted_by_stop_flag'):
        aborted = True
    trial_count = int((folds_done + fwd_folds_done) * max(1, int(n_members)))
    final_model['cpcv_brier'] = round(cpcv_brier, 6)
    final_model['cpcv_top_decile_mean'] = round(cpcv_top_decile_net_return, 6)
    final_model['cpcv_top_decile_net_return'] = round(cpcv_top_decile_net_return, 6)
    final_model['cpcv_unique_rows'] = int(cpcv_unique_rows)
    final_model['cpcv_scored_predictions'] = int(cpcv_scored_predictions)
    final_model['cpcv_folds'] = int(folds_done)
    final_model['trial_count'] = trial_count
    # R2: Strictly separate forward walk-forward OOS metrics from CPCV diagnostics!
    final_model['walk_forward_brier'] = round(forward_oos_brier, 6) if forward_oos_brier is not None else None
    final_model['walk_forward_mean_net_return'] = (
        round(forward_oos_mean_net_return, 6) if forward_oos_mean_net_return is not None else None
    )
    final_model['walk_forward_signals'] = int(forward_oos_signals)
    final_model['forward_oos_unique_rows'] = int(forward_oos_unique_rows)
    final_model['forward_oos_sessions'] = int(forward_oos_sessions)
    final_model['forward_oos_top_decile_mean'] = (
        round(forward_oos_top_decile_mean, 6) if forward_oos_top_decile_mean is not None else None
    )
    final_model['evaluation_protocol'] = 'cpcv_diagnostic_plus_forward_oos'
    final_model['cohort_id'] = digest_info['cohort_id']
    final_model['dataset_sha256'] = digest_info['dataset_sha256']
    final_model['feature_schema_version'] = digest_info['feature_schema_version']
    final_model['code_hash'] = digest_info['code_hash']
    final_model['decision_universe_hash'] = digest_info['decision_universe_hash']
    final_model['execution_mark_convention'] = EXECUTION_MARK_CONVENTION
    final_model.pop('version', None)
    final_model['version'] = hashlib.sha256(json.dumps(final_model, sort_keys=True).encode()).hexdigest()[:16]

    report_out = {
        'model': final_model,
        'evaluation_protocol': 'cpcv_diagnostic_plus_forward_oos',
        'cpcv_brier': round(cpcv_brier, 6),
        'cpcv_raw_pooled_brier': round(cpcv_raw_pooled_brier, 6),
        'cpcv_top_decile_mean': round(cpcv_top_decile_net_return, 6),
        'cpcv_top_decile_net_return': round(cpcv_top_decile_net_return, 6),
        'cpcv_unique_rows': int(cpcv_unique_rows),
        'cpcv_scored_predictions': int(cpcv_scored_predictions),
        'cpcv_folds': int(folds_done),
        'trial_count': trial_count,
        'linear_cpcv_brier': round(linear_cpcv_brier, 6) if linear_cpcv_brier is not None else None,
        'linear_cpcv_top_decile_net_return': round(linear_top_decile, 6) if linear_top_decile is not None else None,
        'brier_improvement_vs_linear': round(linear_cpcv_brier - cpcv_brier, 6) if linear_cpcv_brier is not None else None,
        'forward_oos_brier': round(forward_oos_brier, 6) if forward_oos_brier is not None else None,
        'linear_forward_oos_brier': round(linear_forward_oos_brier, 6) if linear_forward_oos_brier is not None else None,
        'forward_oos_unique_rows': int(forward_oos_unique_rows),
        'forward_oos_sessions': int(forward_oos_sessions),
        'forward_oos_signals': int(forward_oos_signals),
        'forward_oos_mean_net_return': round(forward_oos_mean_net_return, 6) if forward_oos_mean_net_return is not None else None,
        'forward_oos_top_decile_mean': round(forward_oos_top_decile_mean, 6) if forward_oos_top_decile_mean is not None else None,
        'forward_oos_folds': int(fwd_folds_done),
        'incumbent_locked_comparison': incumbent_locked_comparison,
        'oos_samples': int(cpcv_unique_rows),
        'top_decile_samples': int(k_top),
        'n_splits': s_cnt,
        'n_folds_evaluated': folds_done,
        'embargo_sessions': int(embargo_sessions),
        'round_trip_cost_bps': cost_bps,
        'entry_threshold': thr,
        'min_forward_rows': int(min_forward_rows),
        'min_holdout_signals': int(min_holdout_signals),
        'cohort_id': digest_info['cohort_id'],
        'dataset_sha256': digest_info['dataset_sha256'],
        'feature_schema_version': digest_info['feature_schema_version'],
        'code_hash': digest_info['code_hash'],
        'decision_universe_hash': digest_info['decision_universe_hash'],
        'execution_mark_convention': EXECUTION_MARK_CONVENTION,
        'backend': final_model.get('backend'),
        'aborted_by_stop_flag': bool(aborted),
        'status': 'research_only',
    }
    admission = check_pilot_admission(
        report_out,
        min_forward_rows=min_forward_rows,
        min_holdout_signals=min_holdout_signals,
    )
    report_out['pilot_eligible'] = bool(admission['pilot_eligible'])
    report_out['rejection_reason'] = admission['rejection_reason']
    report_out['pilot_admission'] = admission
    return report_out


def predict(model, features):
    if model.get('kind') == 'gpu_resmlp_ensemble_10d' and model.get('ensemble_members'):
        if len(features) != len(model['weights']):
            raise ValueError('Feature schema mismatch')
        np = _get_np()
        (
            _d_dim, w_lin, intercept_f, mean_a, _scale_a,
            _w1_s, _b1_s, _w2_s, _b2_s, _wo_s, _bo_s, _as_s,
            w1_flat, b1_flat, w2_blk, b2_flat, wo_mean_flat, bo_mean, as_mean, inv_scale_a, pa, pb,
        ) = _unpack_resmlp_model(model)
        x_arr = np.asarray(features, dtype=np.float32)
        if not np.isfinite(x_arr).all():
            raise ValueError('Model and features must be finite')
        x_std = (x_arr - mean_a) * inv_scale_a
        np.clip(x_std, -8.0, 8.0, out=x_std)
        z_lin = intercept_f + float(w_lin @ x_std)
        u1 = w1_flat @ x_std
        u1 += b1_flat
        np.clip(u1, -30.0, 30.0, out=u1)
        h1 = u1 / (1.0 + np.exp(-u1))
        u2 = w2_blk @ h1
        u2 += b2_flat
        np.clip(u2, -30.0, 30.0, out=u2)
        h2 = u2 / (1.0 + np.exp(-u2))
        z = as_mean * z_lin + float(wo_mean_flat @ h2) + bo_mean
        if pa is not None and pb is not None:
            z = pa * z + pb
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
    if len(features) != len(model['weights']):
        raise ValueError('Feature schema mismatch')
    if any(not math.isfinite(v) for v in [*features,*model['weights'],*model['mean'],*model['scale'],model['intercept']]):
        raise ValueError('Model and features must be finite')
    if any(s <= 0 for s in model['scale']):
        raise ValueError('Invalid feature scaling')
    z = model['intercept'] + sum(w*max(-8.0, min(8.0, (x-m)/s)) for w,x,m,s in zip(model['weights'],features,model['mean'],model['scale']))
    if 'platt_a' in model and 'platt_b' in model:
        z = float(model['platt_a']) * z + float(model['platt_b'])
    return 1/(1+math.exp(-max(-30,min(30,z))))


def evaluate_walk_forward(
    rows,
    cost_bps=20,
    holdout_fraction=0.2,
    calibrate_platt=False,
    *,
    entry_threshold=0.60,
    min_holdout_signals=5,
    universe_symbols=None,
):
    """
    Cost-aware chronological walk-forward & untouched holdout evaluation.
    Never automatically certifies production promotion.
    R1: Evaluates the actual composed entry_threshold on the untouched chronological
    holdout segment and requires >= min_holdout_signals (>0) with non-degrading
    holdout Brier and positive net return for pilot eligibility.
    R4: Binds immutable cohort_id, dataset_sha256, feature_schema_version,
    code_hash, decision_universe_hash, and execution_mark_convention across
    dataset, evaluation report, and model.
    """
    if not 0 < holdout_fraction < 0.5 or cost_bps < 0:
        raise ValueError('Invalid evaluation configuration')
    rows = sorted(rows, key=lambda r: (str(r['as_of']), str(r.get('symbol') or '')))
    if len(rows) < 250:
        raise ValueError('At least 250 chronological observations required')
    dates = sorted({r['as_of'] for r in rows})
    if len(dates) < 180:
        raise ValueError('At least 180 distinct observation sessions required')

    digest_info = compute_dataset_digest(rows, universe_symbols=universe_symbols)
    thr = float(entry_threshold)
    min_hs = max(1, int(min_holdout_signals))
    cost_dec = float(cost_bps) / 10000.0

    split_date = dates[int(len(dates) * (1 - holdout_fraction))]
    development = [r for r in rows if r['as_of'] < split_date]
    holdout = [r for r in rows if r['as_of'] >= split_date]
    outcomes, predictions, labels = [], [], []
    # Partition entire dates so cross-sectional rows cannot share a train/test date.
    development_dates = sorted({r['as_of'] for r in development})
    for start in range(125, len(development_dates), 20):
        test_dates = set(development_dates[start:start + 20])
        cutoff = development_dates[start - 5]
        train = [r for r in development if r['label_end'] < cutoff]
        test = [r for r in development if r['as_of'] in test_dates]
        model_fold = train_baseline(train, calibrate_platt=calibrate_platt)
        for row in test:
            p = predict(model_fold, row['features'])
            predictions.append(p)
            labels.append(int(row['net_return'] > 0))
            if p >= thr:
                outcomes.append(row['gross_return'] - cost_dec)

    cutoff = holdout[0]['as_of']
    model = train_baseline(
        [r for r in development if r['label_end'] < development_dates[-5] and r['label_end'] < cutoff],
        calibrate_platt=calibrate_platt,
    )
    holdout_preds, holdout_labels = [], []
    final = []
    holdout_next_open_rets = []
    for r in holdout:
        p_h = float(predict(model, r['features']))
        holdout_preds.append(p_h)
        holdout_labels.append(int(r['net_return'] > 0))
        if p_h >= thr:
            final.append(r['gross_return'] - cost_dec)
            if r.get('next_open_net_return') is not None:
                holdout_next_open_rets.append(float(r['next_open_net_return']))
            elif r.get('next_open_gross_return') is not None:
                holdout_next_open_rets.append(float(r['next_open_gross_return']) - cost_dec)

    dev_brier = statistics.mean((p - y) ** 2 for p, y in zip(predictions, labels)) if labels else None
    dev_mean = statistics.mean(outcomes) if outcomes else None
    holdout_brier = statistics.mean((p - y) ** 2 for p, y in zip(holdout_preds, holdout_labels)) if holdout_labels else None
    holdout_mean = statistics.mean(final) if final else None
    holdout_signals = len(final)
    holdout_next_open_mean = statistics.mean(holdout_next_open_rets) if holdout_next_open_rets else None

    if holdout_signals == 0:
        rejection_reason = 'empty_holdout_trade_ledger'
    elif holdout_signals < min_hs:
        rejection_reason = f'insufficient_holdout_signals:{holdout_signals}<{min_hs}'
    elif holdout_brier is None or not math.isfinite(float(holdout_brier)) or float(holdout_brier) > 0.255:
        rejection_reason = 'holdout_brier_exceeded'
    elif holdout_mean is None or not math.isfinite(float(holdout_mean)) or float(holdout_mean) <= 0.0:
        rejection_reason = 'holdout_mean_nonpositive'
    else:
        rejection_reason = None

    holdout_gate_passed = (rejection_reason is None)
    dev_gate_passed = bool(
        dev_brier is not None
        and math.isfinite(float(dev_brier))
        and float(dev_brier) <= 0.255
        and len(outcomes) >= 20
        and dev_mean is not None
        and float(dev_mean) > 0.0
    )
    pilot_eligible = bool(dev_gate_passed and holdout_gate_passed)

    # Bind immutable cohort & dataset identifiers into the holdout model
    model['cohort_id'] = digest_info['cohort_id']
    model['dataset_sha256'] = digest_info['dataset_sha256']
    model['feature_schema_version'] = digest_info['feature_schema_version']
    model['code_hash'] = digest_info['code_hash']
    model['decision_universe_hash'] = digest_info['decision_universe_hash']
    model['execution_mark_convention'] = EXECUTION_MARK_CONVENTION

    return {
        'model': model,
        'walk_forward_net_returns': outcomes,
        'holdout_net_returns': final,
        'holdout_next_open_net_returns': holdout_next_open_rets,
        'brier_score': dev_brier,
        'holdout_brier': round(float(holdout_brier), 6) if holdout_brier is not None else None,
        'holdout_signals': holdout_signals,
        'holdout_mean_net_return': round(float(holdout_mean), 6) if holdout_mean is not None else None,
        'holdout_next_open_mean_return': round(float(holdout_next_open_mean), 6) if holdout_next_open_mean is not None else None,
        'entry_threshold': thr,
        'min_holdout_signals': min_hs,
        'dev_gate_passed': dev_gate_passed,
        'holdout_gate_passed': holdout_gate_passed,
        'pilot_eligible': pilot_eligible,
        'live_eligible': False,
        'rejection_reason': rejection_reason,
        'holdout_baseline_return': statistics.mean(r['gross_return'] - cost_dec for r in holdout),
        'holdout_start': cutoff,
        'holdout_samples': len(holdout),
        'round_trip_cost_bps': cost_bps,
        'cohort_id': digest_info['cohort_id'],
        'dataset_sha256': digest_info['dataset_sha256'],
        'feature_schema_version': digest_info['feature_schema_version'],
        'code_hash': digest_info['code_hash'],
        'decision_universe_hash': digest_info['decision_universe_hash'],
        'execution_mark_convention': EXECUTION_MARK_CONVENTION,
        'limitations': [
            'Overlapping five-session labels are not independent trades',
            'Current symbol universe is not a historical point-in-time universe',
            'Close-to-close markouts do not model intraday order fills',
        ],
        'status': 'research_only',
        'promotion': 'Requires independent trade ledger and shadow outcomes',
    }
