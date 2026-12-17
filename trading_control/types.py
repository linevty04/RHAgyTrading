"""Explicit immutable values at the research/execution boundary."""
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
import re
from typing import Any, Optional


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def parse_timestamp(value):
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError('Timestamp must include a timezone')
        return value
    # Robinhood emits variable-precision fractional seconds (1 to 9 digits) and trailing 'Z';
    # Python 3.10 fromisoformat requires 3 or 6 fractional digits and explicit '+00:00'.
    raw = str(value).strip()
    normalized = re.sub(r'\.(\d+)', lambda m: '.' + (m.group(1)[:6]).ljust(6, '0'), raw)
    if normalized.endswith(('Z', 'z')):
        normalized = normalized[:-1] + '+00:00'
    normalized = re.sub(r'([+-]\d{2})(\d{2})$', r'\1:\2', normalized)
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        raise ValueError('Timestamp must include a timezone')
    return dt


def normalize_utc_iso(value, *, assume_utc_if_naive=True):
    """Canonicalize any ISO-8601 timestamp or datetime to fixed-width UTC ISO:
    YYYY-MM-DDTHH:MM:SS.ffffff+00:00.
    """
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            if not assume_utc_if_naive:
                raise ValueError('Timestamp must include a timezone')
            dt = dt.replace(tzinfo=timezone.utc)
    else:
        raw = str(value).strip()
        normalized = re.sub(r'\.(\d+)', lambda m: '.' + (m.group(1)[:6]).ljust(6, '0'), raw)
        if normalized.endswith(('Z', 'z')):
            normalized = normalized[:-1] + '+00:00'
        normalized = re.sub(r'([+-]\d{2})(\d{2})$', r'\1:\2', normalized)
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            if not assume_utc_if_naive:
                raise ValueError('Timestamp must include a timezone')
            dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%f+00:00')


def age_seconds(value, now=None):
    dt = parse_timestamp(value)
    return ((now or datetime.now(timezone.utc)) - dt).total_seconds()


def money(value):
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError('Nonfinite decimal')
    return result


@dataclass(frozen=True)
class MarketSnapshot:
    symbol: str
    bid: float
    ask: float
    observed_at: str
    received_at: str
    source: str = 'robinhood'
    synthetic: bool = False
    instrument_id: str = ''


@dataclass(frozen=True)
class SignalProposal:
    symbol: str
    strategy_id: str
    model_version: str
    generated_at: str
    expires_at: str
    expected_net_profit: float
    planned_loss: float
    evidence: tuple = ()


@dataclass(frozen=True)
class OrderIntent:
    ref_id: str
    account_number: str
    asset: str
    symbol: str
    side: str
    quantity: float
    limit_price: float
    effect: str
    strategy_id: str
    model_version: str = ''
    theme: str = 'unclassified'
    planned_loss: float = 0.0
    maximum_loss: float = 0.0
    expected_net_profit: float = 0.0
    stop_price: float = 0.0
    generated_at: str = field(default_factory=utcnow)
    expires_at: str = ''
    quote: dict = field(default_factory=dict)
    legs: tuple = ()
    market_hours: str = 'regular_hours'
    direction: str = 'debit'
    tax_lots: tuple = ()
    order_type: str = 'limit'
    allow_fractional_market_residual: bool = False
    max_slippage_pct: Optional[float] = None
    emergency_exit_authorized: bool = False
    emergency_exit_reason: str = ''

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class RiskDecision:
    allowed: bool
    reason: str
    cash_reservation: float = 0.0
    risk_reservation: float = 0.0
    config_hash: str = ''
    effective_limits: dict = field(default_factory=dict)
    binding_constraint: str = ''


@dataclass(frozen=True)
class ExecutionEvent:
    event_id: str
    order_id: str
    ref_id: str
    state: str
    filled_quantity: float
    average_price: Any
    observed_at: str


TERMINAL = frozenset({
    'filled', 'cancelled', 'canceled', 'rejected', 'failed', 'voided',
    'expired', 'skipped', 'partially_filled_rest_cancelled',
})

PENDING_CANCEL_STATES = frozenset({
    'cancel_requested', 'pending_cancel', 'pending_cancelled',
})


def compute_config_hash(cfg) -> str:
    """Deterministic SHA-256 content hash of a configuration mapping."""
    if not isinstance(cfg, dict):
        return ''
    try:
        canonical = json.dumps(cfg, sort_keys=True, separators=(',', ':'), default=str)
    except Exception:
        canonical = repr(cfg)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


_POLICY_INFRA_KEYS = frozenset({
    'account_number',
    'poll_seconds',
    'requests_per_second',
    'broker',
    'research_workers',
    'cache_limit_gib',
    'monthly_ai_budget_usd',
    'symbols',
})

_POLICY_RISK_KEYS = frozenset({
    'themes',
    'hard_options_loss_ceiling',
    'hard_aggregate_risk_ceiling',
    'hard_theme_ceiling',
    'hard_cash_floor_usd',
    'hard_cash_floor_nav_fraction',
    'cash_floor_usd',
    'cash_floor_nav_fraction',
    'active_options_pool_nav_fraction',
    'options_continuation_padding_usd',
    'options_continuation_padding_fraction',
    'cash_reserve_fraction',
    'dry_powder_reserve_fraction',
    'intraday_margin_min_equity_usd',
    'pilot_risk_fraction',
    'pilot_option_risk_fraction',
    'production_risk_fraction',
    'absolute_risk_fraction',
    'option_risk_fraction',
    'option_risk_base_fraction',
    'option_risk_max_fraction',
    'apex_option_risk_max_fraction',
    'aggregate_risk_fraction',
    'issuer_fraction',
    'theme_fraction',
    'options_loss_fraction',
    'max_positions',
    'max_cluster_fraction',
    'max_correlated_cluster_fraction',
    'correlation_cluster_threshold',
    'crypto_miners_max_cluster_fraction',
    'crypto_miners_max_positions',
    'crypto_miners_max_delta_corridor_fraction',
    'daily_loss_fraction',
    'weekly_loss_fraction',
    'drawdown_fraction',
    'cvar_kelly_fraction',
    'cvar_kelly_min_f',
    'cvar_kelly_max_f',
    'cvar_kelly_max_contracts',
    'max_daily_theta_burn_fraction',
    'theta_burn_pct_cap',
    'max_gamma_rent_ratio',
    'gamma_rent_check_enabled',
    'delta_corridor_aligned_multiplier',
    'delta_corridor_neutral_multiplier',
    'rmt_stress_cvar_enabled',
    'option_volatility_parity_sizing_enabled',
    'behavioral_tilt_governor_enabled',
    'half_day_option_budget_mult',
    'finra_4210_mode',
    'pdt_discretionary_tokens',
    'pdt_hard_limit_tokens',
    'pdt_equity_threshold',
    'limited_margin_unsettled_enabled',
    'limited_margin_activation_date',
    'crypto_trading_enabled',
    'max_crypto_allocation_fraction',
    'crypto_trade_size_dollars',
    'quote_max_age_seconds',
    'option_quote_max_age_seconds',
    'option_entry_quote_max_age_seconds',
    'equity_close_venue_max_age_seconds',
    'account_max_age_seconds',
    'strategy_quote_max_age_seconds',
    'review_quote_grace_seconds',
    'post_review_max_bbo_drift_pct',
    'fractional_residual_max_slippage_pct',
    'fractional_market_close_max_slippage_pct',
    'offhours_close_max_spread_bps',
    'allow_missing_discovery_veto_store',
    'discovery_veto_max_age_seconds',
    'require_policy_manifest',
    'require_operator_authorization',
})

_SORTED_UPPER_LIST_KEYS = frozenset({
    'options_core_universe',
    'safe_haven_treasury_symbols',
    'pre_holiday_high_beta_symbols',
})

_POSITIVE_FINITE_KEYS = frozenset({
    'poll_seconds',
    'requests_per_second',
    'quote_max_age_seconds',
    'option_quote_max_age_seconds',
    'option_entry_quote_max_age_seconds',
    'equity_close_venue_max_age_seconds',
    'account_max_age_seconds',
    'sniper_maker_s1_ttl_seconds',
    'apex_maker_s1_ttl_seconds',
    'sniper_maker_s2_ttl_seconds',
    'resting_order_recheck_seconds',
    'entry_order_ttl_seconds',
    'option_exit_maker_peg_ttl_seconds',
    'pdt_equity_threshold',
    'delta_corridor_aligned_multiplier',
    'delta_corridor_neutral_multiplier',
    'max_gamma_rent_ratio',
    'discovery_veto_max_age_seconds',
})

_POSITIVE_INT_KEYS = frozenset({
    'max_positions',
    'cvar_kelly_max_contracts',
    'crypto_miners_max_positions',
    'research_workers',
    'cache_limit_gib',
    'target_core_positions',
    'ci_max_symbols_per_cycle',
    'sniper_gpu_batch_cap',
    'downtime_gap_playbook_max_contracts',
    'downtime_llm_dossiers_per_cycle',
    'high_score_equity_max_positions',
    'high_score_equity_bull_max_positions',
    'high_score_equity_bear_max_positions',
    'open_flush_stop_confirm_cycles',
    'pattern_shape_max_slots',
    'pattern_shape_max_hold_days',
    'pattern_shape_live_bar_start_et_minutes',
    'pattern_shape_carryover_end_et_minutes',
})

_NONNEG_INT_KEYS = frozenset({
    'tenor_min_dte',
    'tenor_max_dte',
    'tenor_prohibited_dte',
    'holiday_week_min_dte',
    'holiday_week_lookahead_days',
    'pdt_discretionary_tokens',
    'pdt_hard_limit_tokens',
    'dynamic_discovery_option_slots',
    'sniper_min_confluence_aligned',
})

_NONNEG_FINITE_KEYS = frozenset({
    'cash_floor_usd',
    'hard_cash_floor_usd',
    'options_continuation_padding_usd',
    'intraday_margin_min_equity_usd',
    'review_quote_grace_seconds',
    't0_harvest_min_profit_usd',
    'abtp_runner_min_edge_usd',
    'sniper_min_pathwise_ev_usd',
    'sniper_min_calibrated_ev_usd',
    'sniper_s2_min_calibrated_ev_usd',
    'sniper_s2_min_adj_pw_ev_usd',
    'sniper_t0_min_cont_edge_usd',
    'sniper_min_iv',
    'sniper_catalyst_min_iv',
    'sniper_max_spread_to_1d_sigma',
    'sniper_l2_contradiction_threshold',
    'sniper_nlp_contradiction_threshold',
    'sniper_countertrend_r1_block',
    'pre_holiday_high_iv_threshold',
    'intraday_option_exhaustion_max_chg_pct',
    'intraday_option_exhaustion_early_max_chg_pct',
    'iv_spike_harvest_min_mid_pnl',
    'iv_spike_harvest_runner_min_mid_pnl',
    'high_score_equity_min_expected_profit_usd',
    'high_score_equity_max_r5',
    'high_score_equity_max_vol20',
    'min_equity_entry_notional_usd',
    'monthly_ai_budget_usd',
    'crypto_trade_size_dollars',
    'profit_reentry_cooldown_seconds',
    'option_same_direction_min_spacing_seconds',
    'option_open_stabilization_minutes',
    'option_late_day_entry_cutoff_minutes',
    'option_live_max_stop_loss_pct',
    'opening_auction_stabilization_minutes',
    'pre_weekend_option_cutoff_minutes',
    'pre_weekend_audit_window_minutes',
    'pre_holiday_profit_lock_window_minutes',
    'pre_holiday_min_profit_usd',
    'pre_holiday_all_options_min_profit_usd',
    'option_exit_open_window_instant_cross_minutes',
    'downtime_gap_playbook_window_minutes',
    'downtime_gap_playbook_refresh_seconds',
    'open_flush_stop_confirm_window_minutes',
    'high_score_equity_doa_minutes',
    'high_score_equity_eod_lock_window_minutes',
    'high_score_equity_rapid_tp_pct',
    'high_score_equity_stop_loss_pct',
    'high_score_equity_max_stop_loss_pct',
    'high_score_equity_breakeven_mfe_pct',
    'high_score_equity_breakeven_floor_pct',
    'high_score_equity_step_runner_tier1_mfe_pct',
    'high_score_equity_step_runner_tier1_floor_pct',
    'high_score_equity_step_runner_tier2_mfe_pct',
    'high_score_equity_step_runner_tier2_floor_pct',
    'high_score_equity_step_runner_tier3_mfe_pct',
    'high_score_equity_step_runner_tier3_floor_pct',
    'high_score_equity_doa_max_mfe_pct',
    'high_score_equity_eod_lock_min_pnl_pct',
    'high_score_equity_abtp_min_mfe_pct',
    'high_score_equity_abtp_pullback_pct',
    'crypto_profit_target_pct',
    'crypto_trailing_stop_pct',
    'offhours_close_max_spread_bps',
    'pattern_shape_min_dollar_volume',
    'pattern_shape_min_notional_usd',
    'pattern_shape_eod_exit_window_minutes',
})

_POS_UNIT_FRACTION_KEYS = frozenset({
    'daily_loss_fraction',
    'weekly_loss_fraction',
    'drawdown_fraction',
    'hard_options_loss_ceiling',
    'hard_aggregate_risk_ceiling',
    'hard_theme_ceiling',
    'pilot_risk_fraction',
    'pilot_option_risk_fraction',
    'production_risk_fraction',
    'absolute_risk_fraction',
    'option_risk_fraction',
    'option_risk_base_fraction',
    'option_risk_max_fraction',
    'apex_option_risk_max_fraction',
    'aggregate_risk_fraction',
    'issuer_fraction',
    'theme_fraction',
    'options_loss_fraction',
    'active_options_pool_nav_fraction',
    'max_cluster_fraction',
    'max_correlated_cluster_fraction',
    'correlation_cluster_threshold',
    'crypto_miners_max_cluster_fraction',
    'crypto_miners_max_delta_corridor_fraction',
    'max_daily_theta_burn_fraction',
    'theta_burn_pct_cap',
    'cvar_kelly_fraction',
    'cvar_kelly_min_f',
    'cvar_kelly_max_f',
    'half_day_option_budget_mult',
    'post_review_max_bbo_drift_pct',
    'fractional_residual_max_slippage_pct',
    'fractional_market_close_max_slippage_pct',
    'option_max_spread_pct',
    'option_catalyst_max_spread_pct',
    'max_spread_pct',
    'regular_max_equity_spread_pct',
    'sniper_maker_max_spread_pct',
    'sniper_catalyst_max_spread_pct',
    'sniper_two_tick_max_spread_pct',
})

_NONNEG_UNIT_FRACTION_KEYS = frozenset({
    'cash_floor_nav_fraction',
    'hard_cash_floor_nav_fraction',
    'options_continuation_padding_fraction',
    'cash_reserve_fraction',
    'dry_powder_reserve_fraction',
    'max_crypto_allocation_fraction',
    'sniper_min_abs_delta',
    'sniper_max_abs_delta',
    'sniper_min_pop',
    'sniper_min_calibrated_ev_outlay_frac',
    'sniper_s2_min_calibrated_ev_outlay_frac',
    't0_harvest_min_bid_pnl_frac',
    'abtp_runner_min_edge_outlay_frac',
    'abtp_intraday_peak_min_hwm_gain',
    'abtp_intraday_peak_pullback_frac',
    'abtp_intraday_max_profit_score_threshold',
    'option_early_breakeven_mfe_frac',
    'option_early_breakeven_floor_frac',
    'option_resting_adverse_spot_cancel_frac',
    'option_exit_adverse_spot_cancel_frac',
    'concentrated_stop_fraction',
    'fast_ratchet_activation_pct',
    'max_spread_to_stop_ratio',
    'limited_margin_high_confidence_posterior',
    'high_score_equity_min_posterior',
    'high_score_equity_min_composite_score',
    'high_score_equity_max_nav_fraction',
    'high_score_equity_bull_max_nav_fraction',
    'high_score_equity_bear_max_nav_fraction',
    'high_score_equity_min_tp_first_prob',
    'open_cooldown_stop_bypass_max_spread_pct',
    'open_cooldown_stop_bypass_min_loss_frac',
    'open_cooldown_profit_harvest_max_spread_pct',
    'open_cooldown_profit_harvest_min_pnl_frac',
    'open_flush_stop_catastrophe_loss_frac',
    'pre_holiday_min_bid_pnl_frac',
    'pre_holiday_all_options_min_bid_pnl_frac',
    'weekend_regression_min_dsr',
    'mamba3_adapter_min_oos_crps_gain',
    'pattern_shape_max_nav_fraction',
    'pattern_shape_calm_engulf_nav_fraction',
    'pattern_shape_cap_spring_stop_fraction',
    'pattern_shape_engulf_stop_fraction',
})

_SIGNED_FINITE_KEYS = frozenset({
    'abtp_runner_min_pop_vel',
    'intraday_option_falling_knife_min_chg_pct',
    'sniper_max_opposing_nlp_put',
    'sniper_max_opposing_nlp_call',
    'sniper_max_opposing_ci_rank_call',
    'sniper_max_opposing_ci_rank_put',
    'equity_entry_min_r20',
    'equity_entry_min_r5',
    'high_score_equity_min_nlp',
    'high_score_equity_doa_loss_pct',
    'pattern_shape_spy_flush_threshold',
    'pattern_shape_qqq_flush_threshold',
    'pattern_shape_spy_deep_flush_threshold',
    'pattern_shape_qqq_deep_flush_threshold',
})


def _check_finite_real(val, key_name: str, *, integer: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(
            f'Config {key_name} must be a finite real number (got {type(val).__name__}: {val!r})'
        )
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f'Config {key_name} must be finite (got {val!r})')
    if integer and f != int(f):
        raise ValueError(f'Config {key_name} must be an integer (got {val!r})')
    return f


def _check_nested_finiteness(obj, path: str = '') -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f'Config {path or "value"} must be finite (got {obj!r})')
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub = f'{path}.{k}' if path else str(k)
            _check_nested_finiteness(v, sub)
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _check_nested_finiteness(v, f'{path}[{idx}]')


def validate_control_config(cfg, *, require_core_keys: bool = True) -> None:
    """Comprehensive semantic, type, finiteness, bound, and cross-field validation of control config (C04/L04)."""
    if not isinstance(cfg, dict):
        raise ValueError('Config must be a JSON object')

    _check_nested_finiteness(cfg)

    if require_core_keys:
        acct = cfg.get('account_number')
        if not isinstance(acct, str) or not acct.strip():
            raise ValueError('Config missing required account_number')
        mode = cfg.get('mode')
        if not isinstance(mode, str) or mode.strip().lower() not in ('shadow', 'manage', 'live'):
            raise ValueError(f'Invalid config mode: {mode!r}')
    else:
        if 'account_number' in cfg:
            acct = cfg.get('account_number')
            if not isinstance(acct, str) or not acct.strip():
                raise ValueError('Config account_number must be a non-empty string')
        if 'mode' in cfg:
            mode = cfg.get('mode')
            if not isinstance(mode, str) or mode.strip().lower() not in ('shadow', 'manage', 'live'):
                raise ValueError(f'Invalid config mode: {mode!r}')

    if 'models' in cfg and not isinstance(cfg['models'], dict):
        raise ValueError('Config models must be an object')
    if isinstance(cfg.get('models'), dict):
        for m_name, m_spec in cfg['models'].items():
            if not isinstance(m_spec, dict):
                raise ValueError(f'Config models.{m_name} must be an object')
            if 'stop_fraction' in m_spec:
                sf = _check_finite_real(m_spec['stop_fraction'], f'models.{m_name}.stop_fraction')
                if not (0.0 < sf <= 1.0):
                    raise ValueError(f'Config models.{m_name}.stop_fraction must be in (0, 1]')

    if 'broker' in cfg:
        if not isinstance(cfg['broker'], dict):
            raise ValueError('Config broker must be an object')
        if 'requests_per_second' in cfg['broker']:
            rps = _check_finite_real(cfg['broker']['requests_per_second'], 'broker.requests_per_second')
            if rps <= 0.0:
                raise ValueError('Config broker.requests_per_second must be > 0')

    if 'strategy_quote_max_age_seconds' in cfg:
        sqa = cfg['strategy_quote_max_age_seconds']
        if not isinstance(sqa, dict):
            raise ValueError('Config strategy_quote_max_age_seconds must be an object')
        for sk, sv in sqa.items():
            if sv is None:
                continue
            sv_f = _check_finite_real(sv, f'strategy_quote_max_age_seconds.{sk}')
            if sv_f <= 0.0:
                raise ValueError(f'Config strategy_quote_max_age_seconds.{sk} must be > 0')

    if 'themes' in cfg:
        themes_val = cfg['themes']
        if not isinstance(themes_val, dict):
            raise ValueError(f'Config themes must be a dict mapping str->str (got {type(themes_val).__name__})')
        for tk, tv in themes_val.items():
            if not isinstance(tk, str) or not tk.strip():
                raise ValueError(f'Config themes keys must be non-empty strings (got {tk!r})')
            if not isinstance(tv, str) or not tv.strip():
                raise ValueError(f'Config themes[{tk!r}] must be a non-empty string (got {tv!r})')

    for list_key in (
        'symbols',
        'options_core_universe',
        'safe_haven_treasury_symbols',
        'pre_holiday_high_beta_symbols',
    ):
        if list_key in cfg:
            lv = cfg[list_key]
            if not isinstance(lv, list):
                raise ValueError(f'Config {list_key} must be a list of non-empty strings (got {type(lv).__name__})')
            for idx, elem in enumerate(lv):
                if not isinstance(elem, str) or not elem.strip():
                    raise ValueError(f'Config {list_key}[{idx}] must be a non-empty string (got {elem!r})')

    parsed = {}
    for key in _POSITIVE_FINITE_KEYS:
        if key in cfg:
            v = _check_finite_real(cfg[key], key)
            if v <= 0.0:
                raise ValueError(f'Config {key} must be positive finite (got {v})')
            parsed[key] = v

    for key in _POSITIVE_INT_KEYS:
        if key in cfg:
            v = _check_finite_real(cfg[key], key, integer=True)
            if v < 1:
                raise ValueError(f'Config {key} must be an integer >= 1 (got {v})')
            parsed[key] = int(v)

    for key in _NONNEG_INT_KEYS:
        if key in cfg:
            v = _check_finite_real(cfg[key], key, integer=True)
            if v < 0:
                raise ValueError(f'Config {key} must be a nonnegative integer (got {v})')
            parsed[key] = int(v)

    for key in _NONNEG_FINITE_KEYS:
        if key in cfg:
            v = _check_finite_real(cfg[key], key)
            if v < 0.0:
                raise ValueError(f'Config {key} must be finite nonnegative (got {v})')
            parsed[key] = v

    for key in _POS_UNIT_FRACTION_KEYS:
        if key in cfg:
            v = _check_finite_real(cfg[key], key)
            if v <= 0.0 or v > 1.0:
                raise ValueError(f'Config {key} must be in (0, 1] (got {v})')
            parsed[key] = v

    for key in _NONNEG_UNIT_FRACTION_KEYS:
        if key in cfg:
            v = _check_finite_real(cfg[key], key)
            if v < 0.0 or v > 1.0:
                raise ValueError(f'Config {key} must be in [0, 1] (got {v})')
            parsed[key] = v

    for key in _SIGNED_FINITE_KEYS:
        if key in cfg:
            parsed[key] = _check_finite_real(cfg[key], key)

    # Cross-field semantic invariants
    if 'tenor_prohibited_dte' in parsed and 'tenor_min_dte' in parsed:
        if parsed['tenor_prohibited_dte'] > parsed['tenor_min_dte']:
            raise ValueError(
                f"Config tenor_prohibited_dte ({parsed['tenor_prohibited_dte']}) must be <= tenor_min_dte ({parsed['tenor_min_dte']})"
            )
    if 'tenor_min_dte' in parsed and 'tenor_max_dte' in parsed:
        if parsed['tenor_min_dte'] > parsed['tenor_max_dte']:
            raise ValueError(
                f"Config tenor_min_dte ({parsed['tenor_min_dte']}) must be <= tenor_max_dte ({parsed['tenor_max_dte']})"
            )
    if 'cvar_kelly_min_f' in parsed and 'cvar_kelly_max_f' in parsed:
        if parsed['cvar_kelly_min_f'] > parsed['cvar_kelly_max_f']:
            raise ValueError(
                f"Config cvar_kelly_min_f ({parsed['cvar_kelly_min_f']}) must be <= cvar_kelly_max_f ({parsed['cvar_kelly_max_f']})"
            )
    if 'sniper_min_abs_delta' in parsed and 'sniper_max_abs_delta' in parsed:
        if parsed['sniper_min_abs_delta'] > parsed['sniper_max_abs_delta']:
            raise ValueError(
                f"Config sniper_min_abs_delta ({parsed['sniper_min_abs_delta']}) must be <= sniper_max_abs_delta ({parsed['sniper_max_abs_delta']})"
            )
    if 'daily_loss_fraction' in parsed and 'weekly_loss_fraction' in parsed:
        if parsed['daily_loss_fraction'] > parsed['weekly_loss_fraction']:
            raise ValueError(
                f"Config daily_loss_fraction ({parsed['daily_loss_fraction']}) must be <= weekly_loss_fraction ({parsed['weekly_loss_fraction']})"
            )
    if 'weekly_loss_fraction' in parsed and 'drawdown_fraction' in parsed:
        if parsed['weekly_loss_fraction'] > parsed['drawdown_fraction']:
            raise ValueError(
                f"Config weekly_loss_fraction ({parsed['weekly_loss_fraction']}) must be <= drawdown_fraction ({parsed['drawdown_fraction']})"
            )
    if 'daily_loss_fraction' in parsed and 'drawdown_fraction' in parsed:
        if parsed['daily_loss_fraction'] > parsed['drawdown_fraction']:
            raise ValueError(
                f"Config daily_loss_fraction ({parsed['daily_loss_fraction']}) must be <= drawdown_fraction ({parsed['drawdown_fraction']})"
            )
    if 'option_risk_base_fraction' in parsed and 'option_risk_max_fraction' in parsed:
        if parsed['option_risk_base_fraction'] > parsed['option_risk_max_fraction']:
            raise ValueError(
                f"Config option_risk_base_fraction ({parsed['option_risk_base_fraction']}) must be <= option_risk_max_fraction ({parsed['option_risk_max_fraction']})"
            )
    if 'pdt_discretionary_tokens' in parsed and 'pdt_hard_limit_tokens' in parsed:
        if parsed['pdt_discretionary_tokens'] > parsed['pdt_hard_limit_tokens']:
            raise ValueError(
                f"Config pdt_discretionary_tokens ({parsed['pdt_discretionary_tokens']}) must be <= pdt_hard_limit_tokens ({parsed['pdt_hard_limit_tokens']})"
            )
    if 'high_score_equity_stop_loss_pct' in parsed and 'high_score_equity_max_stop_loss_pct' in parsed:
        if parsed['high_score_equity_stop_loss_pct'] > parsed['high_score_equity_max_stop_loss_pct']:
            raise ValueError(
                f"Config high_score_equity_stop_loss_pct ({parsed['high_score_equity_stop_loss_pct']}) must be <= high_score_equity_max_stop_loss_pct ({parsed['high_score_equity_max_stop_loss_pct']})"
            )


def _is_risk_policy_key(key: str) -> bool:
    if key in _POLICY_RISK_KEYS:
        return True
    k = str(key or '').strip().lower()
    if k.startswith('hard_') or k.startswith('pdt_') or k.startswith('cvar_kelly_'):
        return True
    if k.endswith((
        '_ceiling',
        '_floor_usd',
        '_floor_nav_fraction',
        '_risk_fraction',
        '_loss_fraction',
        '_drawdown_fraction',
        '_cluster_fraction',
        '_slippage_pct',
    )):
        return True
    if any(tok in k for tok in ('theta_burn', 'gamma_rent', 'delta_corridor', 'cash_floor', 'cash_reserve')):
        return True
    return False


def _canonicalize_policy_value(val, key: str = ''):
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        f = float(val)
        if not math.isfinite(f):
            raise ValueError(f'Nonfinite policy value for {key}: {val!r}')
        return int(f) if f.is_integer() else f
    if isinstance(val, str):
        return val
    if isinstance(val, (list, tuple)):
        if key in _SORTED_UPPER_LIST_KEYS:
            return sorted(str(s).strip().upper() for s in val if s is not None and str(s).strip())
        return [_canonicalize_policy_value(x, key) for x in val]
    if isinstance(val, dict):
        return {str(k): _canonicalize_policy_value(v, str(k)) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    return str(val)


def compute_policy_manifest(
    cfg,
    asset='option',
    strategy_id='',
    version='',
    *,
    code_revision=None,
    artifact_digests=None,
) -> dict:
    """Content-addressed policy manifest binding ALL executable decision and risk settings (C08).

    Separately hashes `decision_policy_hash` (sniper/EV/delta/spread/tenor/exit/mode/model settings)
    and `risk_policy_hash` (hard ceilings, cash floors, risk fractions, loss/drawdown limits,
    Kelly/Greek caps, PDT limits), plus optional `code_revision` and `artifact_digests`, and combines
    them into the canonical top-level `policy_hash`. Excludes only non-decision infra keys.
    """
    cfg_d = dict(cfg or {})
    asset_norm = str(asset or 'option').strip().lower()
    strategy_norm = str(strategy_id or '')
    version_norm = str(version or '')

    prod_eq = float(cfg_d.get('production_risk_fraction', 0.01))
    pilot_eq = float(cfg_d.get('pilot_risk_fraction', 0.005))
    opt_frac = float(cfg_d.get('option_risk_fraction', prod_eq))
    default_pilot_opt = min(
        max(pilot_eq, pilot_eq * 4.0),
        opt_frac * 0.5 if opt_frac > pilot_eq else pilot_eq,
    )
    pilot_opt = float(cfg_d.get('pilot_option_risk_fraction', default_pilot_opt))
    universe = sorted(str(s).strip().upper() for s in (cfg_d.get('options_core_universe') or []) if s)
    universe_hash = hashlib.sha256(
        json.dumps(universe, separators=(',', ':')).encode('utf-8')
    ).hexdigest()[:16]

    eff_code_rev = code_revision if code_revision is not None else cfg_d.get('code_revision')
    eff_code_rev = str(eff_code_rev).strip() if eff_code_rev is not None and str(eff_code_rev).strip() else None

    raw_art = artifact_digests if artifact_digests is not None else cfg_d.get('artifact_digests')
    eff_artifacts = (
        {str(k): str(v) for k, v in sorted(raw_art.items(), key=lambda kv: str(kv[0])) if v is not None}
        if isinstance(raw_art, dict)
        else {}
    )

    decision_policy = {
        'asset': asset_norm,
        'strategy_id': strategy_norm,
        'version': version_norm,
        'tenor_min_dte': int(cfg_d.get('tenor_min_dte', 7)),
        'tenor_max_dte': int(cfg_d.get('tenor_max_dte', 35)),
        'tenor_prohibited_dte': int(cfg_d.get('tenor_prohibited_dte', 4)),
        'options_centric_mode': bool(cfg_d.get('options_centric_mode', False)),
        'sniper_options_calibration': bool(cfg_d.get('sniper_options_calibration', False)),
        'exit_policy': {
            'abtp_enabled': bool(cfg_d.get('abtp_enabled', False)),
            'snell_stopping_enabled': bool(cfg_d.get('snell_stopping_enabled', False)),
            't0_harvest_min_bid_pnl_frac': float(cfg_d.get('t0_harvest_min_bid_pnl_frac', 0.10)),
        },
        'universe_hash': universe_hash,
    }
    risk_policy = {
        'asset': asset_norm,
        'option_risk_fraction': opt_frac,
        'pilot_risk_fraction': pilot_eq,
        'pilot_option_risk_fraction': pilot_opt,
        'production_risk_fraction': prod_eq,
        'sizing_policy': {
            'cvar_kelly_fraction': float(cfg_d.get('cvar_kelly_fraction', 0.25)),
            'cvar_kelly_max_f': float(cfg_d.get('cvar_kelly_max_f', 0.12)),
            'cvar_kelly_max_contracts': int(cfg_d.get('cvar_kelly_max_contracts', 3)),
        },
    }

    # Default-closed binding: EVERY non-infra key in cfg is bound into risk_policy or decision_policy
    for raw_k in sorted(cfg_d.keys(), key=str):
        k = str(raw_k)
        if k in _POLICY_INFRA_KEYS or k in ('code_revision', 'artifact_digests'):
            continue
        val_c = _canonicalize_policy_value(cfg_d[raw_k], k)
        if _is_risk_policy_key(k):
            risk_policy[k] = val_c
        else:
            decision_policy[k] = val_c

    decision_policy_hash = hashlib.sha256(
        json.dumps(decision_policy, sort_keys=True, separators=(',', ':')).encode('utf-8')
    ).hexdigest()
    risk_policy_hash = hashlib.sha256(
        json.dumps(risk_policy, sort_keys=True, separators=(',', ':')).encode('utf-8')
    ).hexdigest()

    combined_envelope = {
        'manifest_version': 2,
        'asset': asset_norm,
        'strategy_id': strategy_norm,
        'version': version_norm,
        'decision_policy_hash': decision_policy_hash,
        'risk_policy_hash': risk_policy_hash,
        'code_revision': eff_code_rev,
        'artifact_digests': eff_artifacts,
    }
    policy_hash = hashlib.sha256(
        json.dumps(combined_envelope, sort_keys=True, separators=(',', ':')).encode('utf-8')
    ).hexdigest()

    body = {
        'manifest_version': 2,
        'asset': asset_norm,
        'strategy_id': strategy_norm,
        'version': version_norm,
        'tenor_min_dte': decision_policy['tenor_min_dte'],
        'tenor_max_dte': decision_policy['tenor_max_dte'],
        'tenor_prohibited_dte': decision_policy['tenor_prohibited_dte'],
        'option_risk_fraction': opt_frac,
        'pilot_risk_fraction': pilot_eq,
        'pilot_option_risk_fraction': pilot_opt,
        'production_risk_fraction': prod_eq,
        'options_centric_mode': decision_policy['options_centric_mode'],
        'sniper_options_calibration': decision_policy['sniper_options_calibration'],
        'exit_policy': decision_policy['exit_policy'],
        'sizing_policy': risk_policy['sizing_policy'],
        'universe_hash': universe_hash,
        'decision_policy_hash': decision_policy_hash,
        'risk_policy_hash': risk_policy_hash,
        'code_revision': eff_code_rev,
        'artifact_digests': eff_artifacts,
        'decision_policy_keys': sorted(decision_policy.keys()),
        'risk_policy_keys': sorted(risk_policy.keys()),
        'policy_hash': policy_hash,
    }
    return body


def compute_policy_authorization_digest(
    *,
    version: str,
    status: str,
    asset: str,
    strategy_id: str,
    policy_hash: str,
    decision_policy_hash: str,
    risk_policy_hash: str,
    authorized_at: str,
    authorization_reference: str,
    authority: str = 'operator_cli',
) -> str:
    """Compute a deterministic tamper-evident digest binding an operator policy authorization record."""
    payload = {
        'version': str(version or ''),
        'status': str(status or '').strip().lower(),
        'asset': str(asset or 'option').strip().lower(),
        'strategy_id': str(strategy_id or ''),
        'policy_hash': str(policy_hash or ''),
        'decision_policy_hash': str(decision_policy_hash or ''),
        'risk_policy_hash': str(risk_policy_hash or ''),
        'authorized_at': str(authorized_at or ''),
        'authorization_reference': str(authorization_reference or ''),
        'authority': str(authority or 'operator_cli'),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
    ).hexdigest()
