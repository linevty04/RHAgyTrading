"""Durable idempotent intent handling with explicit unknown outcomes."""
import copy
from dataclasses import replace
import inspect
import json as _json
import math
import time
from .locking import exclusive
from .types import compute_config_hash, utcnow, validate_control_config
from .risk import RiskManager, validate_quote
from .broker import BrokerError, UnknownSubmission
from .option_strategies import snap_option_price


def _invoke_quote_refresher(refresher, intent, account):
    try:
        sig = inspect.signature(refresher)
        params = [
            p for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if has_varargs or len(params) >= 2:
            return refresher(intent, account)
        if len(params) == 1:
            return refresher(intent)
        return refresher()
    except (TypeError, ValueError):
        return refresher(intent, account)


class ExecutionService:
    def __init__(self, config, ledger, broker, refresh_quote=None):
        self.ledger = ledger
        self.broker = broker
        self.refresh_quote = refresh_quote
        self.risk = RiskManager(config, ledger)
        self._config = copy.deepcopy(self.risk.config)
        self.config_hash = self.risk.config_hash

    @property
    def config(self):
        return self._config

    @config.setter
    def config(self, new_cfg):
        self.reload_config(new_cfg)

    def reload_config(self, new_cfg, config_hash=None) -> str:
        """Two-phase atomic config reload across ExecutionService, RiskManager, and PortfolioGreekEngine (C04/L04)."""
        if not isinstance(new_cfg, dict):
            raise ValueError('ExecutionService config must be a dict')
        cfg_copy = copy.deepcopy(new_cfg)
        validate_control_config(cfg_copy, require_core_keys=True)
        cfg_hash = str(config_hash) if config_hash else compute_config_hash(cfg_copy)
        # Phase 1: Atomically reload RiskManager + fresh PortfolioGreekEngine BEFORE publishing onto ExecutionService
        if getattr(self, 'risk', None) is not None:
            self.risk.reload_config(copy.deepcopy(cfg_copy), config_hash=cfg_hash)
        # Phase 2: Atomic publication (cannot fail)
        self._config = cfg_copy
        self.config_hash = cfg_hash
        return cfg_hash

    def _effective_max_slippage_pct(self, intent, args=None):
        raw_slip = getattr(intent, 'max_slippage_pct', None)
        if raw_slip is not None:
            val = float(raw_slip)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f'Invalid max_slippage_pct: {raw_slip!r}')
            return val
        is_mkt = (
            (isinstance(args, dict) and args.get('type') == 'market')
            or str(getattr(intent, 'order_type', 'limit') or 'limit').strip().lower() == 'market'
        )
        is_frac_close = (
            intent.asset == 'equity'
            and str(intent.effect).strip().lower() == 'close'
            and intent.quantity != int(intent.quantity)
        )
        if is_mkt or is_frac_close:
            cfg_slip = self._config.get('fractional_residual_max_slippage_pct')
            if cfg_slip is None:
                cfg_slip = self._config.get('fractional_market_close_max_slippage_pct')
            if cfg_slip is not None:
                return float(cfg_slip)
            return 0.02
        return None

    def _record_emergency_slippage_override(
        self,
        intent,
        *,
        phase: str,
        ref_price: float,
        orig_quote: dict,
        checked_quote: dict,
        spread_pct: float,
        slippage_pct: float,
        max_slippage_pct: float,
        detail: str,
    ):
        self.ledger.record(
            f'emergency_slippage_override:{intent.ref_id}:{phase}',
            'emergency_slippage_override',
            {
                'ref_id': intent.ref_id,
                'symbol': intent.symbol,
                'asset': intent.asset,
                'side': intent.side,
                'effect': intent.effect,
                'phase': phase,
                'reference_price': round(float(ref_price), 6),
                'orig_bid': float(orig_quote.get('bid') or 0.0),
                'orig_ask': float(orig_quote.get('ask') or 0.0),
                'refreshed_bid': float(checked_quote.get('bid') or 0.0),
                'refreshed_ask': float(checked_quote.get('ask') or 0.0),
                'refreshed_spread_pct': round(float(spread_pct), 6),
                'exit_slippage_pct': round(float(slippage_pct), 6),
                'max_slippage_pct': round(float(max_slippage_pct), 6),
                'emergency_exit_authorized': True,
                'emergency_exit_reason': str(getattr(intent, 'emergency_exit_reason', '') or 'emergency_exit_override'),
                'breach_detail': str(detail),
                'config_hash': self.config_hash,
                'observed_at': utcnow(),
            },
        )

    def _base_quote_max_age(self, intent) -> float:
        cfg = self._config
        strat_ages = cfg.get('strategy_quote_max_age_seconds') if isinstance(cfg.get('strategy_quote_max_age_seconds'), dict) else {}
        if intent.strategy_id in strat_ages and strat_ages[intent.strategy_id] is not None:
            return float(strat_ages[intent.strategy_id])
        if intent.asset == 'option':
            if intent.effect == 'open' and cfg.get('option_entry_quote_max_age_seconds') is not None:
                return float(cfg['option_entry_quote_max_age_seconds'])
            return float(cfg.get('option_quote_max_age_seconds', cfg['quote_max_age_seconds']))
        return float(cfg['quote_max_age_seconds'])

    def submit(self, intent, account, *, refresh_quote=None):
        with exclusive(self.ledger.path.with_suffix('.executor.lock')):
            prior = self.ledger.intent(intent.ref_id)
            if prior:
                return {'state': prior['state'], 'order_id': prior['broker_id'], 'duplicate': True}
            decision = self.risk.evaluate(intent, account)
            self.ledger.record(
                'decision:' + intent.ref_id,
                'risk_decision',
                {
                    'allowed': decision.allowed,
                    'reason': decision.reason,
                    'config_hash': decision.config_hash or self.config_hash,
                    'effective_limits': decision.effective_limits,
                    'binding_constraint': decision.binding_constraint,
                    'intent': intent.to_dict(),
                },
            )
            if not decision.allowed:
                return {'state': 'blocked', 'reason': decision.reason, 'config_hash': decision.config_hash or self.config_hash}
            if self._config['mode'] == 'shadow':
                return {'state': 'shadow', 'reason': 'Execution disabled', 'config_hash': decision.config_hash or self.config_hash}
            try:
                args = self.payload(intent)
            except ValueError as exc_pay:
                self.ledger.record(
                    'decision:payload:' + intent.ref_id,
                    'risk_decision',
                    {
                        'allowed': False,
                        'reason': str(exc_pay),
                        'config_hash': self.config_hash,
                        'intent': intent.to_dict(),
                    },
                )
                return {'state': 'blocked', 'reason': str(exc_pay), 'config_hash': self.config_hash}

            # Validate explicit slippage bound when an explicit market order is authorized (L08)
            eff_max_slip = self._effective_max_slippage_pct(intent, args)
            if args.get('type') == 'market' and eff_max_slip is not None:
                q_bid = float((intent.quote or {}).get('bid') or 0.0)
                q_ask = float((intent.quote or {}).get('ask') or 0.0)
                mid = (q_bid + q_ask) / 2.0
                spread_pct = ((q_ask - q_bid) / mid) if mid > 0.0 else 0.0
                ref_px = float(intent.limit_price) if float(intent.limit_price or 0.0) > 0.0 else (q_bid if str(intent.side).lower() == 'sell' else q_ask)
                if str(intent.side).lower() == 'sell' and ref_px > 0.0:
                    pre_slip_pct = (ref_px - q_bid) / ref_px
                elif str(intent.side).lower() == 'buy' and ref_px > 0.0:
                    pre_slip_pct = (q_ask - ref_px) / ref_px
                else:
                    pre_slip_pct = 0.0
                spread_breach = mid > 0.0 and spread_pct > eff_max_slip + 1e-9
                price_breach = pre_slip_pct > eff_max_slip + 1e-9
                if spread_breach or price_breach:
                    reason_slip = (
                        f"Market order pre-review slippage guard breached "
                        f"(spread={spread_pct:.4f}, exit_slippage={pre_slip_pct:.4f}, max_slippage_pct={eff_max_slip:.4f})"
                    )
                    if bool(getattr(intent, 'emergency_exit_authorized', False)) and str(intent.effect).lower() == 'close':
                        self._record_emergency_slippage_override(
                            intent,
                            phase='pre_review',
                            ref_price=ref_px,
                            orig_quote=dict(intent.quote or {}),
                            checked_quote=dict(intent.quote or {}),
                            spread_pct=spread_pct,
                            slippage_pct=pre_slip_pct,
                            max_slippage_pct=eff_max_slip,
                            detail=reason_slip,
                        )
                    else:
                        self.ledger.record(
                            'decision:pre_review:' + intent.ref_id,
                            'risk_decision',
                            {
                                'allowed': False,
                                'reason': reason_slip,
                                'config_hash': self.config_hash,
                                'intent': intent.to_dict(),
                            },
                        )
                        return {'state': 'blocked', 'reason': reason_slip, 'config_hash': self.config_hash}

            if 'tax_lots' in args:
                b_schemas = getattr(self.broker, 'schemas', {}) or {}
                place_s = b_schemas.get('place_equity_order')
                rev_s = b_schemas.get('review_equity_order')
                if isinstance(place_s, dict) and isinstance(rev_s, dict):
                    place_props = ((place_s.get('inputSchema') or {}).get('properties') or {})
                    rev_props = ((rev_s.get('inputSchema') or {}).get('properties') or {})
                    if 'tax_lots' not in place_props or 'tax_lots' not in rev_props:
                        intent = replace(intent, tax_lots=())
                        args = self.payload(intent)
                elif not place_s or not rev_s:
                    intent = replace(intent, tax_lots=())
                    args = self.payload(intent)

            orig_quote = dict(intent.quote or {})
            review_args = {k: v for k, v in args.items() if k != 'ref_id'}
            review_t0 = time.monotonic()
            review = self.broker.call('review_' + intent.asset + '_order', review_args)
            checks = review.get('order_checks') if isinstance(review, dict) else None
            snapped_flag = False
            if intent.asset == 'equity' and getattr(intent, 'tax_lots', ()) and isinstance(checks, dict) and checks:
                intent = replace(intent, tax_lots=())
                snapped_flag = True
                args = self.payload(intent)
                review_args = {k: v for k, v in args.items() if k != 'ref_id'}
                review = self.broker.call('review_equity_order', review_args)
                checks = review.get('order_checks') if isinstance(review, dict) else None
            if intent.asset == 'option' and isinstance(checks, dict) and checks:
                chk_str = _json.dumps(checks).lower()
                if ('tick' in chk_str or '0.05' in chk_str or '0.10' in chk_str or 'increment' in chk_str or 'penny' in chk_str):
                    orig_px = float(intent.limit_price)
                    raw_ticks = (intent.quote or {}).get('min_ticks') if isinstance(intent.quote, dict) else None
                    if isinstance(raw_ticks, dict):
                        min_ticks = dict(raw_ticks)
                    else:
                        min_ticks = {
                            'cutoff_price': 3.00,
                            'below_tick': 0.01,
                            'above_tick': 0.05,
                        }
                    cutoff_t = float(min_ticks.get('cutoff_price') or 3.00)
                    if '0.05' in chk_str and orig_px < cutoff_t:
                        min_ticks['below_tick'] = max(float(min_ticks.get('below_tick') or 0.01), 0.05)
                    elif '0.05' in chk_str and orig_px >= cutoff_t:
                        min_ticks['above_tick'] = max(float(min_ticks.get('above_tick') or 0.01), 0.05)
                    if '0.10' in chk_str:
                        min_ticks['above_tick'] = max(float(min_ticks.get('above_tick') or 0.05), 0.10)
                    quote_bid = float((intent.quote or {}).get('bid') or 0.0) if isinstance(intent.quote, dict) else 0.0
                    is_protective_sell_close = (
                        intent.effect == 'close'
                        and str(intent.side).lower() == 'sell'
                        and (str(getattr(intent, 'strategy_id', '') or '') == 'protection' or orig_px <= quote_bid + 1e-6)
                    )
                    if is_protective_sell_close:
                        snap_mode = 'floor'
                        alt_mode = 'ceil'
                    elif str(intent.side).lower() == 'sell':
                        snap_mode = 'ceil'
                        alt_mode = 'floor'
                    else:
                        snap_mode = 'floor'
                        alt_mode = 'floor'
                    snapped = snap_option_price(orig_px, min_ticks=min_ticks, mode=snap_mode)
                    if snapped == orig_px:
                        snapped = snap_option_price(orig_px, min_ticks=min_ticks, mode=alt_mode)
                    if snapped != orig_px:
                        snap_updates = {'limit_price': snapped}
                        if (
                            intent.effect == 'open'
                            and intent.side == 'buy'
                            and getattr(intent, 'direction', 'debit') == 'debit'
                            and len(intent.legs) <= 1
                        ):
                            snapped_loss = round(snapped * 100.0 * float(intent.quantity), 2)
                            cost_delta = round((snapped - orig_px) * 100.0 * float(intent.quantity), 2)
                            snap_updates['planned_loss'] = snapped_loss
                            if hasattr(intent, 'maximum_loss'):
                                snap_updates['maximum_loss'] = snapped_loss
                            if getattr(intent, 'expected_net_profit', None) is not None:
                                snap_updates['expected_net_profit'] = round(float(intent.expected_net_profit) - cost_delta, 2)
                        intent = replace(intent, **snap_updates)
                        snapped_flag = True
                        args = self.payload(intent)
                        review_args = {k: v for k, v in args.items() if k != 'ref_id'}
                        review = self.broker.call('review_' + intent.asset + '_order', review_args)
                        checks = review.get('order_checks') if isinstance(review, dict) else None
            # Missing, unknown, or nonempty warnings require explicit supported handling.
            if checks is None or not isinstance(checks, dict) or checks:
                return {'state': 'blocked', 'reason': 'Broker review did not explicitly clear order'}

            # L08: Post-review market quote freshness, exit-side slippage & BBO re-validation.
            quote_refresher = refresh_quote if refresh_quote is not None else self.refresh_quote
            refreshed_flag = False
            emergency_override_used = False
            if quote_refresher is not None:
                try:
                    fresh_q = _invoke_quote_refresher(quote_refresher, intent, account)
                except Exception as exc_rq:
                    self.ledger.record(
                        'decision:post_review:' + intent.ref_id,
                        'risk_decision',
                        {
                            'allowed': False,
                            'reason': f'Post-review quote refresh failed: {exc_rq}',
                            'config_hash': self.config_hash,
                            'intent': intent.to_dict(),
                        },
                    )
                    return {'state': 'blocked', 'reason': f'Post-review quote refresh failed: {exc_rq}', 'config_hash': self.config_hash}
                if not isinstance(fresh_q, dict):
                    return {'state': 'blocked', 'reason': 'Post-review quote refresh returned no quote', 'config_hash': self.config_hash}

                # Strictly validate refreshed quote age, provenance, uncrossed bid/ask, symbol, and contract identity
                is_offhours_pr = getattr(intent, 'market_hours', 'regular_hours') in ('all_day_hours', 'extended_hours')
                close_spread_bps_pr = float(self._config.get('offhours_close_max_spread_bps', 150.0)) if intent.effect == 'close' else None
                close_obs_max_age_pr = (
                    float(self._config.get('equity_close_venue_max_age_seconds', 60.0))
                    if (intent.asset == 'equity' and intent.effect == 'close')
                    else None
                )
                q_val_err = validate_quote(
                    fresh_q,
                    self._base_quote_max_age(intent),
                    allow_offhours=is_offhours_pr,
                    max_offhours_spread_bps=close_spread_bps_pr,
                    max_observed_age=close_obs_max_age_pr,
                )
                if not q_val_err and fresh_q.get('symbol') != intent.symbol:
                    q_val_err = 'Post-review quote and order symbol mismatch'
                if (
                    not q_val_err
                    and intent.asset == 'option'
                    and len(intent.legs) == 1
                    and fresh_q.get('instrument_id')
                    and fresh_q.get('instrument_id') != (intent.legs[0] or {}).get('option_id')
                ):
                    q_val_err = 'Post-review option quote contract mismatch'
                if q_val_err:
                    self.ledger.record(
                        'decision:post_review:' + intent.ref_id,
                        'risk_decision',
                        {
                            'allowed': False,
                            'reason': f'Post-review quote invalid: {q_val_err}',
                            'config_hash': self.config_hash,
                            'orig_quote': orig_quote,
                            'refreshed_quote': fresh_q,
                            'intent': intent.to_dict(),
                        },
                    )
                    return {'state': 'blocked', 'reason': f'Post-review quote invalid: {q_val_err}', 'config_hash': self.config_hash}

                post_eval = self._evaluate_post_review_quote(intent, orig_quote, fresh_q, args=args)
                if not post_eval['ok']:
                    self.ledger.record(
                        'decision:post_review:' + intent.ref_id,
                        'risk_decision',
                        {
                            'allowed': False,
                            'reason': post_eval['reason'],
                            'config_hash': self.config_hash,
                            'orig_quote': orig_quote,
                            'refreshed_quote': fresh_q,
                            'slippage_audit': post_eval.get('audit') or {},
                            'intent': intent.to_dict(),
                        },
                    )
                    return {'state': 'blocked', 'reason': post_eval['reason'], 'config_hash': self.config_hash}
                if post_eval.get('emergency_override'):
                    emergency_override_used = True
                    aud = post_eval.get('audit') or {}
                    self._record_emergency_slippage_override(
                        intent,
                        phase='post_review',
                        ref_price=aud.get('reference_price', 0.0),
                        orig_quote=orig_quote,
                        checked_quote=fresh_q,
                        spread_pct=aud.get('refreshed_spread_pct', 0.0),
                        slippage_pct=aud.get('exit_slippage_pct', 0.0),
                        max_slippage_pct=aud.get('max_slippage_pct', 0.0),
                        detail=aud.get('breach_detail', ''),
                    )
                intent = replace(intent, quote=fresh_q)
                refreshed_flag = True
                grace_s = 0.0
            else:
                # Only allow bounded review-latency grace for short-horizon quotes (<= 30s);
                # never add extra grace on top of already-generous 300s quote allowances (L08).
                review_elapsed = max(0.0, time.monotonic() - review_t0)
                base_max_age = self._base_quote_max_age(intent)
                if base_max_age <= 30.0:
                    grace_s = min(15.0, max(float(self._config.get('review_quote_grace_seconds', 5.0)), review_elapsed + 2.0))
                else:
                    grace_s = 0.0

            decision = self.risk.evaluate(intent, account, quote_grace_seconds=grace_s)
            if snapped_flag or refreshed_flag or not decision.allowed:
                self.ledger.record(
                    'decision:post_review:' + intent.ref_id,
                    'risk_decision',
                    {
                        'allowed': decision.allowed,
                        'reason': decision.reason,
                        'snapped': snapped_flag,
                        'quote_refreshed': refreshed_flag,
                        'emergency_slippage_override': emergency_override_used,
                        'config_hash': decision.config_hash or self.config_hash,
                        'effective_limits': decision.effective_limits,
                        'binding_constraint': decision.binding_constraint,
                        'intent': intent.to_dict(),
                    },
                )
            if not decision.allowed:
                return {'state': 'blocked', 'reason': decision.reason, 'config_hash': decision.config_hash or self.config_hash}
            self.ledger.reserve(intent, decision)
            self.ledger.update_intent(intent.ref_id, 'submitting')
            try:
                result = self.broker.call('place_' + intent.asset + '_order', args)
                order = result.get('order') if isinstance(result, dict) else None
                if not isinstance(order, dict) or not order.get('id') or not order.get('state'):
                    raise BrokerError('Broker did not return a complete order')
                self.ledger.update_intent(intent.ref_id, order['state'], order['id'])
                self.ledger.broker_order(intent.asset, order)
                out = {
                    'state': order['state'],
                    'order_id': order['id'],
                    'limit_price': intent.limit_price,
                    'config_hash': decision.config_hash or self.config_hash,
                }
                if emergency_override_used:
                    out['emergency_slippage_override'] = True
                return out
            except UnknownSubmission:
                self.ledger.update_intent(intent.ref_id, 'unknown')
                raise
            except BrokerError as exc:
                if 'Broker rejected tool request' in str(exc):
                    self.ledger.update_intent(intent.ref_id, 'rejected')
                    return {'state': 'rejected', 'reason': str(exc)}
                self.ledger.update_intent(intent.ref_id, 'unknown')
                raise
            except Exception:
                self.ledger.update_intent(intent.ref_id, 'unknown')
                raise

    def _evaluate_post_review_quote(self, intent, orig_quote, fresh_quote, *, args=None) -> dict:
        """Validate refreshed BBO, exit-side price, and spread width against slippage policy (L08)."""
        try:
            orig_bid = float(orig_quote.get('bid') or 0.0)
            orig_ask = float(orig_quote.get('ask') or 0.0)
            new_bid = float(fresh_quote.get('bid') or 0.0)
            new_ask = float(fresh_quote.get('ask') or 0.0)
        except (TypeError, ValueError):
            return {'ok': False, 'reason': 'Post-review quote has non-numeric bid/ask', 'emergency_override': False, 'audit': {}}
        if not (math.isfinite(new_bid) and math.isfinite(new_ask) and new_bid > 0.0 and new_ask >= new_bid):
            return {'ok': False, 'reason': 'Post-review quote has invalid or crossed bid/ask', 'emergency_override': False, 'audit': {}}

        max_drift = float(self._config.get('post_review_max_bbo_drift_pct', 0.05))
        limit_px = float(intent.limit_price)
        side_l = str(intent.side).strip().lower()
        effect_l = str(intent.effect).strip().lower()
        new_mid = (new_bid + new_ask) / 2.0
        new_spread_pct = (new_ask - new_bid) / new_mid if new_mid > 0.0 else 0.0
        eff_max_slip = self._effective_max_slippage_pct(intent, args)
        is_emergency = bool(getattr(intent, 'emergency_exit_authorized', False)) and effect_l == 'close'

        if side_l == 'buy':
            if effect_l == 'open':
                # A passive buy limit (strictly below original ask) that crosses a dropped ask changes execution from maker to taker!
                if orig_ask > 0.0 and limit_px < orig_ask - 1e-9 and new_ask <= limit_px + 1e-9:
                    return {
                        'ok': False,
                        'reason': (
                            f'Post-review BBO shifted: passive buy limit ${limit_px:.2f} crossed refreshed ask '
                            f'${new_ask:.2f} (was ${orig_ask:.2f})'
                        ),
                        'emergency_override': False,
                        'audit': {},
                    }
                if orig_ask > 0.0 and ((new_ask - orig_ask) / orig_ask) > max_drift + 1e-9:
                    return {
                        'ok': False,
                        'reason': f'Post-review BBO drifted adversely: ask moved from ${orig_ask:.2f} to ${new_ask:.2f}',
                        'emergency_override': False,
                        'audit': {},
                    }
            if eff_max_slip is not None:
                ref_ask = orig_ask if orig_ask > 0.0 else limit_px
                ask_slip = ((new_ask - ref_ask) / ref_ask) if ref_ask > 0.0 else 0.0
                if new_spread_pct > eff_max_slip + 1e-9 or ask_slip > eff_max_slip + 1e-9:
                    detail = (
                        f'Post-review buy slippage guard breached: refreshed ask ${new_ask:.2f} '
                        f'(ref ${ref_ask:.2f}, slippage={ask_slip:.4f}, spread={new_spread_pct:.4f} > '
                        f'max_slippage_pct={eff_max_slip:.4f})'
                    )
                    audit = {
                        'reference_price': ref_ask,
                        'refreshed_spread_pct': new_spread_pct,
                        'exit_slippage_pct': ask_slip,
                        'max_slippage_pct': eff_max_slip,
                        'breach_detail': detail,
                    }
                    if is_emergency:
                        return {'ok': True, 'reason': '', 'emergency_override': True, 'audit': audit}
                    return {'ok': False, 'reason': detail, 'emergency_override': False, 'audit': audit}
        elif side_l == 'sell':
            if effect_l == 'open':
                if orig_bid > 0.0 and limit_px > orig_bid + 1e-9 and new_bid >= limit_px - 1e-9:
                    return {
                        'ok': False,
                        'reason': (
                            f'Post-review BBO shifted: passive sell limit ${limit_px:.2f} crossed refreshed bid '
                            f'${new_bid:.2f} (was ${orig_bid:.2f})'
                        ),
                        'emergency_override': False,
                        'audit': {},
                    }
                if orig_bid > 0.0 and ((orig_bid - new_bid) / orig_bid) > max_drift + 1e-9:
                    return {
                        'ok': False,
                        'reason': f'Post-review BBO drifted adversely: bid moved from ${orig_bid:.2f} to ${new_bid:.2f}',
                        'emergency_override': False,
                        'audit': {},
                    }
            if eff_max_slip is not None:
                ref_bid = orig_bid if orig_bid > 0.0 else limit_px
                bid_slip = ((ref_bid - new_bid) / ref_bid) if ref_bid > 0.0 else 0.0
                spread_breached = new_spread_pct > eff_max_slip + 1e-9
                bid_breached = bid_slip > eff_max_slip + 1e-9
                if spread_breached or bid_breached:
                    parts = []
                    if bid_breached:
                        parts.append(
                            f'refreshed exit bid ${new_bid:.2f} slipped {bid_slip:.4f} below reference ${ref_bid:.2f}'
                        )
                    if spread_breached:
                        parts.append(
                            f'refreshed spread {new_spread_pct:.4f} (${new_bid:.2f}/${new_ask:.2f}) exceeds {eff_max_slip:.4f}'
                        )
                    detail = (
                        f"Post-review exit slippage policy breached (max_slippage_pct={eff_max_slip:.4f}): "
                        + '; '.join(parts)
                    )
                    audit = {
                        'reference_price': ref_bid,
                        'refreshed_spread_pct': new_spread_pct,
                        'exit_slippage_pct': bid_slip,
                        'max_slippage_pct': eff_max_slip,
                        'breach_detail': detail,
                    }
                    if is_emergency:
                        return {'ok': True, 'reason': '', 'emergency_override': True, 'audit': audit}
                    return {'ok': False, 'reason': detail, 'emergency_override': False, 'audit': audit}
        return {'ok': True, 'reason': '', 'emergency_override': False, 'audit': {}}

    def _check_post_review_bbo(self, intent, orig_quote, fresh_quote, *, args=None) -> str:
        """Backward-compatible string-error wrapper around `_evaluate_post_review_quote` (L08)."""
        res = self._evaluate_post_review_quote(intent, orig_quote, fresh_quote, args=args)
        return '' if res['ok'] else res['reason']

    @staticmethod
    def payload(intent):
        args = {
            'account_number': intent.account_number,
            'type': 'limit',
            'quantity': str(intent.quantity),
            'time_in_force': 'gfd',
            'ref_id': intent.ref_id,
        }
        if intent.asset == 'equity':
            px_str = (
                f'{intent.limit_price:.4f}'.rstrip('0').rstrip('.')
                if (0 < intent.limit_price < 1.0 and round(intent.limit_price, 2) != round(intent.limit_price, 4))
                else f'{intent.limit_price:.2f}'
            )
            args.update(
                symbol=intent.symbol,
                side=intent.side,
                limit_price=px_str,
                market_hours=intent.market_hours,
            )
            order_type = str(getattr(intent, 'order_type', 'limit') or 'limit').strip().lower()
            allow_frac_mkt = bool(getattr(intent, 'allow_fractional_market_residual', False))
            max_slip = getattr(intent, 'max_slippage_pct', None)
            has_slip_bound = max_slip is not None and float(max_slip) > 0.0
            if intent.quantity != int(intent.quantity):
                if intent.effect != 'close' or intent.market_hours != 'regular_hours':
                    raise ValueError('Fractional entry or outside-session market order prohibited')
                # L08: NEVER silently strip limit_price into an unbounded market order!
                # Require explicit intent authorization (allow_fractional_market_residual=True or
                # explicit order_type='market' or explicit max_slippage_pct guard).
                if not (allow_frac_mkt or order_type == 'market' or has_slip_bound):
                    raise ValueError(
                        'Fractional equity close requires explicit authorization '
                        '(allow_fractional_market_residual=True, order_type="market", or max_slippage_pct) '
                        'rather than silently converting a limit order to an unbounded market order'
                    )
                args['type'] = 'market'
                del args['limit_price']
            elif order_type == 'market':
                if intent.effect != 'close' or intent.market_hours != 'regular_hours':
                    raise ValueError('Market order prohibited for entries or outside regular_hours')
                args['type'] = 'market'
                del args['limit_price']
            elif (
                intent.effect == 'close'
                and intent.side == 'sell'
                and getattr(intent, 'market_hours', 'regular_hours') != 'all_day_hours'
                and getattr(intent, 'tax_lots', ())
            ):
                norm_lots = []
                for x in intent.tax_lots:
                    if isinstance(x, dict):
                        lot_id = str(x.get('open_lot_id') or x.get('id') or '').strip()
                        lot_qty = str(x.get('quantity') or '').strip()
                        if lot_id and lot_qty:
                            norm_lots.append({'open_lot_id': lot_id, 'quantity': lot_qty})
                if norm_lots:
                    args['tax_lots'] = norm_lots
        else:
            # Robinhood MCP place_option_order compliant payload
            legs_payload = [dict(l) for l in intent.legs] if intent.legs else []
            args.update(
                quantity=str(int(intent.quantity)),
                price=f'{abs(float(intent.limit_price)):.2f}',
                direction=getattr(intent, 'direction', 'debit'),
                legs=legs_payload,
            )
            if getattr(intent, 'market_hours', None) and intent.market_hours != 'regular_hours':
                args['market_hours'] = intent.market_hours
            if getattr(intent, 'stop_price', 0.0) and float(intent.stop_price) > 0:
                args['stop_price'] = f'{abs(float(intent.stop_price)):.2f}'
        return args


Executor = ExecutionService
