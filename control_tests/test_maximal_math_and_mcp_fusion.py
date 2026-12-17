"""
Hermetic verification suite for the Maximal Mathematical, GPU Hardware,
Simplex Optimization, and Robinhood MCP Sensor Fusion enhancements.

Covers:
1. Cont-Kukanov-Stoikov Level 2 Order Book Imbalance (OBI_5), Stoikov Microprice,
   ask-wall veto, and Controller.screen_entries Level 2 execution pegging.
2. Marchenko-Pastur Random Matrix Theory (RMT) covariance denoising + SPD variance
   preservation & Barndorff-Nielsen-Shephard 5m Realized Bipower Variation + VWAP
   (filtering interpolated synthetic gap bars).
3. 10-Factor Orthogonalized & Platt-Calibrated Newton-IRLS Ridge Predictor
   (extract_10factor_features, train_baseline, predict) with 3D & 10D compatibility.
4. QuantumPortfolioOptimizer RMT covariance denoising & Kullback-Leibler Entropic
   Mirror Descent simplex solver beating random Dirichlet sampling on corner optima.
5. Continuous-Time Ito-BSM Net Carry & Extrinsic Bleed Optimal Stop (theta_bleed_stop),
   live VIX / Variance Risk Premium (VRP) regime detection, and Two-Tier Fast/Slow
   Controller reconciliation loop.
6. Batched 3D Sobol QMC CUDA kernel & 2D IV Smile Manifold (when torch is present).
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
try:
    import pytest
except ImportError:
    pytest = None

from engine.qlab_quantum_portfolio_optimizer import QuantumPortfolioOptimizer
from trading_control.ledger import Ledger
from trading_control.quant_worker import (
    compute_intraday_bipower_and_vwap,
    marchenko_pastur_denoise_covariance,
)
from trading_control.research import (
    extract_10factor_features,
    predict,
    train_baseline,
)
from trading_control.service import (
    Controller,
    compute_option_ito_carry_rate,
    compute_order_book_microstructure,
)
from trading_control.types import utcnow


class _MockMCPBroker:
    """Hermetic mock broker supporting Level 2 order books, quotes, orders, and positions."""

    def __init__(self, schemas=None, handlers=None):
        base_schemas = {
            "get_accounts": {},
            "get_portfolio": {},
            "get_equity_positions": {},
            "get_option_positions": {},
            "get_equity_orders": {},
            "get_option_orders": {},
            "get_advanced_orders": {},
            "get_crypto_positions": {},
            "get_equity_quotes": {},
            "get_option_quotes": {},
            "get_option_instruments": {},
            "review_equity_order": {},
            "place_equity_order": {},
            "review_option_order": {},
            "place_option_order": {},
            "cancel_option_order": {},
        }
        if schemas:
            base_schemas.update({k: ({} if v is True else v) for k, v in schemas.items()})
        self.schemas = base_schemas
        self.handlers = handlers or {}
        self.calls = []

    def call(self, tool, args):
        self.calls.append((tool, dict(args or {})))
        if tool in self.handlers:
            fn = self.handlers[tool]
            return fn(args) if callable(fn) else fn
        if tool == "get_accounts":
            return {
                "accounts": [
                    {
                        "account_number": "YOUR_RH_ACCOUNT_ID",
                        "rhs_account_number": "YOUR_RH_ACCOUNT_ID",
                        "type": "limited_margin",
                        "option_level": "option_level_2",
                        "agentic_allowed": True,
                    }
                ]
            }
        if tool == "get_portfolio":
            return {
                "total_value": "3500.00",
                "equity_value": "1000.00",
                "options_value": "200.00",
                "cash": "2300.00",
                "buying_power": {"buying_power": "2300.00"},
                "unsettled_funds": "0.00",
            }
        if tool in ("get_equity_positions", "get_option_positions"):
            return {"positions": []}
        if tool in ("get_equity_orders", "get_option_orders"):
            return {"orders": []}
        if tool == "get_advanced_orders":
            return {"advanced_orders": []}
        if tool == "get_crypto_positions":
            return {"results": []}
        if tool == "get_equity_quotes":
            syms = (args or {}).get("symbols") or []
            if isinstance(syms, str):
                syms = [s.strip() for s in syms.split(",") if s.strip()]
            now_s = utcnow()
            return {
                "results": [
                    {
                        "quote": {
                            "symbol": s,
                            "state": "active",
                            "has_traded": True,
                            "bid_price": "100.00",
                            "ask_price": "100.10",
                            "last_trade_price": "100.05",
                            "venue_bid_time": now_s,
                            "venue_ask_time": now_s,
                            "updated_at": now_s,
                        }
                    }
                    for s in syms
                ]
            }
        if tool in ("review_equity_order", "review_option_order"):
            return {"status": "ok", "alert": None, "order_checks": {}}
        if tool in ("place_equity_order", "place_option_order"):
            return {"order": {"id": "ord-123", "state": "submitted"}}
        return {}

    def pages(self, tool, args, key, max_pages=20):
        res = self.call(tool, args)
        return list((res or {}).get(key) or [])


class TestMaximalMathAndMcpFusion(unittest.TestCase):
    def test_level2_order_book_microstructure_and_ask_wall_veto(self):
        bull_book = {
            "symbol": "NVDA",
            "bids": [
                {"price": "140.00", "quantity": "1800"},
                {"price": "139.99", "quantity": "1200"},
                {"price": "139.98", "quantity": "900"},
            ],
            "asks": [
                {"price": "140.10", "quantity": "200"},
                {"price": "140.11", "quantity": "250"},
                {"price": "140.12", "quantity": "300"},
            ],
        }
        m_bull = compute_order_book_microstructure(bull_book)
        self.assertGreater(m_bull["obi_5"], 0.60)
        # Stoikov microprice = (1800 * 140.10 + 200 * 140.00) / 2000 = 140.09 > 140.05 mid
        self.assertAlmostEqual(m_bull["microprice"], 140.09, places=4)
        self.assertFalse(m_bull["ask_wall_veto"])

        wall_book = {
            "symbol": "PLTR",
            "bids": [{"price": "60.00", "quantity": "100"}],
            "asks": [{"price": "60.08", "quantity": "2500"}],
        }
        m_wall = compute_order_book_microstructure(wall_book)
        self.assertLess(m_wall["obi_5"], -0.80)
        self.assertLess(m_wall["microprice"], 60.01)
        self.assertTrue(m_wall["ask_wall_veto"])

    def test_marchenko_pastur_rmt_covariance_denoising(self):
        rng = np.random.default_rng(42)
        n_obs, n_assets = 120, 12
        market_factor = rng.normal(0.0, 0.02, size=(n_obs, 1))
        loadings = np.linspace(0.6, 1.4, n_assets).reshape(1, n_assets)
        idio_noise = rng.normal(0.0, 0.015, size=(n_obs, n_assets))
        rets = market_factor @ loadings + idio_noise
        sample_cov = np.cov(rets, rowvar=False) * 252.0

        cov_rmt, corr_rmt, meta = marchenko_pastur_denoise_covariance(rets, annualization=252.0)
        self.assertEqual(cov_rmt.shape, (n_assets, n_assets))
        self.assertEqual(corr_rmt.shape, (n_assets, n_assets))
        self.assertGreaterEqual(meta["rmt_signal_eigenvalues"], 1)
        self.assertLess(meta["rmt_signal_eigenvalues"], n_assets)
        np.testing.assert_allclose(cov_rmt, cov_rmt.T, atol=1e-10)
        np.testing.assert_allclose(np.diag(corr_rmt), np.ones(n_assets), atol=1e-6)
        eigvals = np.linalg.eigvalsh(cov_rmt)
        self.assertTrue(np.all(eigvals > 0.0))
        self.assertAlmostEqual(
            float(np.trace(cov_rmt)),
            float(np.trace(sample_cov)),
            delta=float(np.trace(sample_cov)) * 0.02,
        )

    def test_intraday_bipower_variation_and_vwap_ignores_interpolated_bars(self):
        bars = []
        px = 100.0
        for i in range(30):
            if i == 15:
                px *= 1.06  # +6% discrete jump!
            else:
                px *= 1.001 if (i % 2 == 0) else 0.9992
            bars.append(
                {
                    "begins_at": f"2026-11-10T15:{i:02d}:00Z",
                    "open_price": str(round(px * 0.999, 4)),
                    "high_price": str(round(px * 1.002, 4)),
                    "low_price": str(round(px * 0.998, 4)),
                    "close_price": str(round(px, 4)),
                    "volume": 10000,
                    "interpolated": False,
                }
            )
        # Inject an interpolated synthetic gap bar with extreme fake price that MUST be ignored
        bars.insert(
            10,
            {
                "begins_at": "2026-11-10T15:10:30Z",
                "open_price": "250.00",
                "high_price": "250.00",
                "low_price": "250.00",
                "close_price": "250.00",
                "volume": 999999,
                "interpolated": True,
            },
        )
        res = compute_intraday_bipower_and_vwap(bars)
        self.assertIsNotNone(res)
        self.assertEqual(res["bars_count"], 30)
        self.assertGreater(res["intraday_vwap"], 99.0)
        self.assertLess(res["intraday_vwap"], 110.0)
        # Because bar 15 had a +6% discrete jump, RV > BPV and jump_share > 0.35!
        self.assertGreater(res["intraday_rv"], res["intraday_bpv"])
        self.assertGreater(res["intraday_jump_share"], 0.35)

    def test_10factor_features_and_platt_calibrated_newton_irls_predictor(self):
        window_bars = []
        p_sym = 50.0
        for d in range(25):
            p_sym *= 1.006 if (d % 3 != 0) else 0.996
            window_bars.append(
                {
                    "open": round(p_sym * 0.997, 4),
                    "high": round(p_sym * 1.012, 4),
                    "low": round(p_sym * 0.991, 4),
                    "close": round(p_sym, 4),
                    "volume": 100000 + d * 2500,
                }
            )
        f10 = extract_10factor_features(window_bars, spy_10d_ret=0.015, xs_mom_rank=0.82)
        self.assertEqual(len(f10), 10)
        self.assertTrue(all(math.isfinite(x) for x in f10))

        # Train 10-factor Newton-IRLS L2 + Platt-calibrated model on 260 observed samples
        rng = np.random.default_rng(7)
        samples_10d = []
        for idx in range(260):
            x = rng.normal(0.0, 1.0, size=10)
            logit_true = 1.4 * x[0] + 0.9 * x[8] + 0.8 * x[9] - 0.7 * x[2]
            prob_true = 1.0 / (1.0 + math.exp(-logit_true))
            net_ret = 0.03 if rng.random() < prob_true else -0.02
            samples_10d.append(
                {
                    "features": x.tolist(),
                    "net_return": net_ret,
                    "observed": True,
                    "synthetic": False,
                    "label_end": f"2026-10-{(idx % 28) + 1:02d}",
                }
            )

        model_10d = train_baseline(samples_10d, calibrate_platt=True)
        self.assertEqual(len(model_10d["weights"]), 10)
        self.assertEqual(model_10d["kind"], "orthogonal_ridge_logistic_10d")
        self.assertIn("platt_a", model_10d)
        self.assertIn("platt_b", model_10d)

        bull_x = [2.0, 1.0, -0.8, 0.2, 0.1, 0.4, -0.1, 0.5, 1.5, 1.5]
        bear_x = [-2.0, -1.0, 1.2, -0.2, -0.1, -0.4, -0.8, -0.5, -1.5, -1.5]
        p_bull = predict(model_10d, bull_x)
        p_bear = predict(model_10d, bear_x)
        self.assertGreater(p_bull, 0.70)
        self.assertLess(p_bear, 0.30)

        # Verify 3-feature legacy compatibility remains 100% preserved
        samples_3d = [{**s, "features": s["features"][:3]} for s in samples_10d]
        model_3d = train_baseline(samples_3d)
        self.assertEqual(len(model_3d["weights"]), 3)
        self.assertEqual(model_3d["kind"], "logistic_baseline")
        self.assertTrue(0.01 <= predict(model_3d, [0.05, 0.10, 0.02]) <= 0.99)

    def test_qtpo_entropic_mirror_descent_simplex_solver_beats_random_dirichlet(self):
        rng = np.random.default_rng(123)
        n_assets, n_obs = 25, 252
        mu = np.full(n_assets, 0.03, dtype=np.float64)
        mu[0] = 0.45
        mu[1] = 0.40
        ret_scenarios = rng.normal(0.0, 0.20 / math.sqrt(252.0), size=(n_obs, n_assets))
        ret_scenarios[:, 0] += 0.45 / 252.0
        ret_scenarios[:, 1] += 0.40 / 252.0

        cov_denoised = QuantumPortfolioOptimizer.denoise_covariance_rmt(ret_scenarios, annual_factor=252.0)
        self.assertEqual(cov_denoised.shape, (n_assets, n_assets))

        downside_r = np.minimum(ret_scenarios, 0.0)
        downside_cov = np.cov(downside_r, rowvar=False) * 252.0 + np.eye(n_assets) * 1e-4

        opt = QuantumPortfolioOptimizer()
        md_sol = opt._solve_entropic_mirror_descent(
            returns_arr=ret_scenarios,
            expected_returns=mu,
            cov_matrix_np=cov_denoised,
            downside_cov_np=downside_cov,
            risk_free_rate=0.0425,
            annual_factor=252.0,
            max_weight=0.35,
            steps=220,
        )
        for key in ("kelly", "sharpe", "sortino", "min_var"):
            w = md_sol[key]
            self.assertEqual(w.shape, (n_assets,))
            self.assertAlmostEqual(float(np.sum(w)), 1.0, places=4)
            self.assertTrue(np.all(w >= -1e-7))

        # Assets 0 and 1 dominate expected return -> Entropic Mirror Descent concentrates weight on 0 & 1!
        self.assertGreater(float(md_sol["sharpe"][0] + md_sol["sharpe"][1]), 0.65)
        self.assertGreater(float(md_sol["kelly"][0] + md_sol["kelly"][1]), 0.55)
        self.assertLessEqual(float(np.max(md_sol["kelly"])), 0.35 + 1e-4)

    def test_ito_bsm_carry_bleed_stop_vix_regime_and_two_tier_reconcile(self):
        # 1. Test compute_option_ito_carry_rate directly
        bleed_rate = compute_option_ito_carry_rate(
            spot=100.0,
            strike=102.0,
            dte_days=5,
            mid_mark=1.50,
            option_type="call",
            delta=0.30,
            gamma=0.01,
            theta_daily=-0.22,
            vega=0.05,
            iv=0.32,
            mu_daily=0.0,
            sigma_daily=0.012,
        )
        self.assertLessEqual(bleed_rate, -0.10)

        pos_carry = compute_option_ito_carry_rate(
            spot=100.0,
            strike=100.0,
            dte_days=14,
            mid_mark=1.50,
            option_type="call",
            delta=0.55,
            gamma=0.08,
            theta_daily=-0.08,
            vega=0.10,
            iv=0.35,
            mu_daily=0.012,
            sigma_daily=0.035,
        )
        self.assertGreater(pos_carry, 0.0)

        # 2. Test Controller integration: VIX panic regime, Two-Tier Fast Reconcile, L2 Ask-Wall Veto & Theta-Bleed Stop
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database" / "research").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)

            model_payload = {
                "version": "test_v1",
                "kind": "logistic_baseline",
                "weights": [2.0, 1.5, -1.0],
                "intercept": 0.4,
                "mean": [0.0, 0.0, 0.02],
                "scale": [0.05, 0.10, 0.02],
            }
            (root / "database" / "research" / "baseline_candidate.json").write_text(
                json.dumps(model_payload), encoding="utf-8"
            )
            cfg = {
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "mode": "live",
                "extended_hours_enabled": True,
                "options_trading_enabled": True,
                "crypto_trading_enabled": False,
                "poll_seconds": 8,
                "requests_per_second": 3,
                "two_tier_fast_reconcile_enabled": True,
                "quote_max_age_seconds": 30,
                "option_quote_max_age_seconds": 300,
                "account_max_age_seconds": 60,
                "max_positions": 35,
                "pilot_risk_fraction": 0.01,
                "production_risk_fraction": 0.015,
                "absolute_risk_fraction": 0.02,
                "aggregate_risk_fraction": 0.12,
                "issuer_fraction": 0.20,
                "theme_fraction": 0.40,
                "options_loss_fraction": 0.15,
                "cash_reserve_fraction": 0.05,
                "daily_loss_fraction": 0.03,
                "weekly_loss_fraction": 0.06,
                "drawdown_fraction": 0.15,
                "adaptive_limit_pricing_enabled": True,
                "models": {
                    "momentum_baseline": {
                        "model_path": "database/research/baseline_candidate.json",
                        "stop_fraction": 0.05,
                    }
                },
                "themes": {"NVDA": "ai", "PLTR": "ai"},
                "symbols": [f"SYM{i}" for i in range(25)] + ["SPY", "QQQ", "NVDA", "PLTR"],
            }
            cfg_path = root / "trading_control" / "config.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

            quote_batches = []

            def _mock_eq_quotes(args):
                syms = args.get("symbols") or []
                if isinstance(syms, str):
                    syms = [s.strip() for s in syms.split(",") if s.strip()]
                quote_batches.append(list(syms))
                now_s = utcnow()
                return {
                    "results": [
                        {
                            "quote": {
                                "symbol": s,
                                "state": "active",
                                "has_traded": True,
                                "bid_price": "100.00",
                                "ask_price": "100.20",
                                "last_trade_price": "100.10",
                                "venue_bid_time": now_s,
                                "venue_ask_time": now_s,
                                "updated_at": now_s,
                            }
                        }
                        for s in syms
                    ]
                }

            def _mock_price_book(args):
                syms = args.get("symbols") or []
                out = []
                for s in syms:
                    if s == "PLTR":
                        out.append(
                            {
                                "symbol": "PLTR",
                                "bids": [{"price": "100.00", "quantity": "50"}],
                                "asks": [{"price": "100.20", "quantity": "4000"}],
                            }
                        )
                    else:
                        out.append(
                            {
                                "symbol": s,
                                "bids": [{"price": "100.00", "quantity": "1800"}],
                                "asks": [{"price": "100.20", "quantity": "200"}],
                            }
                        )
                return {"results": out}

            exp_5d = (datetime.now(timezone.utc).date() + timedelta(days=5)).isoformat()
            broker = _MockMCPBroker(
                schemas={"get_equity_price_book": True},
                handlers={
                    "get_equity_quotes": _mock_eq_quotes,
                    "get_equity_price_book": _mock_price_book,
                    "get_option_quotes": lambda a: {
                        "results": [
                            {
                                "quote": {
                                    "instrument_id": "cid-bleed-1",
                                    "bid_price": "1.42",
                                    "ask_price": "1.48",
                                    "mark_price": "1.45",
                                    "delta": "0.28",
                                    "gamma": "0.008",
                                    "vega": "0.03",
                                    "theta": "-0.24",
                                    "implied_volatility": "0.32",
                                    "updated_at": utcnow(),
                                }
                            }
                        ]
                    },
                },
            )
            ctrl = Controller(root, broker=broker)
            from trading_control.discovery_store import DiscoveryStore
            DiscoveryStore(root / "database" / "discovery.db").set(
                "news_health", {"status": "healthy", "observed_at": utcnow()}
            )
            ledger = ctrl.ledger

            # Tier-2 Full Reconcile (_daemon_loop_seq == 0) fetches all 29 universe symbols
            acct_full = ctrl.reconcile()
            self.assertEqual(len(acct_full["quotes"]), 29)
            self.assertEqual(sum(len(b) for b in quote_batches), 29)

            # Tier-1 Fast Reconcile (_daemon_loop_seq == 1) polls only rotating subset + benchmarks (< 15 syms)
            quote_batches.clear()
            ctrl._daemon_loop_seq = 1
            acct_fast = ctrl.reconcile()
            self.assertEqual(len(acct_fast["quotes"]), 29)
            self.assertLessEqual(sum(len(b) for b in quote_batches), 12)

            # Live VIX Panic Regime check
            now_iso = utcnow()
            feats_map = {
                s: {"features": [-0.02 if i < 4 else 0.005, 0.01, 0.015], "observed_at": now_iso}
                for i, s in enumerate(["SPY", "QQQ", "NVDA", "PLTR", "SYM0", "SYM1", "SYM2", "SYM3"])
            }
            feats_map["SPY"]["features"] = [-0.004, 0.02, 0.011]
            feats_map["QQQ"]["features"] = [-0.005, 0.02, 0.013]
            ledger.set("momentum_features", feats_map)
            ledger.set(
                "macro_indices",
                {
                    "vix_level": 29.5,
                    "vix_change_pct": 0.14,
                    "spx_level": 5800.0,
                    "ndx_level": 20500.0,
                    "observed_at": now_iso,
                },
            )
            reg = ctrl.compute_market_regime(account=acct_fast, features=feats_map, physics_map={})
            self.assertTrue(reg["is_bearish"])
            self.assertEqual(reg["regime"], "BEAR_DEFENSIVE")
            self.assertAlmostEqual(reg["vix_level"], 29.5, places=1)
            self.assertGreater(reg["vrp"], 0.05)

            # Screen entries: PLTR vetoed by L2 ask wall, NVDA pegged via Stoikov Microprice!
            ledger.set("macro_indices", {"vix_level": 15.0, "vix_change_pct": -0.02, "observed_at": now_iso})
            ledger.register_model(
                "test_v1",
                "production",
                {"walk_forward_mean": 0.025, "walk_forward_signals": 50, "conditional_net_return_by_symbol": {"NVDA": 0.03, "PLTR": 0.03}},
            )
            ledger.set(
                "momentum_features",
                {
                    "NVDA": {"features": [0.04, 0.09, 0.02], "observed_at": now_iso},
                    "PLTR": {"features": [0.045, 0.10, 0.02], "observed_at": now_iso},
                },
            )
            fake_session = {
                "open": True,
                "session": datetime.now(timezone.utc).date().isoformat(),
                "market_hours": "regular_hours",
                "is_extended": False,
                "mins_since_open": 45.0,
                "close": (datetime.now(timezone.utc) + timedelta(hours=4)).isoformat(),
            }
            with patch("trading_control.service.market_session", return_value=fake_session), patch(
                "trading_control.calendar.market_session", return_value=fake_session
            ):
                entries = ctrl.screen_entries(acct_full)
                entry_syms = [e["symbol"] for e in entries if e.get("symbol")]
                # PLTR had slightly higher momentum (0.045 vs 0.040) so it was evaluated FIRST, vetoed by L2 ask wall,
                # and NVDA was selected and pegged via Stoikov Microprice!
                self.assertEqual(entry_syms, ["NVDA"])
                with ledger.connect() as c:
                    eq_intents = [json.loads(r[0]) for r in c.execute("SELECT payload FROM intents").fetchall()]
                nvda_intent = next(it for it in eq_intents if it.get("asset") == "equity" and it.get("symbol") == "NVDA")
                self.assertGreaterEqual(nvda_intent["limit_price"], 100.16)
                self.assertLessEqual(nvda_intent["limit_price"], 100.19)

                # Continuous-Time Ito-BSM Theta-Bleed Stop in monitor_options()
                acct_with_bleed_opt = dict(acct_full)
                acct_with_bleed_opt["option_positions"] = {
                    "cid-bleed-1": {
                        "quantity": 1.0,
                        "side": "long",
                        "symbol": "NVDA",
                        "average_premium": 1.50,
                        "multiplier": 100.0,
                        "expiration_date": exp_5d,
                        "strike_price": 102.0,
                        "option_type": "call",
                        "theta": -0.24,
                        "gamma": 0.008,
                        "vega": 0.03,
                        "enable_carry_bleed_gate": True,
                    }
                }
                ctrl.monitor_options(acct_with_bleed_opt, fake_session)
            intents_all = []
            with ledger.connect() as c:
                for (p_raw,) in c.execute("SELECT payload FROM intents").fetchall():
                    intents_all.append(json.loads(p_raw))
            opt_close_intents = [
                it for it in intents_all if it.get("asset") == "option" and it.get("effect") == "close"
            ]
            self.assertEqual(len(opt_close_intents), 1)
            self.assertEqual(opt_close_intents[0]["symbol"], "NVDA")

    def test_perfect_storm_gate_and_live_mcp_analyst_earnings_schemas(self):
        from trading_control.universe_worker import UniverseWorker

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True)
            (root / "trading_control").mkdir(parents=True)
            cfg = json.loads(
                (Path(__file__).resolve().parent.parent / "trading_control" / "config.json").read_text(encoding="utf-8")
            )
            dcfg = json.loads(
                (Path(__file__).resolve().parent.parent / "trading_control" / "discovery_config.json").read_text(encoding="utf-8")
            )
            cfg["symbols"] = ["NVDA", "DIS", "SPY", "QQQ"]
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (root / "trading_control" / "discovery_config.json").write_text(json.dumps(dcfg), encoding="utf-8")

            today_str = datetime.now(timezone.utc).date().isoformat()
            broker = _MockMCPBroker(
                schemas={
                    "get_earnings_calendar": True,
                    "get_earnings_results": True,
                    "get_equity_analyst_ratings": True,
                    "get_indexes": True,
                    "get_index_quotes": True,
                    "get_scanner_filter_specs": True,
                    "preview_scan": True,
                    "get_equity_historicals": True,
                    "get_equity_fundamentals": True,
                },
                handlers={
                    "get_scanner_filter_specs": lambda a: {"filters": []},
                    "get_indexes": lambda a: {"results": [{"symbol": "VIX", "id": "vix-1"}]},
                    "get_index_quotes": lambda a: {"results": [{"instrument_id": "vix-1", "symbol": "VIX", "value": "18.5", "previous_close": "19.0"}]},
                    "get_earnings_calendar": lambda a: {
                        "results": [
                            {
                                "symbol": "NVDA",
                                "year": 2026,
                                "quarter": 3,
                                "eps": {"estimate": "2.48", "actual": None},
                                "report": {"date": today_str, "timing": "pm", "verified": True},
                            }
                        ]
                    },
                    "get_earnings_results": lambda a: {
                        "results": [
                            {
                                "symbol": a["symbol"],
                                "eps": {"estimate": "2.48", "actual": None if a["symbol"] == "NVDA" else "2.95"},
                                "report": {"date": today_str, "timing": "pm", "verified": True},
                            }
                        ]
                    },
                    "get_equity_analyst_ratings": lambda a: {
                        "results": [
                            {
                                "symbol": "NVDA",
                                "ratings": {
                                    "num_buy_ratings": 69,
                                    "num_hold_ratings": 3,
                                    "num_sell_ratings": 1,
                                    "high_price_target": "710.29",
                                    "low_price_target": "180.00",
                                    "mean_price_target": "331.42",
                                },
                            },
                            {"symbol": "DEAD", "ratings": None},
                        ]
                    },
                    "get_equity_historicals": lambda a: {"results": []},
                    "get_equity_fundamentals": lambda a: {"results": []},
                },
            )
            uw = UniverseWorker(root, broker=broker)
            uw.store.add_symbol("NVDA", "seed", name="NVIDIA Corp")
            uw.cycle()

            ar_map = uw.ledger.get("analyst_consensus_map") or {}
            self.assertIn("NVDA", ar_map)
            self.assertNotIn("DEAD", ar_map)
            self.assertAlmostEqual(ar_map["NVDA"]["mean_target"], 331.42, places=2)
            self.assertGreater(ar_map["NVDA"]["buy_ratio"], 0.90)

            er_map = uw.ledger.get("earnings_risk_map") or {}
            self.assertIn("NVDA", er_map)
            self.assertTrue(er_map["NVDA"]["binary_earnings_imminent"])

            ctrl = Controller(root, broker=broker)
            acct = {
                "equity": 3600.0,
                "equity_value": 3200.0,
                "cash": 400.0,
                "buying_power": 400.0,
                "options_maximum_loss": 0.0,
                "positions": {"DIS": {"quantity": 10.0, "sellable": 10.0, "market_value": 3200.0}},
            }
            # L05 hard floor clamps default continuation padding at max(hard_cash_floor, 0.30 * equity) = $1,080
            base_prof_hard = ctrl.compute_dynamic_options_risk_profile(acct)
            self.assertFalse(base_prof_hard["is_perfect_storm"])
            self.assertAlmostEqual(base_prof_hard["continuation_padding_usd"], 1080.0, delta=1.0)

            # With configured lower hard floor ($750 / 20%) in standard mode, verify normal 1/3 ($1,200) vs Perfect Storm ($750) relaxation
            ctrl.config["options_centric_mode"] = False
            ctrl.config["hard_cash_floor_usd"] = 750.0
            ctrl.config["hard_cash_floor_nav_fraction"] = 0.20
            ctrl.config["cash_floor_usd"] = 750.0
            ctrl.config["cash_floor_nav_fraction"] = 0.20
            base_prof = ctrl.compute_dynamic_options_risk_profile(acct)
            self.assertFalse(base_prof["is_perfect_storm"])
            self.assertAlmostEqual(base_prof["continuation_padding_usd"], 1200.0, delta=1.0)

            storm_cand = {
                "symbol": "NVDA",
                "type": "call",
                "gpu_mc_pop": 0.72,
                "gpu_first_passage_tp_pop": 0.74,
                "gpu_pathwise_ev": 28.0,
                "historical_replay_profit_fraction": 0.62,
                "historical_replay_mean_pnl": 35.0,
                "iv_surface_residual": -0.02,
                "underlying_obi5": 0.35,
                "earnings_iv_crush_veto": False,
            }
            phys_map = {"NVDA": {"rbergomi_vol_burst_prob": 0.25, "fokker_planck_pinn_drift": 0.02}}
            with patch.object(ctrl, "catalyst_score", return_value=(0.88, [])):
                storm_prof = ctrl.compute_dynamic_options_risk_profile(acct, candidate=storm_cand, physics_map=phys_map)
                self.assertTrue(storm_prof["is_perfect_storm"])
                self.assertAlmostEqual(storm_prof["continuation_padding_usd"], 750.0, delta=1.0)
                self.assertGreater(storm_prof["per_opt_budget"], base_prof["per_opt_budget"])

                # Vetoed by binary earnings IV-crush -> falls back strictly to 1/3 continuation padding
                veto_cand = dict(storm_cand, earnings_iv_crush_veto=True)
                veto_prof = ctrl.compute_dynamic_options_risk_profile(acct, candidate=veto_cand, physics_map=phys_map)
                self.assertFalse(veto_prof["is_perfect_storm"])
                self.assertAlmostEqual(veto_prof["continuation_padding_usd"], 1200.0, delta=1.0)

    def test_final_self_review_wiring_timing_and_db_invalidation(self):
        from datetime import datetime, timezone, timedelta
        from unittest.mock import MagicMock
        import zoneinfo
        from trading_control.calendar import market_session
        from trading_control.discovery_store import DiscoveryStore

        # 1. Verify tomorrow's Veterans Day open (2026-11-11 09:30 ET) exact timing & T+2 settlement holiday awareness
        ny = zoneinfo.ZoneInfo("America/New_York")
        open_bell = datetime(2026, 11, 11, 9, 30, 0, tzinfo=ny).astimezone(timezone.utc)
        ms = market_session(open_bell, include_extended=True)
        self.assertTrue(ms["open"])
        self.assertEqual(ms["market_hours"], "regular_hours")
        self.assertEqual(ms["session"], "2026-11-11")
        self.assertEqual(ms["open_time"], "2026-11-11T14:30:00+00:00")
        self.assertTrue(ms["is_settlement_holiday"])
        self.assertEqual(ms["next_settlement_date"], "2026-11-12")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database" / "research").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            cfg = {
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "mode": "live",
                "options_trading_enabled": True,
                "crypto_trading_enabled": False,
                "quote_max_age_seconds": 30,
                "option_quote_max_age_seconds": 300,
                "options_continuation_padding_usd": 1000.0,
                "options_continuation_padding_fraction": 1.0 / 3.0,
                "option_risk_fraction": 0.075,
                "options_loss_fraction": 0.15,
                "aggregate_risk_fraction": 0.12,
                "issuer_fraction": 0.20,
                "theme_fraction": 0.40,
                "cash_reserve_fraction": 0.05,
                "pilot_risk_fraction": 0.01,
                "production_risk_fraction": 0.015,
                "absolute_risk_fraction": 0.02,
                "daily_loss_fraction": 0.03,
                "weekly_loss_fraction": 0.06,
                "drawdown_fraction": 0.15,
                "max_positions": 35,
                "models": {},
                "symbols": ["NVDA", "DIS"],
                "themes": {"NVDA": "semis", "DIS": "media"},
            }
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            mock_broker = MagicMock()
            mock_broker.schemas = {}
            ctrl = Controller(root, broker=mock_broker)

            # 2. Verify live analyst mean_target + live_quote upside calculation without pre-baked target_upside_pct
            p_no_analyst = ctrl.compute_bayesian_kelly_posterior(
                "NVDA", 0.58, [0.02, 0.05, 0.02],
                live_quote={"bid": 199.90, "ask": 200.10, "last_trade_price": 200.00},
                analyst_info=None,
            )
            p_with_mean_tgt = ctrl.compute_bayesian_kelly_posterior(
                "NVDA", 0.58, [0.02, 0.05, 0.02],
                live_quote={"bid": 199.90, "ask": 200.10, "last_trade_price": 200.00},
                analyst_info={"buy_ratio": 0.94, "total_ratings": 73, "mean_target": 331.42},
            )
            self.assertGreater(p_with_mean_tgt, p_no_analyst + 0.015)

            # 3. Verify catalyst_score immediate DB/WAL signature invalidation upon new catalyst insert
            dstore = DiscoveryStore(root / "database" / "discovery.db")
            s0, _ = ctrl.catalyst_score("NVDA")
            self.assertEqual(s0, 0.0)
            now_iso = datetime.now(timezone.utc).isoformat()
            exp_iso = (datetime.now(timezone.utc) + timedelta(hours=12)).isoformat()
            dstore.catalyst("NVDA", "sec_8k", 1.0, 0.92, {"title": "NVDA major contract"}, exp_iso, observed_at=now_iso)
            s1, k1 = ctrl.catalyst_score("NVDA")
            self.assertGreater(s1, 0.80)
            self.assertEqual(k1, "sec_8k")

            # 4. Verify l2_obi fallback & Perfect Storm capital recirculation reserve unlock
            storm_l2 = {
                "contract_id": "cid-storm-1",
                "symbol": "NVDA",
                "type": "call",
                "gpu_mc_pop": 0.74,
                "gpu_first_passage_tp_pop": 0.75,
                "gpu_pathwise_ev": 30.0,
                "historical_replay_profit_fraction": 0.64,
                "historical_replay_mean_pnl": 40.0,
                "iv_surface_residual": -0.015,
                "l2_obi": -0.45,
                "earnings_iv_crush_veto": False,
            }
            phys_map = {"NVDA": {"rbergomi_vol_burst_prob": 0.26, "fokker_planck_pinn_drift": 0.02}}
            acct_recirc = {
                "equity": 3600.0,
                "cash": 50.0,
                "buying_power": 50.0,
                "options_value": 2450.0,
                "options_maximum_loss": 150.0,
                "real_liquidatable_assets": 1150.0,
                "positions": {
                    "DIS": {"quantity": 10.0, "sellable": 10.0, "average_cost": 100.0, "market_value": 1100.0}
                },
                "quotes": {
                    "DIS": {
                        "symbol": "DIS",
                        "bid": 110.0,
                        "ask": 110.05,
                        "last_trade_price": 110.0,
                        "observed_at": now_iso,
                        "received_at": now_iso,
                        "source": "robinhood",
                        "synthetic": False,
                    }
                },
                "orders": [],
            }
            # Opposing l2_obi = -0.45 blocks Perfect Storm on call
            prof_opp = ctrl.compute_dynamic_options_risk_profile(acct_recirc, candidate=storm_l2, physics_map=phys_map)
            self.assertFalse(prof_opp["is_perfect_storm"])
            # Supportive l2_obi = +0.35 unlocks Perfect Storm; under default L05 hard floor ($1,080 = 30% * $3,600) padding stays >= $1,080
            storm_l2["l2_obi"] = 0.35
            prof_sup_hard = ctrl.compute_dynamic_options_risk_profile(acct_recirc, candidate=storm_l2, physics_map=phys_map)
            self.assertTrue(prof_sup_hard["is_perfect_storm"])
            self.assertEqual(prof_sup_hard["continuation_padding_usd"], 1080.0)
            # With explicit lower hard ceiling ($750 / 20%), Perfect Storm drops padding from $1,200 -> $750 (headroom > $200)
            ctrl.config["hard_cash_floor_usd"] = 750.0
            ctrl.config["hard_cash_floor_nav_fraction"] = 0.20
            ctrl.config["cash_floor_usd"] = 750.0
            ctrl.config["cash_floor_nav_fraction"] = 0.20
            prof_sup = ctrl.compute_dynamic_options_risk_profile(acct_recirc, candidate=storm_l2, physics_map=phys_map)
            self.assertTrue(prof_sup["is_perfect_storm"])
            self.assertEqual(prof_sup["continuation_padding_usd"], 750.0)

            # Standard recirculation without candidate rejects ($1,150 real_liq - $200 < $1,200 standard 1/3 floor)
            ctrl.executor = MagicMock()
            ctrl.executor.submit.return_value = {"state": "submitted", "order_id": "ord-trim-1"}
            no_storm_trim = ctrl._propose_recirculation_trim(
                acct_recirc, 200.0, "NVDA", 0.90, ms, "regular_hours", False, for_option=True, dynamic_scale=1.5
            )
            self.assertIsNone(no_storm_trim)
            # Perfect Storm recirculation succeeds ($1,150 - $200 = $950 >= $750 Perfect Storm floor)
            storm_trim = ctrl._propose_recirculation_trim(
                acct_recirc, 200.0, "NVDA", 0.92, ms, "regular_hours", False,
                for_option=True, dynamic_scale=2.5, candidate=storm_l2, physics_map=phys_map
            )
            self.assertIsNotNone(storm_trim)
            self.assertEqual(storm_trim["symbol"], "DIS")

            # 5. Verify monitor_options falls back to discovery.db:option_research when contract is rotated out of top-30
            dstore.research(
                "option_research",
                "cid-held-rot",
                {"contract_id": "cid-held-rot", "symbol": "NVDA", "type": "call", "gpu_optimal_tp_pct": 50.0, "gpu_mc_pop": 0.72},
                updated_at=now_iso,
            )
            ctrl.ledger.set("option_discovery", {"observed_at": now_iso, "candidates": []})
            ctrl.broker.call.return_value = {
                "results": [
                    {
                        "quote": {
                            "instrument_id": "cid-held-rot",
                            "bid_price": "1.35",
                            "ask_price": "1.37",
                            "mark_price": "1.36",
                            "delta": "0.55",
                            "implied_volatility": "0.35",
                            "updated_at": now_iso,
                        }
                    }
                ]
            }
            acct_mon = {
                "equity": 3600.0,
                "cash": 500.0,
                "buying_power": 500.0,
                "positions": {},
                "orders": [],
                "option_positions": {
                    "cid-held-rot": {
                        "instrument_id": "cid-held-rot",
                        "symbol": "NVDA",
                        "side": "long",
                        "option_type": "call",
                        "strike": 200.0,
                        "quantity": 1.0,
                        "average_premium": 1.00,
                        "multiplier": 100.0,
                        "expiration_date": "2026-11-13",
                        "use_gpu_optimal_tp": True,
                    }
                },
            }
            # Without GPU TP fallback (35% * (0.30/0.35) * ~1.10 = ~33.0%), +35% would trigger exit;
            # With GPU TP=50% blended from option_research (~38.1% target), +35% holds and +41% exits!
            exits_hold = ctrl.monitor_options(acct_mon, ms)
            self.assertEqual(exits_hold, [])
            ctrl.broker.call.return_value["results"][0]["quote"]["bid_price"] = "1.41"
            ctrl.broker.call.return_value["results"][0]["quote"]["ask_price"] = "1.43"
            exits_tp = ctrl.monitor_options(acct_mon, ms)
            self.assertEqual(len(exits_tp), 1)
            self.assertEqual(exits_tp[0]["reason"], "profit")


def test_batched_sobol_cuda_pricer_and_iv_smile_manifold():
    if pytest is not None:
        torch = pytest.importorskip("torch")
        if not isinstance(getattr(torch, "__version__", None), str):
            pytest.skip("Real PyTorch required (runs in CUDA venv)")
    else:
        import torch
    import sys

    camp_dir = str(Path(__file__).resolve().parent.parent / "Options_Trading_Campaign")
    if camp_dir not in sys.path:
        sys.path.insert(0, camp_dir)
    from gpu_options_pricer import GPUOptionsPricer, PricingEngineConfig

    pricer = GPUOptionsPricer(config=PricingEngineConfig(paths=16384, steps=12, seed=42))
    chain_cands = []
    for k_strike, iv_mkt in [(95.0, 0.34), (98.0, 0.31), (100.0, 0.30), (102.0, 0.305), (105.0, 0.24), (108.0, 0.33)]:
        chain_cands.append(
            {
                "contract_id": f"cid-{int(k_strike)}",
                "symbol": "NVDA",
                "expiration_date": "2026-12-04",
                "spot": 100.0,
                "strike": k_strike,
                "dte": 24,
                "implied_volatility": iv_mkt,
            }
        )
    manifold = pricer.fit_iv_smile_manifold(chain_cands, risk_free_rate=0.045)
    assert "cid-105" in manifold
    assert manifold["cid-105"]["iv_surface_residual"] < -0.03
    assert manifold["cid-105"]["smile_convexity"] >= 0.0

    specs = [
        {
            "contract_id": "call-atm",
            "S0": 100.0,
            "K": 100.0,
            "T": 21.0 / 365.0,
            "r": 0.045,
            "sigma": 0.30,
            "option_type": "call",
            "ask_price": 3.40,
            "bid_price": 3.30,
            "sentiment_score": 0.65,
            "order_flow_imbalance": 0.40,
        },
        {
            "contract_id": "put-otm",
            "S0": 100.0,
            "K": 96.0,
            "T": 21.0 / 365.0,
            "r": 0.045,
            "sigma": 0.32,
            "option_type": "put",
            "ask_price": 1.65,
            "bid_price": 1.55,
            "sentiment_score": -0.60,
            "order_flow_imbalance": -0.35,
        },
    ]
    results = pricer.price_contracts_batched(specs, paths=16384, steps=12)
    assert len(results) == 2
    for r in results:
        assert r["mc_price"] > 0.0
        assert r["lsm_price"] >= r["mc_price"] - 0.15
        assert 0.0 <= r["mc_pop"] <= 1.0
        assert 0.0 <= r["first_passage_tp_pop"] <= 1.0
        assert 20.0 <= r["optimal_tp_pct"] <= 50.0
        assert math.isfinite(r["vanna"]) and math.isfinite(r["charm"]) and math.isfinite(r["vomma"]) and math.isfinite(r["speed"])


def test_exit_signal_completeness_same_cycle_repeg_and_held_gpu_tp():
    """Verifies real-broker equity/option exit cancel-and-repeg in the same cycle (when shares_available_for_sells == 0),
    live BULL_EXPANSION macro regime runner dip scaling, partial-scaleout retry resilience, and held-contract GPU optimal TP."""
    import uuid
    from unittest.mock import MagicMock, patch

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "database" / "research").mkdir(parents=True, exist_ok=True)
        (root / "trading_control").mkdir(parents=True, exist_ok=True)
        (root / "logs").mkdir(parents=True, exist_ok=True)

        cfg_src = json.loads(
            (Path(__file__).resolve().parent.parent / "trading_control" / "config.json").read_text(encoding="utf-8-sig")
        )
        cfg_src["quote_max_age_seconds"] = 60
        cfg_src["option_quote_max_age_seconds"] = 300
        cfg_src["options_centric_mode"] = False
        cfg_src["equity_entries_enabled"] = True
        cfg_src["equity_unwind_mode"] = "none"
        cfg_src["equity_unwind_enabled"] = False
        (root / "trading_control" / "config.json").write_text(json.dumps(cfg_src), encoding="utf-8")
        (root / "database" / "research" / "baseline_candidate.json").write_text(
            json.dumps({"version": "v_exit_test", "kind": "logistic_baseline", "weights": [1.0, 1.0, -0.5], "intercept": 0.1, "mean": [0, 0, 0], "scale": [1, 1, 1]}),
            encoding="utf-8",
        )

        ctrl = Controller(root)
        ctrl.broker.allow_writes = True
        ctrl.broker.schemas = {
            "cancel_equity_order": {},
            "review_equity_order": {},
            "place_equity_order": {},
            "cancel_option_order": {},
            "review_option_order": {},
            "place_option_order": {},
            "get_option_quotes": {},
        }
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()

        # 1. Equity resting target sell locks all shares (sellable == 0.0 on Robinhood), then price flashes below stop:
        #    Must cancel superseded target sell, restore sellable=2.0, mark ledger intent cancelled, and submit stop in SAME cycle!
        ctrl.ledger.set(
            "protection",
            {"VZ": {"high": 48.85, "stop": 45.23, "target": 48.82, "position_id": "pid-vz-1", "trail_fraction": 0.02}},
        )
        # Seed SPY + universe momentum so live compute_market_regime resolves BULL_EXPANSION without 'macro_regime' state key
        ctrl.ledger.set(
            "momentum_features",
            {
                "SPY": {"features": [0.018, 0.035, 0.01], "observed_at": now_iso},
                "QQQ": {"features": [0.022, 0.040, 0.012], "observed_at": now_iso},
                "VZ": {"features": [0.015, 0.025, 0.01], "observed_at": now_iso},
                "HNGE": {"features": [0.025, 0.045, 0.015], "observed_at": now_iso},
                "DIS": {"features": [0.014, 0.020, 0.01], "observed_at": now_iso},
                "WFC": {"features": [0.012, 0.018, 0.01], "observed_at": now_iso},
            },
        )
        assert ctrl.compute_market_regime()["regime"] == "BULL_EXPANSION"

        # Step 1A: Target hit at $48.85 -> places resting target sell for 2 shares ('confirmed')
        placed_calls = []

        def _broker_dispatch(tool, args):
            placed_calls.append((tool, args))
            if tool in ("review_equity_order", "review_option_order"):
                return {"order_checks": {}}
            if tool == "place_equity_order":
                oid = f"eq-ord-{len(placed_calls)}"
                return {"order": {"id": oid, "state": "confirmed", "symbol": args["symbol"], "side": "sell", "quantity": args["quantity"], "price": args.get("limit_price", "48.85"), "ref_id": args["ref_id"], "created_at": now_iso}}
            if tool == "place_option_order":
                oid = f"opt-ord-{len(placed_calls)}"
                return {"order": {"id": oid, "state": "confirmed", "chain_symbol": "ACB", "price": args["price"], "quantity": args["quantity"], "legs": args["legs"], "ref_id": args["ref_id"], "created_at": now_iso}}
            if tool in ("cancel_equity_order", "cancel_option_order"):
                return {"id": args["order_id"], "state": "cancelled"}
            if tool == "get_option_quotes":
                return {"results": [{"quote": {"instrument_id": "cid-acb-2", "bid_price": opt_bid_state["bid"], "ask_price": opt_bid_state["ask"], "updated_at": now_iso, "delta": "0.58", "implied_volatility": "0.50"}}]}
            return {}

        opt_bid_state = {"bid": "0.52", "ask": "0.54"}
        ctrl.broker.call = MagicMock(side_effect=_broker_dispatch)

        acct_step1 = {
            "complete": True,
            "observed_at": now_iso,
            "equity": 3600.0,
            "buying_power": 400.0,
            "positions": {"VZ": {"quantity": 2.0, "sellable": 2.0, "average_cost": 46.15, "market_value": 97.70}},
            "option_positions": {},
            "quotes": {"VZ": {"symbol": "VZ", "bid": 48.85, "ask": 48.88, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False}},
            "orders": [],
        }
        ctrl.quotes = MagicMock(side_effect=lambda syms: {s: acct_step1["quotes"][s] for s in syms if s in acct_step1["quotes"]})
        reg_sess = {"open": True, "session": "2026-11-11", "open_time": (now - timedelta(hours=2)).isoformat(), "close": (now + timedelta(hours=4)).isoformat(), "market_hours": "regular_hours", "is_extended": False}

        with patch("trading_control.service.market_session", return_value=reg_sess):
            p1 = ctrl.monitor_protection(acct_step1)
        assert len(p1) == 1 and p1[0]["reason"] == "target" and p1[0]["result"]["state"] == "confirmed"
        target_oid = p1[0]["result"]["order_id"]

        # Step 1B: 30 seconds later, Robinhood reports sellable == 0.0 (locked in target_oid @ $48.85), while VZ flashes below stop ($45.23) to $45.00!
        acct_step2 = {
            "complete": True,
            "observed_at": now_iso,
            "equity": 3590.0,
            "buying_power": 400.0,
            "positions": {
                "VZ": {"quantity": 2.0, "sellable": 0.0, "average_cost": 46.15, "market_value": 90.00},
                "HNGE": {"quantity": 1.0, "sellable": 1.0, "average_cost": 100.00, "market_value": 106.00},
            },
            "option_positions": {},
            "quotes": {
                "VZ": {"symbol": "VZ", "bid": 45.00, "ask": 45.04, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
                "HNGE": {"symbol": "HNGE", "bid": 106.00, "ask": 106.05, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False},
            },
            "orders": [{
                "id": target_oid,
                "symbol": "VZ",
                "side": "sell",
                "state": "confirmed",
                "price": "48.85",
                "quantity": "2",
                "cumulative_quantity": "0",
                "ref_id": p1[0]["ref_id"],
                "created_at": (now - timedelta(seconds=30)).isoformat(),
            }],
        }
        prot_s2 = ctrl.ledger.get("protection")
        prot_s2["HNGE"] = {"high": 106.00, "stop": 98.00, "target": 112.00, "position_id": "pid-hnge", "trail_fraction": 0.02}
        ctrl.ledger.set("protection", prot_s2)
        ctrl.quotes = MagicMock(side_effect=lambda syms: {s: acct_step2["quotes"][s] for s in syms if s in acct_step2["quotes"]})

        with patch("trading_control.service.market_session", return_value=reg_sess):
            p2 = ctrl.monitor_protection(acct_step2)

        vz_props = [x for x in p2 if x.get("symbol") == "VZ"]
        assert len(vz_props) == 1
        assert vz_props[0]["reason"] == "stop"
        assert vz_props[0]["result"]["state"] == "confirmed", f"Expected same-cycle stop replacement, got {vz_props[0]}"
        assert any(t == "cancel_equity_order" and a["order_id"] == target_oid for t, a in placed_calls)
        assert ctrl.ledger.intent(p1[0]["ref_id"])["state"] == "cancelled"

        # 2. Option 2-contract partial_scaleout cancel-and-repeg in SAME cycle!
        opt_acct = {
            "complete": True,
            "observed_at": now_iso,
            "equity": 3600.0,
            "buying_power": 400.0,
            "positions": {},
            "option_positions": {
                "cid-acb-2": {
                    "symbol": "ACB",
                    "side": "long",
                    "option_type": "call",
                    "strike_price": 5.0,
                    "average_premium": 0.40,
                    "quantity": 2.0,
                    "expiration_date": "2026-12-18",
                    "multiplier": 100.0,
                    "allow_partial_scaleout": True,
                }
            },
            "quotes": {},
            "orders": [],
        }
        opt_p1 = ctrl.monitor_options(opt_acct, reg_sess)
        assert len(opt_p1) == 1 and opt_p1[0]["reason"] == "profit" and opt_p1[0]["result"]["state"] == "confirmed"
        sc_oid_1 = opt_p1[0]["result"]["order_id"]

        # 200 seconds later, ACB option bid steps from $0.52 -> $0.50 (+25% gain, still >= +22.8% partial scaleout threshold!)
        opt_bid_state["bid"] = "0.50"
        opt_bid_state["ask"] = "0.52"
        opt_acct["orders"] = [{
            "id": sc_oid_1,
            "state": "confirmed",
            "price": "0.52",
            "quantity": "1",
            "created_at": (now - timedelta(seconds=200)).isoformat(),
            "legs": [{"option_id": "cid-acb-2", "side": "sell", "position_effect": "close", "ratio_quantity": 1}],
        }]
        opt_p2 = ctrl.monitor_options(opt_acct, reg_sess)
        assert len(opt_p2) == 1
        assert opt_p2[0]["reason"] == "profit"
        assert opt_p2[0]["result"]["state"] == "confirmed", f"Expected same-cycle partial scaleout repeg, got {opt_p2[0]}"
        assert any(t == "cancel_option_order" and a["order_id"] == sc_oid_1 for t, a in placed_calls)


def test_osint_news_discovery_and_entry_gate_audit_fixes():
    import sqlite3
    import sys
    from unittest.mock import MagicMock
    from trading_control.discovery_store import DiscoveryStore
    from trading_control.news_worker import (
        classify,
        filter_analyst_and_exchange_symbols,
        is_non_equity_instrument,
        resolve_company_to_symbol,
    )
    from trading_control.intelligence_worker import IntelligenceWorker

    # 1. Warrant/unit/right rejection, securities-offering regex precision & sell-side bookrunner exclusion
    assert is_non_equity_instrument("", "KCAC.WS") is True
    assert is_non_equity_instrument("", "BAC.WS.A") is True
    assert is_non_equity_instrument("", "XYZ-WT") is True
    assert is_non_equity_instrument("", "ABC.RT") is True
    assert is_non_equity_instrument("", "SPAC.U") is True
    assert is_non_equity_instrument("", "BRK.B") is False
    assert is_non_equity_instrument("", "AKO.A") is False

    # Retail "offering discounts" must NOT trigger -0.70 securities-offering dilution penalty
    assert classify({"title": "Amazon Pay sale is offering discounts up to 30% on electronics", "body": ""}) != ("capital", -0.7)
    assert classify({"title": "Company announces $75M public offering of common stock", "body": ""}) == ("capital", -0.7)
    assert classify({"title": "Biotech prices upsized secondary offering at $12 per share", "body": ""}) == ("capital", -0.7)

    # Sell-side bank bookrunners leading a third-party stock offering must not tag WFC/JPM
    bookrunner_art = {
        "title": "JPMorgan and Wells Fargo Lead Increased Stock Offering for Hager",
        "body": "Investment banks JPMorgan and Wells Fargo acted as joint bookrunners on Hager's offering.",
    }
    assert filter_analyst_and_exchange_symbols(["JPM", "WFC", "KCAC.WS"], bookrunner_art) == []

    # Generic single-word "Paramount" is ambiguous; explicit Paramount Skydance resolves to PSKY
    assert resolve_company_to_symbol("Paramount") is None
    assert resolve_company_to_symbol("Paramount Skydance")[0] == "PSKY"

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "database" / "research").mkdir(parents=True, exist_ok=True)
        (root / "trading_control").mkdir(parents=True, exist_ok=True)
        (root / "logs").mkdir(parents=True, exist_ok=True)

        store = DiscoveryStore(root / "database" / "discovery.db")
        # Trigger rejects KCAC.WS from universe automatically
        store.add_symbol("KCAC.WS", "news_verified", name="Kensington Capital Acquisition VI Warrant")
        store.add_symbol("RKLB", "news_verified", name="Rocket Lab USA, Inc.")
        store.add_symbol("AMZN", "news_verified", name="Amazon.com, Inc.")
        uni_syms = {r["symbol"] for r in store.universe()}
        assert "KCAC.WS" not in uni_syms
        assert "RKLB" in uni_syms and "AMZN" in uni_syms

        # 2. IntelligenceWorker drops uncorroborated single-symbol sidebar noise (e.g. AMZN on Rocket Lab article)
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        exp_iso = (now + timedelta(hours=24)).isoformat()
        art_id, _ = store.add_article({
            "title": "Cathie Wood's ARK buys Rocket Lab stock",
            "body": "ARK Invest purchased shares of Rocket Lab. Related sidebar: Amazon Prime Day deals.",
            "source": "fool.com",
            "url": "https://example.com/ark-rklb",
            "published_at": now_iso,
            "received_at": now_iso,
            "symbols": ["AMZN"],
        })
        store.catalyst("AMZN", "news_capital", 0.45, 0.55, {"article_id": art_id}, exp_iso, key=f"news:{art_id}:AMZN", observed_at=now_iso)

        iw = object.__new__(IntelligenceWorker)
        iw.root = root
        iw.store = store
        iw.ledger = store
        iw.broker = MagicMock(call=MagicMock(return_value={"results": []}))
        iw.cfg = {"llm_articles_per_cycle": 5, "llm_model": "qwen2.5:7b-instruct"}
        iw.extract = lambda _art: {
            "event_type": "capital",
            "companies": ["ARK Invest"],
            "summary": "Cathie Wood's ARK Invest bought shares of Rocket Lab.",
            "supporting_quote": "ARK Invest purchased shares of Rocket Lab",
            "direction": "positive",
            "uncertainty": "medium",
        }
        iw.outcomes = lambda: 0
        iw.health = lambda **kw: kw
        iw.cycle()

        cats_after = store.active_catalysts()
        assert not any(c["symbol"] == "AMZN" for c in cats_after), f"Uncorroborated AMZN catalyst leaked: {cats_after}"

        # 3. DiscoveryStore.recent_articles(unprocessed=True) prioritizes actionable heuristic catalysts first
        for idx in range(10):
            pub_t = (now - timedelta(minutes=idx + 1)).isoformat()
            aid, _ = store.add_article({
                "title": f"Generic market commentary update {idx}",
                "body": "Routine market wrap.",
                "source": "marketwatch.com",
                "url": f"https://example.com/gen-{idx}",
                "published_at": pub_t,
                "received_at": pub_t,
                "symbols": ["AMZN"],
            })
            store.catalyst("AMZN", "news", 0.0, 0.3, {"article_id": aid}, exp_iso, key=f"news:{aid}:AMZN", observed_at=pub_t)

        cat_pub_t = (now - timedelta(hours=3)).isoformat()
        cat_aid, _ = store.add_article({
            "title": "Rocket Lab wins $500M Space Force launch contract",
            "body": "Rocket Lab USA won a major defense contract.",
            "source": "reuters.com",
            "url": "https://example.com/rklb-contract",
            "published_at": cat_pub_t,
            "received_at": cat_pub_t,
            "symbols": ["RKLB"],
        })
        store.catalyst("RKLB", "contract", 0.50, 0.70, {"article_id": cat_aid}, exp_iso, key=f"news:{cat_aid}:RKLB", observed_at=cat_pub_t)
        queued_ids = [a["id"] for a in store.recent_articles(limit=4, unprocessed=True)]
        assert queued_ids[0] == cat_aid, f"Actionable catalyst article should be prioritized first, got {queued_ids}"

        # 4. FeedSedimentCalibrator caps unverified gaming/consumer domains <= 1.25 even on syndicated single-day hits
        camp_dir = str(Path("c:/Projects/Trading/Options_Trading_Campaign"))
        if camp_dir not in sys.path:
            sys.path.insert(0, camp_dir)
        from feed_sediment_calibrator import FeedSedimentCalibrator
        cal = FeedSedimentCalibrator(db_path=str(root / "sediment_test.db"))
        with cal.db._get_connection() as sconn:
            for i in range(16):
                sconn.execute(
                    "INSERT INTO feed_sediment VALUES (?, 'EA', 'gamesradar.com', 'h', '2026-11-09T12:00:00Z', '2026-11-09T12:00:00Z', 0.6, 'BULLISH', 0.8, 140.0, 1.0, '{}')",
                    (f"gr-{i}",),
                )
                sconn.execute(
                    "INSERT INTO retroactive_outcomes (item_id, horizon_hours, evaluated_at, realized_spot, price_return_pct, directional_result, magnitude_error, brier_score, is_statistically_significant) "
                    "VALUES (?, 24, '2026-11-10T12:00:00Z', 143.0, 2.1, 'HIT', 0.0, 0.04, 1)",
                    (f"gr-{i}",),
                )
            sconn.commit()
        profs = {p.source_domain: p for p in cal.calibrate_source_weights()}
        assert profs["gamesradar.com"].calibrated_weight <= 1.25
        assert profs["gamesradar.com"].confidence_tier != "HIGH_TRUST"
        assert profs["sec.gov"].calibrated_weight >= 2.00

        # 5. All-Universe Catalyst Bridge computes 10-factor features_10d & Option entry blends low GPU POP
        for d_i in range(25):
            as_of_d = (now - timedelta(days=25 - d_i)).strftime("%Y-%m-%dT20:00:00+00:00")
            with store.transaction() as c_b:
                c_b.execute("INSERT OR REPLACE INTO bars VALUES (?,?,?,?,?)", ("SPY", as_of_d, 580.0 + d_i * 0.8, 50000000.0, now_iso))
                c_b.execute("INSERT OR REPLACE INTO bars VALUES (?,?,?,?,?)", ("RKLB", as_of_d, 20.0 + d_i * 0.35, 8000000.0 + d_i * 150000.0, now_iso))
        store.research("equity_research", "RKLB", {
            "symbol": "RKLB",
            "tradable": True,
            "features": {"momentum_5": 0.08, "momentum_20": 0.35, "realized_volatility": 0.48},
            "fundamentals": {"sector": "aerospace_defense"},
        })

        model_3d = {
            "version": "base3_v1",
            "kind": "logistic_baseline",
            "weights": [1.5, 1.0, -0.5],
            "intercept": 0.2,
            "mean": [0.0, 0.0, 0.02],
            "scale": [0.05, 0.10, 0.02],
        }
        (root / "database" / "research" / "baseline_candidate.json").write_text(json.dumps(model_3d), encoding="utf-8")
        cfg = {
            "account_number": "YOUR_RH_ACCOUNT_ID",
            "mode": "live",
            "extended_hours_enabled": True,
            "options_trading_enabled": True,
            "crypto_trading_enabled": False,
            "poll_seconds": 8,
            "requests_per_second": 3,
            "quote_max_age_seconds": 30,
            "option_quote_max_age_seconds": 300,
            "account_max_age_seconds": 60,
            "max_positions": 35,
            "pilot_risk_fraction": 0.01,
            "production_risk_fraction": 0.015,
            "absolute_risk_fraction": 0.02,
            "aggregate_risk_fraction": 0.12,
            "issuer_fraction": 0.20,
            "theme_fraction": 0.40,
            "options_loss_fraction": 0.15,
            "cash_reserve_fraction": 0.05,
            "daily_loss_fraction": 0.03,
            "weekly_loss_fraction": 0.06,
            "drawdown_fraction": 0.15,
            "models": {"momentum_baseline": {"model_path": "database/research/baseline_candidate.json", "stop_fraction": 0.05}},
            "themes": {},
            "symbols": ["SPY"],
        }
        cfg_path = root / "trading_control" / "config.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        ctrl = Controller(root, broker=MagicMock(schemas={}))
        bridged = ctrl._enrich_all_universe_catalyst_features({"SPY": {"features": [0.01, 0.03, 0.01]}}, min_cat_score=0.30)
        assert "RKLB" in bridged
        assert "features_10d" in bridged["RKLB"] and len(bridged["RKLB"]["features_10d"]) == 10


def test_perfect_storm_risk_gate_and_intraday_whipsaw_defenses():
    """Verifies:
    1. RiskManager.evaluate honors the max($750, 20% * equity) continuation padding ONLY when is_perfect_storm=True,
       and strictly enforces max($1,000, 33.33% * equity) when is_perfect_storm=False.
    2. Live sub-$0.75 option contracts (e.g. $0.40 ACB call) enforce a tick-aware $0.12 (30%) stop floor against 1.5-tick noise.
    3. Live regular-hours 09:30-09:33 ET opening-auction guard defers non-catastrophic equity stops while immediately executing crash-gap stops.
    4. Multi-day regression stop clamping blends 70% threshold + 30% close gap instead of zero-slippage truncation.
    """
    import uuid
    from unittest.mock import MagicMock, patch
    from trading_control.risk import RiskManager
    from trading_control.types import OrderIntent
    from engine.weekend_historical_regression import WeekendHistoricalRegressionEngine

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "database" / "research").mkdir(parents=True, exist_ok=True)
        (root / "trading_control").mkdir(parents=True, exist_ok=True)
        (root / "logs").mkdir(parents=True, exist_ok=True)

        cfg = json.loads(
            (Path(__file__).resolve().parent.parent / "trading_control" / "config.json").read_text(encoding="utf-8-sig")
        )
        cfg["quote_max_age_seconds"] = 60
        cfg["option_quote_max_age_seconds"] = 300
        # Isolate continuation-padding ($1,200 normal vs $750 Perfect Storm) from Finding #5 hard cash floor
        cfg["cash_floor_usd"] = 500.0
        cfg["cash_floor_nav_fraction"] = 0.15
        cfg["hard_cash_floor_usd"] = 500.0
        cfg["hard_cash_floor_nav_fraction"] = 0.15
        (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        from trading_control.discovery_store import DiscoveryStore
        DiscoveryStore(root / "database" / "discovery.db").set(
            "news_health", {"status": "healthy", "observed_at": utcnow()}
        )
        (root / "database" / "research" / "baseline_candidate.json").write_text(
            json.dumps({"version": "v_ps_test", "kind": "logistic_baseline", "weights": [1.0, 1.0, -0.5], "intercept": 0.1, "mean": [0, 0, 0], "scale": [1, 1, 1]}),
            encoding="utf-8",
        )

        ctrl = Controller(root, broker=MagicMock(schemas={}))
        from trading_control.cli import authorize_policy
        authorize_policy(
            ctrl.ledger,
            ctrl.config,
            version="options_breakout_v1",
            asset="option",
            strategy_id="options_momentum_breakout",
            status="production",
            reference="maximal_math_perfect_storm",
        )
        rm = RiskManager(ctrl.config, ctrl.ledger)

        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        exp_iso = (now + timedelta(minutes=5)).isoformat()

        # 1) Equity=$3,600, real_liquidatable_assets=$1,150 (e.g. $850 cash + $300 stock), $300 option order:
        #    Remaining real_liq = $850 -> < $1,200 (normal 1/3 floor) so non-storm blocks,
        #    but >= $750 (Perfect Storm 20% / $750 floor) so is_perfect_storm=True passes!
        opt_q = {
            "symbol": "NVDA",
            "option_type": "call",
            "bid": 2.95,
            "ask": 3.00,
            "observed_at": now_iso,
            "received_at": now_iso,
            "instrument_id": "cid-ps-1",
            "source": "robinhood",
            "synthetic": False,
        }
        intent_ps = OrderIntent(
            ref_id="ref-ps-1",
            account_number="YOUR_RH_ACCOUNT_ID",
            asset="option",
            symbol="NVDA",
            side="buy",
            quantity=1,
            limit_price=3.00,
            effect="open",
            strategy_id="options_momentum_breakout",
            model_version="options_breakout_v1",
            theme="ai_semiconductors",
            planned_loss=300.0,
            maximum_loss=300.0,
            expected_net_profit=120.0,
            stop_price=0.0,
            generated_at=now_iso,
            expires_at=exp_iso,
            quote=opt_q,
            legs=({"option_id": "cid-ps-1", "side": "buy", "position_effect": "open", "ratio_quantity": 1},),
            market_hours="regular_hours",
            direction="debit",
        )
        base_acct = {
            "complete": True,
            "exposure_complete": True,
            "observed_at": now_iso,
            "equity": 3600.0,
            "cash": 850.0,
            "buying_power": 850.0,
            "equity_value": 300.0,
            "options_value": 2450.0,
            "unsettled_funds": 500.0,
            "account_type": "limited_margin",
            "limited_margin": True,
            "option_level": "option_level_2",
            "positions": {"DIS": {"quantity": 3.0, "sellable": 3.0, "average_cost": 100.0, "market_value": 300.0}},
            "option_positions": {},
            "option_exposure": {},
            "theme_exposure": {},
            "orders": [],
            "planned_risk": 200.0,
            "options_maximum_loss": 0.0,
            "dynamic_option_risk_fraction": 0.25,
            "dynamic_options_loss_fraction": 0.50,
            "dynamic_aggregate_risk_fraction": 0.60,
        }
        dec_normal = rm.evaluate(intent_ps, base_acct, now=now)
        assert not dec_normal.allowed and "continuation padding" in dec_normal.reason

        storm_acct = {**base_acct, "is_perfect_storm": True, "dynamic_continuation_padding_usd": 750.0}
        dec_storm = rm.evaluate(intent_ps, storm_acct, now=now)
        assert dec_storm.allowed, f"Expected Perfect Storm order to clear RiskManager, got: {dec_storm.reason}"

        # 2) Sub-$0.75 option ($0.40 ACB call) tick-noise stop floor in live runtime
        ctrl._is_live_runtime = lambda: True
        ctrl.broker.schemas = {"get_option_quotes": {}, "review_option_order": {}, "place_option_order": {}}
        ctrl.ledger.set(
            "campaign_regression_parameters",
            {"level2_options_momentum": {"rapid_tp_pct": 35.0, "post_spike_dip_exit_pct": 8.0, "stop_loss_pct": 20.0, "min_catalyst_score": 0.70}},
        )
        sess_midday = {
            "open": True,
            "session": "2026-11-11",
            "open_time": (now - timedelta(hours=2)).isoformat(),
            "close": (now + timedelta(hours=4)).isoformat(),
            "is_extended": False,
            "market_hours": "regular_hours",
        }
        acct_acb = {
            **base_acct,
            "option_positions": {
                "cid-acb": {
                    "instrument_id": "cid-acb",
                    "symbol": "ACB",
                    "side": "long",
                    "option_type": "call",
                    "strike_price": 5.0,
                    "quantity": 2.0,
                    "average_premium": 0.40,
                    "multiplier": 100.0,
                    "expiration_date": "2026-12-18",
                }
            },
        }
        # Bid=0.30 / Ask=0.35 (mid=0.325, -18.75% mid / -25% bid) holds under $0.12 (30%) tick floor
        ctrl.broker.call = MagicMock(
            side_effect=lambda tool, args=None: (
                {"results": [{"quote": {"instrument_id": "cid-acb", "bid_price": "0.30", "ask_price": "0.35", "updated_at": now_iso}}]}
                if tool == "get_option_quotes"
                else ({"order_checks": {}} if tool.startswith("review_") else {"order": {"id": "ord-acb-sl", "state": "submitted"}})
            )
        )
        assert ctrl.monitor_options(acct_acb, sess_midday) == []

        # Bid=0.27 / Ask=0.31 (mid=0.29, -27.5% mid / -32.5% bid <= -30% floor) executes stop cleanly
        ctrl.broker.call = MagicMock(
            side_effect=lambda tool, args=None: (
                {"results": [{"quote": {"instrument_id": "cid-acb", "bid_price": "0.27", "ask_price": "0.31", "updated_at": now_iso}}]}
                if tool == "get_option_quotes"
                else ({"order_checks": {}} if tool.startswith("review_") else {"order": {"id": "ord-acb-sl", "state": "submitted"}})
            )
        )
        acb_exits = ctrl.monitor_options(acct_acb, sess_midday)
        assert len(acb_exits) == 1 and acb_exits[0]["reason"] == "stop"

        # 3) 09:30-09:33 ET regular-hours opening-auction non-catastrophic equity stop stabilization
        ctrl.config["options_centric_mode"] = False
        ctrl.config["equity_unwind_mode"] = "none"
        ctrl.config["equity_unwind_enabled"] = False
        ctrl.broker.allow_writes = True
        ctrl.broker.schemas = {"review_equity_order": {}, "place_equity_order": {}, "get_equity_quotes": {}}
        ctrl.ledger.set(
            "campaign_regression_parameters",
            {"ride_the_hype_equities": {"rapid_tp_pct": 7.0, "post_spike_dip_exit_pct": 1.5, "stop_loss_pct": 2.5, "min_catalyst_score": 0.65}},
        )
        ctrl.ledger.set(
            "protection",
            {"PERI": {"position_id": "pid-peri", "high": 11.58, "stop": 11.29, "target": 12.14, "trail_fraction": 0.02}},
        )
        peri_q_wick = {
            "symbol": "PERI",
            "bid": 11.10,
            "ask": 11.15,
            "last_trade_price": 11.12,
            "observed_at": now_iso,
            "received_at": now_iso,
            "source": "robinhood",
            "synthetic": False,
        }
        acct_peri = {
            **base_acct,
            "positions": {"PERI": {"quantity": 3.0, "sellable": 3.0, "average_cost": 11.42, "market_value": 33.36}},
            "quotes": {"PERI": peri_q_wick},
        }
        # First verify unratcheted pre-profit stop repairs from 11.29 (-1.14%) to 11.42 * 0.975 = 11.13 when fair_px >= cost * 0.977
        acct_peri_calm = {
            **acct_peri,
            "quotes": {
                "PERI": {**peri_q_wick, "bid": 11.38, "ask": 11.41, "last_trade_price": 11.395}
            },
        }
        repaired_marks = ctrl.seed_protection(acct_peri_calm)
        assert repaired_marks["PERI"]["stop"] == 11.13

        # During first 90s after open (09:31:30 ET), a mild wick to 11.10 (just -$0.03 below 11.13 stop) is deferred,
        # whereas a genuine -7% crash gap to 10.60 executes immediately!
        open_90s = {
            "open": True,
            "session": "2026-11-11",
            "open_time": (now - timedelta(seconds=90)).isoformat(),
            "close": (now + timedelta(hours=6)).isoformat(),
            "is_extended": False,
            "market_hours": "regular_hours",
        }
        ctrl.quotes = lambda syms: {"PERI": peri_q_wick}
        ctrl.broker.call = MagicMock(
            side_effect=lambda tool, args=None: (
                {"order_checks": {}} if tool.startswith("review_") else {"order": {"id": "ord-peri-sl", "state": "submitted"}}
            )
        )
        with patch("trading_control.service.market_session", return_value=open_90s):
            assert ctrl.monitor_protection(acct_peri) == []

            peri_q_crash = {**peri_q_wick, "bid": 10.60, "ask": 10.65, "last_trade_price": 10.62}
            acct_peri_crash = {**acct_peri, "quotes": {"PERI": peri_q_crash}}
            ctrl.quotes = lambda syms: {"PERI": peri_q_crash}
            crash_props = ctrl.monitor_protection(acct_peri_crash)
            assert len(crash_props) == 1 and crash_props[0]["reason"] == "stop"

        # 4) Multi-day regression stop clamping includes 30% bar-close gap overshoot
        eng = WeekendHistoricalRegressionEngine(trading_memory_db=root / "tm_reg.db")
        cat_gap_down = {
            "symbol": "GAPD",
            "observed_at": "2026-10-10T14:00:00Z",
            "score": 0.85,
            "direction": 1.0,
            "_forward_bars": [
                {"as_of": "2026-10-10T14:00:00Z", "close": 100.0},
                {"as_of": "2026-10-11T16:00:00Z", "close": 90.0},
            ],
        }
        sim_sl = eng.simulate_trade_for_catalyst(cat_gap_down, stop_loss_pct=2.0, clamp_to_threshold=True)
        assert sim_sl is not None and sim_sl.exit_reason == "stop_loss"
        # Pure truncation would record -2.05%, whereas 70/30 gap-overshoot realism records ~-4.44%
        assert -5.0 <= sim_sl.return_pct <= -4.0


def test_self_healing_bearish_pivot_and_trend_adaptive_profit_taking():
    """Verifies:
    1. Pass 2D self-healing capital recirculation rotates a stagnant/weak-earning long equity (-0.6% flat, negative drift)
       into a Bearish-Pivot Put or 4-Pillar Perfect Storm option when profitable trims are unavailable, while NOT firing for ordinary calls.
    2. BEAR_DEFENSIVE tightens equity runner profit-ratchet dips (0.80x) to bank intraday pops faster, whereas BULL_EXPANSION widens (1.15x).
    3. Multi-contract options scale out 50% at base target*0.60, then expand post-scaleout runner target (1.40x on Perfect Storm / 1.25x trend-aligned)
       with +75%/+100%/+150% windfall profit-lock ratchets.
    """
    import uuid
    from unittest.mock import MagicMock, patch

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "database" / "research").mkdir(parents=True, exist_ok=True)
        (root / "trading_control").mkdir(parents=True, exist_ok=True)
        (root / "logs").mkdir(parents=True, exist_ok=True)

        cfg = json.loads(
            (Path(__file__).resolve().parent.parent / "trading_control" / "config.json").read_text(encoding="utf-8-sig")
        )
        cfg["mode"] = "live"
        cfg["quote_max_age_seconds"] = 60
        cfg["option_quote_max_age_seconds"] = 300
        (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (root / "database" / "research" / "baseline_candidate.json").write_text(
            json.dumps({"version": "v_sh_test", "kind": "logistic_baseline", "weights": [1.0, 1.0, -0.5], "intercept": 0.1, "mean": [0, 0, 0], "scale": [1, 1, 1]}),
            encoding="utf-8",
        )

        broker = MagicMock(schemas={"get_option_quotes": {}, "review_equity_order": {}, "place_equity_order": {}, "review_option_order": {}, "place_option_order": {}})
        broker.call.side_effect = lambda tool, args=None: (
            {"order_checks": {}} if tool.startswith("review_") else {"order": {"id": f"ord-{tool}", "state": "filled"}}
        )
        ctrl = Controller(root, broker=broker)
        ctrl.ledger.register_model("qlab_recirc_v1", "production", {"walk_forward_mean": 0.03})
        ctrl.ledger.register_model("options_breakout_v1", "production", {"walk_forward_mean": 0.05})

        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        sess = {"open": True, "session": "2026-11-11", "open_time": (now - timedelta(hours=2)).isoformat(), "close": (now + timedelta(hours=4)).isoformat(), "market_hours": "regular_hours", "is_extended": False}

        # 1) Self-healing weak-earner pivot: DIS is -0.50% ($99.50 vs $100.00 cost) with negative 5d return
        ctrl.ledger.set("macro_regime", {"regime": "BEAR_DEFENSIVE", "is_bearish": True})
        ctrl.ledger.set("momentum_features", {"DIS": {"features": [-0.018, -0.02, 0.02], "observed_at": now_iso}})
        q_dis = {"symbol": "DIS", "bid": 99.50, "ask": 99.55, "last_trade_price": 99.52, "observed_at": now_iso, "received_at": now_iso, "source": "robinhood", "synthetic": False}
        acct_sh = {
            "complete": True,
            "exposure_complete": True,
            "allow_self_healing_pivot": True,
            "observed_at": now_iso,
            "equity": 3600.0,
            "cash": 40.0,
            "buying_power": 40.0,
            "equity_value": 1990.0,
            "options_value": 0.0,
            "unsettled_funds": 500.0,
            "account_type": "limited_margin",
            "limited_margin": True,
            "option_level": "option_level_2",
            "positions": {"DIS": {"quantity": 20.0, "sellable": 20.0, "average_cost": 100.00, "market_value": 1990.0}},
            "quotes": {"DIS": q_dis},
            "option_positions": {},
            "option_exposure": {},
            "theme_exposure": {},
            "orders": [],
            "planned_risk": 50.0,
            "options_maximum_loss": 0.0,
        }
        # Ordinary call does NOT trigger Pass 2D on an unprofitable (-0.5%) holding
        ord_call = {"symbol": "UBER", "type": "call", "gpu_mc_pop": 0.56, "gpu_pathwise_ev": 6.0, "historical_replay_profit_fraction": 0.55, "historical_replay_mean_pnl": 15.0}
        assert ctrl._propose_recirculation_trim(acct_sh, 95.0, "UBER", 0.80, sess, "regular_hours", False, for_option=True, dynamic_scale=1.2, candidate=ord_call, physics_map={}) is None

        # Bearish-pivot Put in BEAR_DEFENSIVE DOES self-heal by rotating 1 share of stagnant DIS ($99.50) into SPY Put!
        bear_put = {"symbol": "SPY", "type": "put", "gpu_mc_pop": 0.62, "gpu_pathwise_ev": 14.0, "historical_replay_profit_fraction": 0.58, "historical_replay_mean_pnl": 24.0}
        piv_res = ctrl._propose_recirculation_trim(acct_sh, 95.0, "SPY", 0.84, sess, "regular_hours", False, for_option=True, dynamic_scale=1.4, candidate=bear_put, physics_map={"SPY": {"fokker_planck_pinn_drift": -0.025}})
        assert piv_res is not None and piv_res["symbol"] == "DIS" and piv_res["result"]["state"] == "filled"

        # 2) Post-scaleout runner expansion & +100% windfall ratchet on multi-contract option
        cid_run = "cid-runner-put"
        sc_ref = str(uuid.uuid5(uuid.NAMESPACE_URL, f"YOUR_RH_ACCOUNT_ID:{cid_run}:partial_scaleout:2026-11-11"))
        from trading_control.types import OrderIntent, RiskDecision
        sc_intent = OrderIntent(sc_ref, "YOUR_RH_ACCOUNT_ID", "option", "SPY", "sell", 1, 2.50, "close", "options_protection", direction="credit", legs=({"option_id": cid_run, "side": "sell", "position_effect": "close", "ratio_quantity": 1},))
        ctrl.ledger.reserve(sc_intent, RiskDecision(True, "ok"))
        ctrl.ledger.update_intent(sc_ref, "filled", "ord-sc-1")
        ctrl.ledger.set("option_peaks", {cid_run: 4.10})  # Peak hit +105% on $2.00 entry -> locks +72% ($3.44) floor!
        ctrl.broker.call.side_effect = lambda tool, args=None: (
            {"results": [{"quote": {"instrument_id": cid_run, "bid_price": "3.40", "ask_price": "3.44", "updated_at": now_iso, "delta": "-0.65", "implied_volatility": "0.28"}}]}
            if tool == "get_option_quotes"
            else ({"order_checks": {}} if tool.startswith("review_") else {"order": {"id": "ord-windfall", "state": "filled"}})
        )
        acct_opt_win = {
            **acct_sh,
            "option_positions": {
                cid_run: {"symbol": "SPY", "quantity": 1.0, "average_premium": 2.00, "side": "long", "option_type": "put", "strike_price": 580.0, "expiration_date": "2026-11-20"}
            },
        }
        win_props = ctrl.monitor_options(acct_opt_win, sess)
        assert len(win_props) == 1 and win_props[0]["reason"] == "profit"




