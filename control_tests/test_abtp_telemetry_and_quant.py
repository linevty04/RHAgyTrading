"""
Comprehensive Offline Unit & Integration Verification Suite for ABTP Telemetry,
Regime-Directional Historical Regression Calibration, QuantWorker, and Discovery Enrichment.
File: control_tests/test_abtp_telemetry_and_quant.py

Strictly offline/mocked — Account YOUR_RH_ACCOUNT_ID ONLY, zero live broker calls, zero crypto mutations,
and zero warnings under `python -W always` in both .venv-control (3.10) and .venv-ci (3.12).
"""

from __future__ import annotations

import gc
import json
import logging
import sqlite3
import tempfile
import threading
import time
import unittest
import urllib.request
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch

from engine.weekend_historical_regression import (
    DEFAULT_STRATEGY_EQUITIES,
    DEFAULT_STRATEGY_OPTIONS,
    RegressionParameters,
    WeekendHistoricalRegressionEngine,
    _REJECTION_LOG_STATE,
    clamp_calibrated_parameters,
    ensure_regression_table_exists,
    load_calibrated_regression_parameters,
    persist_calibrated_parameters,
)
from trading_control.ledger import Ledger
from trading_control.universe_worker import (
    UniverseWorker,
    enrich_discovery_candidate,
    select_balanced_discovery_candidates,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _init_regression_dbs(tmp_path: Path):
    tm_db = tmp_path / "trading_memory.db"
    disc_db = tmp_path / "discovery.db"
    ctrl_db = tmp_path / "control.db"
    sed_db = tmp_path / "sediment_ledger.db"

    with closing(sqlite3.connect(str(tm_db))) as conn, conn:
        conn.execute("PRAGMA journal_mode = WAL")
        ensure_regression_table_exists(conn)

    with closing(sqlite3.connect(str(disc_db))) as conn, conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS bars (
                symbol TEXT NOT NULL,
                as_of TEXT NOT NULL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                received_at TEXT NOT NULL,
                PRIMARY KEY(symbol, as_of)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS catalysts (
                id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                kind TEXT NOT NULL,
                direction REAL NOT NULL,
                score REAL NOT NULL,
                payload TEXT NOT NULL,
                observed_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            )
            """
        )

    Ledger(ctrl_db)

    with closing(sqlite3.connect(str(sed_db))) as conn, conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS source_trust_registry (
                source_domain TEXT PRIMARY KEY,
                calibrated_weight REAL
            )
            """
        )
        conn.execute(
            "INSERT INTO source_trust_registry VALUES ('reuters.com', 1.10), ('sec.gov', 1.15)"
        )

    return tm_db, disc_db, ctrl_db, sed_db


def _seed_directional_market(
    disc_db: Path,
    *,
    bull_trajectories: list[list[float]],
    bear_trajectories: list[list[float]],
    base_dt: datetime | None = None,
) -> None:
    """Seeds synthetic multi-day bars and bullish (+1) & bearish (-1) catalysts."""
    start_dt = base_dt or datetime(2026, 11, 2, 14, 0, 0, tzinfo=timezone.utc)
    with closing(sqlite3.connect(str(disc_db))) as conn, conn:
        # Insert bullish catalysts & forward trajectories
        for idx, path in enumerate(bull_trajectories):
            sym = f"BULL{idx:02d}"
            cat_dt = start_dt + timedelta(hours=idx * 4)
            cat_iso = cat_dt.isoformat()
            exp_iso = (cat_dt + timedelta(days=5)).isoformat()
            conn.execute(
                "INSERT INTO catalysts VALUES (?, ?, 'llm_earnings', 1.0, 0.82, ?, ?, ?)",
                (f"cat_b_{idx}", sym, json.dumps({"source_domain": "reuters.com"}), cat_iso, exp_iso),
            )
            for step_i, px in enumerate(path):
                b_iso = (cat_dt + timedelta(days=step_i)).isoformat()
                conn.execute(
                    "INSERT INTO bars VALUES (?, ?, ?, ?, ?)",
                    (sym, b_iso, float(px), 500000.0, b_iso),
                )

        # Insert bearish catalysts & forward trajectories
        for idx, path in enumerate(bear_trajectories):
            sym = f"BEAR{idx:02d}"
            cat_dt = start_dt + timedelta(hours=idx * 4 + 2)
            cat_iso = cat_dt.isoformat()
            exp_iso = (cat_dt + timedelta(days=5)).isoformat()
            conn.execute(
                "INSERT INTO catalysts VALUES (?, ?, 'llm_news', -1.0, 0.84, ?, ?, ?)",
                (f"cat_s_{idx}", sym, json.dumps({"source_domain": "reuters.com"}), cat_iso, exp_iso),
            )
            for step_i, px in enumerate(path):
                b_iso = (cat_dt + timedelta(days=step_i)).isoformat()
                conn.execute(
                    "INSERT INTO bars VALUES (?, ?, ?, ?, ?)",
                    (sym, b_iso, float(px), 500000.0, b_iso),
                )


class TestABTPRegressionCalibrationAndQuant(unittest.TestCase):
    def setUp(self) -> None:
        _REJECTION_LOG_STATE.clear()

    def tearDown(self) -> None:
        _REJECTION_LOG_STATE.clear()
        gc.collect()

    def test_01_bear_regime_directional_put_calibration_finds_positive_sharpe_where_long_fails(self) -> None:
        """In a BEAR_DEFENSIVE market where stocks drop after news, long-only calls bleed negative Sharpe
        while regime-directional PUT calibration finds positive Sharpe, PF >= 1.0, and OOS PF >= 1.0."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            tp = Path(td)
            tm_db, disc_db, ctrl_db, sed_db = _init_regression_dbs(tp)
            Ledger(ctrl_db).set("macro_regime", {"regime": "BEAR_DEFENSIVE", "is_bearish": True})

            # Bear tape: bullish catalysts fail (-6% dumps), bearish catalysts drop -3.5%..-6.5% then bounce!
            bull_paths = [[100.0, 99.0, 95.5, 93.0, 92.0] for _ in range(24)]
            bear_paths = [
                [100.0, 97.4, 95.8, 97.6, 98.5] if (i % 4 != 0) else [100.0, 101.2, 96.5, 95.0, 96.2]
                for i in range(28)
            ]
            _seed_directional_market(disc_db, bull_trajectories=bull_paths, bear_trajectories=bear_paths)

            eng = WeekendHistoricalRegressionEngine(
                trading_memory_db=tm_db,
                discovery_db=disc_db,
                control_db=ctrl_db,
                sediment_db=sed_db,
            )

            # Confirm long-only equities genuinely loses in this bear market and is rejected
            eq_res = eng.run_regression_cycle(strategy_name=DEFAULT_STRATEGY_EQUITIES)
            eq_meta = json.loads(eq_res.metadata_json)
            self.assertLessEqual(eq_res.sharpe_ratio, 0.0)
            self.assertTrue(eq_meta.get("rejected_negative_fit"))

            # Options strategy automatically aligns to BEAR_DEFENSIVE -> direction_mode='short' (PUTs)
            opt_res = eng.run_regression_cycle(strategy_name=DEFAULT_STRATEGY_OPTIONS)
            opt_meta = json.loads(opt_res.metadata_json)
            self.assertFalse(opt_meta.get("rejected_negative_fit", False))
            self.assertEqual(opt_meta.get("market_regime"), "BEAR_DEFENSIVE")
            self.assertEqual(opt_meta.get("direction_mode"), "short")
            self.assertGreater(opt_res.sharpe_ratio, 0.0)
            self.assertGreaterEqual(opt_res.profit_factor, 1.0)
            self.assertGreaterEqual(float(opt_meta.get("oos_profit_factor", 0.0)), 1.0)
            self.assertGreaterEqual(opt_res.sample_count, 20)

            # Persisted cleanly into both trading_memory.db and control.db
            loaded = load_calibrated_regression_parameters(tm_db, DEFAULT_STRATEGY_OPTIONS, control_db_path=ctrl_db)
            self.assertFalse(loaded["is_default"])
            self.assertGreater(loaded["sharpe_ratio"], 0.0)
            self.assertGreaterEqual(loaded["rapid_tp_pct"], 15.0)
            self.assertGreaterEqual(loaded["post_spike_dip_exit_pct"], 5.0)

    def test_02_bull_and_choppy_neutral_abtp_grid_harvests_tighter_tp_targets(self) -> None:
        """Proves expanded ABTP grid finds positive Sharpe in BULL_EXPANSION and choppy NEUTRAL_ROTATION
        where +3.2% underlying spikes (+20% option gain) reverse before reaching legacy +35% (+5.38%) TP."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            tp = Path(td)
            tm_db, disc_db, ctrl_db, sed_db = _init_regression_dbs(tp)
            Ledger(ctrl_db).set("macro_regime", {"regime": "BULL_EXPANSION", "is_bullish": True})

            # Choppy bull spikes: rally +2.8%..+3.5% on day 1-2, then completely fade to -4.5% if not harvested early!
            # Legacy rapid_tp_pct=35% (sim_tp=5.38% underlying) NEVER hits TP and bleeds to stop-loss;
            # ABTP tighter rapid_tp_pct=15..18% (sim_tp=2.31..2.77%) cleanly locks green wins!
            choppy_bull_paths = [
                [100.0, 102.9, 103.3, 98.0, 95.0] if (i % 5 != 0) else [100.0, 98.5, 96.8, 96.0, 95.5]
                for i in range(28)
            ]
            choppy_bear_paths = [
                [100.0, 97.1, 96.7, 102.0, 105.0] if (i % 5 != 0) else [100.0, 101.5, 103.2, 104.0, 104.5]
                for i in range(28)
            ]
            _seed_directional_market(disc_db, bull_trajectories=choppy_bull_paths, bear_trajectories=choppy_bear_paths)

            eng = WeekendHistoricalRegressionEngine(
                trading_memory_db=tm_db,
                discovery_db=disc_db,
                control_db=ctrl_db,
                sediment_db=sed_db,
            )

            # 1) Legacy fixed 35% TP fails on these choppy spikes
            legacy_win, _ = eng.run_grid_search(
                strategy_name=DEFAULT_STRATEGY_OPTIONS,
                param_grid={
                    "rapid_tp_pct": [35.0 / 6.5],
                    "post_spike_dip_exit_pct": [12.0 / 6.0],
                    "stop_loss_pct": [25.0 / 5.0],
                    "min_catalyst_score": [0.70],
                },
                market_regime="BULL_EXPANSION",
            )
            self.assertLessEqual(legacy_win.sharpe_ratio, 0.0)

            # 2) Expanded ABTP options grid in BULL_EXPANSION harvests the tighter target with positive Sharpe!
            bull_win = eng.run_regression_cycle(
                strategy_name=DEFAULT_STRATEGY_OPTIONS,
                market_regime="BULL_EXPANSION",
            )
            bull_meta = json.loads(bull_win.metadata_json)
            self.assertFalse(bull_meta.get("rejected_negative_fit", False))
            self.assertEqual(bull_meta.get("direction_mode"), "long")
            self.assertGreater(bull_win.sharpe_ratio, 0.0)
            self.assertGreaterEqual(bull_win.profit_factor, 1.0)
            self.assertLessEqual(bull_win.rapid_tp_pct, 22.0, "ABTP grid should pick a tighter faster-harvest TP")

            # 3) NEUTRAL_ROTATION evaluates BOTH calls + puts and also finds positive Sharpe!
            neut_win = eng.run_regression_cycle(
                strategy_name=DEFAULT_STRATEGY_OPTIONS,
                market_regime="NEUTRAL_ROTATION",
            )
            neut_meta = json.loads(neut_win.metadata_json)
            self.assertFalse(neut_meta.get("rejected_negative_fit", False))
            self.assertEqual(neut_meta.get("direction_mode"), "both")
            self.assertGreater(neut_win.sharpe_ratio, 0.0)
            self.assertGreaterEqual(neut_win.profit_factor, 1.0)

    def test_03_genuinely_negative_sharpe_still_rejected_and_spam_suppressed(self) -> None:
        """Safety guard NEVER weakens: genuinely losing datasets are strictly rejected, prior valid
        incumbent is preserved, and repeated hourly rejections downgrade from WARNING to INFO."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            tp = Path(td)
            tm_db, disc_db, ctrl_db, sed_db = _init_regression_dbs(tp)
            Ledger(ctrl_db).set("macro_regime", {"regime": "BEAR_DEFENSIVE", "is_bearish": True})

            # Seed valid prior incumbent
            persist_calibrated_parameters(
                RegressionParameters(
                    strategy_name=DEFAULT_STRATEGY_OPTIONS,
                    calibrated_at="2026-11-20T06:00:00+00:00",
                    min_catalyst_score=0.70,
                    rapid_tp_pct=22.0,
                    post_spike_dip_exit_pct=6.5,
                    stop_loss_pct=20.0,
                    win_rate=0.64,
                    profit_factor=1.85,
                    sharpe_ratio=1.25,
                    sample_count=40,
                ),
                db_path=tm_db,
                control_db_path=ctrl_db,
                sync_control_state=True,
            )

            # Adversarial whipsaw where EVERY catalyst immediately moves against its direction
            losing_bull = [[100.0, 94.0, 92.0, 90.0, 89.0] for _ in range(24)]
            losing_bear = [[100.0, 106.0, 108.0, 110.0, 111.0] for _ in range(24)]
            _seed_directional_market(disc_db, bull_trajectories=losing_bull, bear_trajectories=losing_bear)

            eng = WeekendHistoricalRegressionEngine(
                trading_memory_db=tm_db,
                discovery_db=disc_db,
                control_db=ctrl_db,
                sediment_db=sed_db,
            )

            # 1st rejection in BEAR_DEFENSIVE logs WARNING
            with self.assertLogs("historical-regression", level="INFO") as cm1:
                r1 = eng.run_regression_cycle(strategy_name=DEFAULT_STRATEGY_OPTIONS)
            self.assertTrue(json.loads(r1.metadata_json).get("rejected_negative_fit"))
            self.assertTrue(any(rec.levelno == logging.WARNING for rec in cm1.records))

            # 2nd routine rejection in same regime with valid incumbent downgrades to INFO (zero WARNING spam)
            with self.assertLogs("historical-regression", level="INFO") as cm2:
                r2 = eng.run_regression_cycle(strategy_name=DEFAULT_STRATEGY_OPTIONS)
            self.assertTrue(json.loads(r2.metadata_json).get("rejected_negative_fit"))
            self.assertFalse(any(rec.levelno == logging.WARNING for rec in cm2.records))
            self.assertTrue(any(rec.levelno == logging.INFO for rec in cm2.records))

            # Prior valid incumbent was preserved completely intact
            loaded = load_calibrated_regression_parameters(tm_db, DEFAULT_STRATEGY_OPTIONS, control_db_path=ctrl_db)
            self.assertAlmostEqual(loaded["rapid_tp_pct"], 22.0, places=2)
            self.assertAlmostEqual(loaded["sharpe_ratio"], 1.25, places=2)

            # Legacy default simulate_trade_for_catalyst(allow_short=False) still rejects negative direction
            neg_cat = {
                "symbol": "BEAR00",
                "observed_at": "2026-11-02T16:00:00+00:00",
                "score": 0.90,
                "direction": -1.0,
            }
            self.assertIsNone(eng.simulate_trade_for_catalyst(neg_cat))
            # Institutional clamp corridor unchanged
            clamped = clamp_calibrated_parameters(
                {"rapid_tp_pct": 10.0, "post_spike_dip_exit_pct": 2.0, "stop_loss_pct": 5.0, "min_catalyst_score": 0.2},
                strategy_name=DEFAULT_STRATEGY_OPTIONS,
            )
            self.assertEqual(clamped["rapid_tp_pct"], 15.0)
            self.assertEqual(clamped["post_spike_dip_exit_pct"], 5.0)

    def test_04_vectorized_cpu_and_cuda_parity_with_scalar_simulator(self) -> None:
        """Proves _simulate_abtp_grid_tensor matches simulate_trade_for_catalyst to 1e-4 on long & short paths."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            tp = Path(td)
            tm_db, disc_db, ctrl_db, sed_db = _init_regression_dbs(tp)
            eng = WeekendHistoricalRegressionEngine(tm_db, disc_db, ctrl_db, sed_db)

            t0 = datetime(2026, 11, 5, 14, 0, tzinfo=timezone.utc)
            cats = [
                {
                    "symbol": "L_TP", "observed_at": t0.isoformat(), "direction": 1.0, "effective_score": 0.85,
                    "_forward_bars": [
                        {"as_of": (t0 + timedelta(days=i)).isoformat(), "close": px}
                        for i, px in enumerate([100.0, 102.0, 106.0, 107.0])
                    ],
                },
                {
                    "symbol": "L_DIP", "observed_at": t0.isoformat(), "direction": 1.0, "effective_score": 0.85,
                    "_forward_bars": [
                        {"as_of": (t0 + timedelta(days=i)).isoformat(), "close": px}
                        for i, px in enumerate([100.0, 103.5, 101.0, 100.5])
                    ],
                },
                {
                    "symbol": "S_TP", "observed_at": t0.isoformat(), "direction": -1.0, "effective_score": 0.85,
                    "_forward_bars": [
                        {"as_of": (t0 + timedelta(days=i)).isoformat(), "close": px}
                        for i, px in enumerate([100.0, 97.5, 94.0, 96.0])
                    ],
                },
                {
                    "symbol": "S_DIP", "observed_at": t0.isoformat(), "direction": -1.0, "effective_score": 0.85,
                    "_forward_bars": [
                        {"as_of": (t0 + timedelta(days=i)).isoformat(), "close": px}
                        for i, px in enumerate([100.0, 96.5, 98.8, 99.5])
                    ],
                },
                {
                    "symbol": "S_SL", "observed_at": t0.isoformat(), "direction": -1.0, "effective_score": 0.85,
                    "_forward_bars": [
                        {"as_of": (t0 + timedelta(days=i)).isoformat(), "close": px}
                        for i, px in enumerate([100.0, 102.5, 106.5, 108.0])
                    ],
                },
            ]
            tuples = [(4.0, 1.5, 4.5, 1.5), (2.5, 1.0, 3.0, 1.1)]

            devices = ["cpu"]
            try:
                import torch as _t
                if isinstance(getattr(_t, "__version__", None), str) and _t.cuda.is_available():
                    devices.append("cuda")
            except ImportError:
                pass

            for dev in devices:
                mat, valid, _, backend = eng._simulate_abtp_grid_tensor(
                    cats, tuples, allow_short=True, device=dev
                )
                self.assertEqual(backend, "torch_cuda" if dev == "cuda" else "numpy_cpu")
                for g_i, (s_tp, s_dip, s_sl, s_hwm) in enumerate(tuples):
                    for c_i, cat in enumerate(cats):
                        self.assertTrue(valid[c_i])
                        tr = eng.simulate_trade_for_catalyst(
                            cat,
                            rapid_tp_pct=s_tp,
                            post_spike_dip_exit_pct=s_dip,
                            hwm_activation_pct=s_hwm,
                            stop_loss_pct=s_sl,
                            min_catalyst_score=0.65,
                            clamp_to_threshold=True,
                            allow_short=True,
                        )
                        self.assertIsNotNone(tr)
                        self.assertAlmostEqual(
                            float(mat[g_i, c_i]),
                            float(tr.return_pct),
                            places=3,
                            msg=f"Mismatch on {dev} param={tuples[g_i]} sym={cat['symbol']}",
                        )

    def test_05_quant_worker_auto_recalibration_hermetic_and_regime_trigger(self) -> None:
        """Proves QuantWorker._run_auto_recalibration runs hermetically on temp root, adapts to BEAR_DEFENSIVE,
        and skips redundant runs until interval elapses or regime changes."""
        from trading_control.quant_worker import QuantWorker

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "trading_control" / "config.json").write_text(
                (REPO_ROOT / "trading_control" / "config.json").read_text(encoding="utf-8-sig"),
                encoding="utf-8",
            )
            (root / "trading_control" / "discovery_config.json").write_text(
                (REPO_ROOT / "trading_control" / "discovery_config.json").read_text(encoding="utf-8-sig"),
                encoding="utf-8",
            )
            tm_db, disc_db, ctrl_db, _ = _init_regression_dbs(root / "database")
            Ledger(ctrl_db).set("macro_regime", {"regime": "BEAR_DEFENSIVE", "is_bearish": True})

            bull_paths = [[100.0, 99.0, 96.0, 94.0, 93.0] for _ in range(20)]
            bear_paths = [[100.0, 97.2, 95.5, 97.5, 98.2] for _ in range(24)]
            _seed_directional_market(disc_db, bull_trajectories=bull_paths, bear_trajectories=bear_paths)

            mock_broker = MagicMock()
            mock_broker.schemas = {}
            qw = QuantWorker(root, broker=mock_broker)
            # Run on CPU in unit test for deterministic speed
            qw.device = "cpu"

            # Ensure repo engine dir is importable when root is a temp dir
            import sys
            eng_path = str(REPO_ROOT / "engine")
            added = False
            if eng_path not in sys.path:
                sys.path.insert(0, eng_path)
                added = True
            try:
                out1 = qw._run_auto_recalibration(force=True)
                self.assertTrue(out1["ran"])
                self.assertEqual(out1["regime"], "BEAR_DEFENSIVE")
                opt_stat = out1["results"][DEFAULT_STRATEGY_OPTIONS]
                self.assertFalse(opt_stat["rejected"])
                self.assertGreater(opt_stat["sharpe_ratio"], 0.0)
                self.assertEqual(opt_stat["direction_mode"], "short")

                # Immediate second call without force skips cleanly
                out2 = qw._run_auto_recalibration(force=False)
                self.assertFalse(out2["ran"])
            finally:
                if added and eng_path in sys.path:
                    sys.path.remove(eng_path)


class TestDiscoverWorkerCandidateEnrichment(unittest.TestCase):
    def test_06_enrich_and_balance_discovery_candidates_preserves_provenance_and_both_directions(self) -> None:
        """Proves enrich_discovery_candidate preserves scanner tags, spot, volume, pct_change, and optionable_hint,
        and select_balanced_discovery_candidates covers both upside & downside movers plus unusual options."""
        core_set = {"MARA", "SLV", "XLF"}

        c_opt_bull = enrich_discovery_candidate(
            {
                "symbol": "PLTR", "name": "Palantir", "sources": ["unusual_options", "positive_movers"],
                "discovery_score": 82.0, "liquidity_qualified": True, "has_liquid_options": 0,
                "scanner": {"% Change": "0.068", "Last": "64.50", "Volume": "18500000", "Relative volume": "2.4"},
            },
            live_scanners=["unusual_options", "intraday_momentum_options", "positive_movers"],
            options_core_set=core_set,
        )
        self.assertTrue(c_opt_bull["unusual_options"])
        self.assertTrue(c_opt_bull["optionable_hint"])
        self.assertEqual(c_opt_bull["direction_bias"], "bullish")
        self.assertAlmostEqual(c_opt_bull["pct_change"], 0.068, places=4)
        self.assertAlmostEqual(c_opt_bull["spot"], 64.50, places=2)
        self.assertAlmostEqual(c_opt_bull["last_price"], 64.50, places=2)
        self.assertIn("unusual_options", c_opt_bull["scanner_tags"])
        self.assertIn("intraday_momentum_options", c_opt_bull["live_scanner_tags"])
        self.assertFalse(c_opt_bull["is_core_option_symbol"])

        c_bear_liquid = enrich_discovery_candidate(
            {
                "symbol": "SMCI", "name": "Super Micro", "sources": ["negative_movers", "unusual_volume"],
                "discovery_score": 48.0, "liquidity_qualified": True, "has_liquid_options": 0,
                "scanner": {"% Change": "-0.072", "Last": "32.10", "Volume": "9200000", "Relative volume": "2.8"},
            },
            live_scanners=["negative_movers", "unusual_volume"],
            options_core_set=core_set,
        )
        self.assertFalse(c_bear_liquid["unusual_options"])
        self.assertTrue(c_bear_liquid["optionable_hint"], "Liquid >=$5 high-volume stock should be optionable_hint=True")
        self.assertEqual(c_bear_liquid["direction_bias"], "bearish")
        self.assertAlmostEqual(c_bear_liquid["pct_change"], -0.072, places=4)
        self.assertIn("negative_movers", c_bear_liquid["scanner_tags"])

        c_penny = enrich_discovery_candidate(
            {
                "symbol": "TINY", "name": "Tiny Penny", "sources": ["positive_movers"],
                "discovery_score": 4.0, "liquidity_qualified": False, "has_liquid_options": 0,
                "scanner": {"% Change": "0.18", "Last": "2.15", "Volume": "350000", "Relative volume": "3.1"},
            },
            live_scanners=["positive_movers"],
            options_core_set=core_set,
        )
        self.assertFalse(c_penny["optionable_hint"], "Illiquid sub-$5 stock without option scanner must have optionable_hint=False")

        # Even if 25 bullish stocks outscore bearish stocks, balanced selector keeps BOTH upside & downside movers
        many_bulls = [
            enrich_discovery_candidate(
                {
                    "symbol": f"UP{i:02d}", "sources": ["positive_movers"],
                    "discovery_score": 70.0 + i, "liquidity_qualified": True, "has_liquid_options": 0,
                    "scanner": {"% Change": "0.05", "Last": "25.0", "Volume": "1200000", "Relative volume": "1.8"},
                },
                live_scanners=["positive_movers"],
                options_core_set=core_set,
            )
            for i in range(25)
        ]
        many_bears = [
            enrich_discovery_candidate(
                {
                    "symbol": f"DN{i:02d}", "sources": ["negative_movers"],
                    "discovery_score": 40.0 + i, "liquidity_qualified": True, "has_liquid_options": 0,
                    "scanner": {"% Change": "-0.06", "Last": "30.0", "Volume": "1500000", "Relative volume": "2.1"},
                },
                live_scanners=["negative_movers"],
                options_core_set=core_set,
            )
            for i in range(8)
        ]
        balanced = select_balanced_discovery_candidates([c_opt_bull, c_bear_liquid] + many_bulls + many_bears, limit=24)
        syms_out = {c["symbol"] for c in balanced}
        self.assertIn("PLTR", syms_out)
        self.assertIn("SMCI", syms_out)
        self.assertTrue(any(c["direction_bias"] == "bullish" for c in balanced))
        self.assertTrue(any(c["direction_bias"] == "bearish" for c in balanced))

    def test_07_universe_worker_cycle_persists_enriched_discovery_candidates(self) -> None:
        """Hermetic UniverseWorker.cycle() preserves scanner tags & direction balance in control.db:state."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg = json.loads((REPO_ROOT / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
            cfg["symbols"] = ["SPY", "QQQ"]
            cfg["options_core_universe"] = ["XLF"]
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            dcfg = json.loads((REPO_ROOT / "trading_control" / "discovery_config.json").read_text(encoding="utf-8-sig"))
            dcfg["history_batch_symbols"] = 4
            (root / "trading_control" / "discovery_config.json").write_text(json.dumps(dcfg), encoding="utf-8")

            def _scan_row(tkr: str, chg: str, px: str, vol: str, rvol: str):
                return {
                    "ticker": tkr,
                    "instrument_type": "EQUITY",
                    "instrument_id": f"iid-{tkr}",
                    "columns": {
                        "Name": f"{tkr} Corp",
                        "% Change": chg,
                        "Last": px,
                        "Ask Price": px,
                        "Volume": vol,
                        "Relative volume": rvol,
                        "Market cap": "5000000000",
                    },
                }

            class _MockScanBroker:
                schemas = {}
                def call(self, tool, args):
                    if tool == "preview_scan":
                        fs = json.dumps(args.get("filters") or [])
                        if "FILTER_TYPE_RELATIVE_OPTIONS_VOLUME" in fs and "0.015" in fs:
                            rows = [_scan_row("NVDAX", "0.075", "45.00", "8000000", "2.6")]
                        elif "FILTER_TYPE_RELATIVE_OPTIONS_VOLUME" in fs:
                            rows = [_scan_row("AMDXX", "-0.055", "38.00", "6500000", "2.3")]
                        elif "-0.02" in fs:
                            rows = [_scan_row("BEARX", "-0.062", "22.50", "3200000", "2.5")]
                        elif "0.02" in fs:
                            rows = [_scan_row("BULLX", "0.081", "19.00", "4100000", "2.9")]
                        else:
                            rows = []
                        return {"result": {"total_items": len(rows), "results": rows}}
                    return {"results": []}

            uw = UniverseWorker(root, broker=_MockScanBroker())
            health = uw.cycle()
            self.assertIn(health["status"], ("healthy", "partial"))
            dc = uw.ledger.get("discovery_candidates") or {}
            cands = dc.get("candidates") or []
            by_sym = {c["symbol"]: c for c in cands}
            self.assertIn("NVDAX", by_sym)
            self.assertIn("AMDXX", by_sym)
            self.assertIn("BEARX", by_sym)
            self.assertIn("BULLX", by_sym)

            self.assertTrue(by_sym["NVDAX"]["unusual_options"])
            self.assertTrue(by_sym["NVDAX"]["optionable_hint"])
            self.assertIn("intraday_momentum_options", by_sym["NVDAX"]["scanner_tags"])
            self.assertEqual(by_sym["NVDAX"]["direction_bias"], "bullish")

            self.assertTrue(by_sym["AMDXX"]["unusual_options"])
            self.assertIn("unusual_options", by_sym["AMDXX"]["scanner_tags"])
            self.assertEqual(by_sym["AMDXX"]["direction_bias"], "bearish")

            self.assertEqual(by_sym["BEARX"]["direction_bias"], "bearish")
            self.assertIn("negative_movers", by_sym["BEARX"]["scanner_tags"])
            self.assertGreaterEqual(int(dc.get("bullish_count") or 0), 2)
            self.assertGreaterEqual(int(dc.get("bearish_count") or 0), 2)


class TestGlanceABTPAndDynamicDiscoveryTelemetry(unittest.TestCase):
    def test_08_glance_widgets_and_api_render_abtp_dynamic_discovery_effective_dte_and_equity_sniper(self) -> None:
        """Verifies Glance widgets & /api/options-alpha-summary render ABTP tightness/MFE capture,
        3 dynamic discovery symbols, holiday vs regular effective min_dte, and intraday equity sniper,
        with graceful empty-DB fallback and strict XSS escaping."""
        import glance.campaign_telemetry_server as cts

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            tp = Path(td)
            db_dir = tp / "database"
            logs_dir = tp / "logs"
            tc_dir = tp / "trading_control"
            db_dir.mkdir()
            logs_dir.mkdir()
            tc_dir.mkdir()

            cfg_data = json.loads((REPO_ROOT / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
            cfg_data.update({
                "dynamic_discovery_option_slots": 3,
                "abtp_enabled": True,
                "tenor_min_dte": 7,
                "holiday_week_min_dte": 14,
                "holiday_week_lookahead_days": 4,
                "high_score_equity_intraday_enabled": True,
                "high_score_equity_max_positions": 2,
                "high_score_equity_rapid_tp_pct": 2.5,
                "high_score_equity_max_nav_fraction": 0.16,
            })
            (tc_dir / "config.json").write_text(json.dumps(cfg_data), encoding="utf-8")
            (tc_dir / "discovery_config.json").write_text(
                (REPO_ROOT / "trading_control" / "discovery_config.json").read_text(encoding="utf-8-sig"),
                encoding="utf-8",
            )

            # Seed control.db with ABTP calibration and active intraday sniper equity
            ledger = Ledger(db_dir / "control.db")
            ledger.set("option_sim_calibration", {
                "abtp_tightness_factor": 0.78,
                "mfe_profit_capture_ratio": 0.465,
                "mfe_giveback_events": 3,
                "sample_count": 15,
            })
            ledger.set("intraday_sniper_equities", {"NVDA": {"entry": 140.0, "target": 143.5}})
            ledger.set("account", {
                "equity": 3450.0, "cash": 2900.0, "buying_power": 2900.0,
                "equity_value": 250.0, "options_value": 300.0,
                "option_level": "option_level_2", "positions": {}, "option_positions": {}, "orders": [],
            })

            # Seed options_health.json with 3 dynamic discovery symbols + control_health.json
            now_iso = datetime.now(timezone.utc).isoformat()
            (logs_dir / "options_health.json").write_text(
                json.dumps({
                    "at": now_iso,
                    "status": "healthy",
                    "contracts_evaluated": 612,
                    "liquidity_qualified": 58,
                    "dynamic_discovery_symbols": ["PLTR", "AMD", "NVDA"],
                }),
                encoding="utf-8",
            )
            (logs_dir / "control_health.json").write_text(
                json.dumps({
                    "at": now_iso, "status": "healthy", "equity": 3450.0,
                    "buying_power": 2900.0, "cash": 2900.0, "equity_value": 250.0, "options_value": 300.0,
                }),
                encoding="utf-8",
            )

            # Seed discovery.db option_research with a dynamic discovery contract
            with closing(sqlite3.connect(str(db_dir / "discovery.db"))) as dconn, dconn:
                dconn.execute("CREATE TABLE option_research (contract_id TEXT PRIMARY KEY, payload TEXT, updated_at TEXT)")
                dconn.execute(
                    "INSERT INTO option_research VALUES (?, ?, ?)",
                    (
                        "cid-pltr-dyn",
                        json.dumps({
                            "symbol": "PLTR", "type": "call", "strike": 65.0, "expiration": "2026-12-18",
                            "dte_days": 24, "bid": 2.40, "ask": 2.48, "spread_fraction": 0.032,
                            "liquidity_qualified": True, "gpu_mc_pop": 0.56, "calibrated_ev_usd": 14.25,
                            "execution_eligible": True, "discovery_source": "dynamic_discovery",
                        }),
                        now_iso,
                    ),
                )

            with patch.object(cts, "ROOT", tp), patch.object(cts, "DB_DIR", db_dir), patch.object(cts, "LOGS", logs_dir):
                # 1) Holiday week (Tue 2026-11-24 before Thanksgiving) -> effective_min_dte == 14
                tel_hol = cts._load_abtp_and_discovery_telemetry(cfg_data, ref_date=date(2026, 11, 24))
                self.assertEqual(tel_hol["effective_min_dte"], 14)
                self.assertTrue(tel_hol["holiday_dte_guard_active"])
                self.assertEqual(tel_hol["dynamic_discovery_symbols"], ["PLTR", "AMD", "NVDA"])
                self.assertAlmostEqual(tel_hol["abtp_tightness_factor"], 0.78, places=3)
                self.assertAlmostEqual(tel_hol["mfe_profit_capture_ratio"], 0.465, places=4)
                self.assertEqual(tel_hol["mfe_giveback_events"], 3)
                self.assertTrue(tel_hol["high_score_equity_intraday_enabled"])
                self.assertEqual(tel_hol["high_score_equity_active_count"], 1)

                # 2) Post-holiday week (Mon 2026-11-30) -> effective_min_dte auto-reverts to 7
                tel_reg = cts._load_abtp_and_discovery_telemetry(cfg_data, ref_date=date(2026, 11, 30))
                self.assertEqual(tel_reg["effective_min_dte"], 7)
                self.assertFalse(tel_reg["holiday_dte_guard_active"])

                # 3) HTML widgets render cleanly with all ABTP & Dynamic Discovery fields
                port_html = cts.render_portfolio_widget()
                self.assertIn("PLTR, AMD, NVDA", port_html)
                self.assertIn("0.78x", port_html)
                self.assertIn("46.5%", port_html)
                self.assertIn("ACTIVE (1/2 pos", port_html)

                lb_html = cts.render_options_leaderboard_widget()
                self.assertIn("PLTR, AMD, NVDA", lb_html)
                self.assertIn("DYNAMIC", lb_html)

                harv_html = cts.render_options_harvester_widget()
                self.assertIn("0.78x", harv_html)
                self.assertIn("46.5%", harv_html)
                self.assertIn("PLTR, AMD, NVDA", harv_html)
                self.assertIn("ACTIVE (1/2", harv_html)

                # 4) Live hermetic HTTP check on /api/options-alpha-summary & /api/telemetry
                srv = ThreadingHTTPServer(("127.0.0.1", 0), cts.TelemetryHandler)
                port = srv.server_address[1]
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/options-alpha-summary", timeout=3.0) as resp:
                        self.assertEqual(resp.status, 200)
                        payload = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(payload["options_discovery"]["dynamic_discovery_symbols"], ["PLTR", "AMD", "NVDA"])
                    self.assertEqual(payload["options_discovery"]["dynamic_discovery_slots"], 3)
                    self.assertAlmostEqual(payload["abtp"]["abtp_tightness_factor"], 0.78, places=3)
                    self.assertAlmostEqual(payload["abtp"]["mfe_profit_capture_ratio"], 0.465, places=4)
                    self.assertTrue(payload["high_score_equity_intraday"]["enabled"])
                    self.assertEqual(payload["high_score_equity_intraday"]["active_count"], 1)

                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/telemetry", timeout=3.0) as resp2:
                        self.assertEqual(resp2.status, 200)
                        t_payload = json.loads(resp2.read().decode("utf-8"))
                    self.assertEqual(t_payload["metrics"]["dynamic_discovery_symbols"], ["PLTR", "AMD", "NVDA"])
                finally:
                    srv.shutdown()
                    srv.server_close()

                # 5) XSS escaping on malicious dynamic_discovery_symbols
                (logs_dir / "options_health.json").write_text(
                    json.dumps({"dynamic_discovery_symbols": ["<script>alert(1)</script>"]}),
                    encoding="utf-8",
                )
                xss_html = cts.render_portfolio_widget()
                self.assertNotIn("<script>", xss_html.lower())
                self.assertIn("&lt;SCRIPT&gt;", xss_html)

            # 6) Completely empty workspace gracefully defaults without raising
            empty_tp = tp / "empty_root"
            empty_tp.mkdir()
            with patch.object(cts, "ROOT", empty_tp), patch.object(cts, "DB_DIR", empty_tp / "db"), patch.object(cts, "LOGS", empty_tp / "logs"):
                tel_empty = cts._load_abtp_and_discovery_telemetry()
                self.assertEqual(tel_empty["dynamic_discovery_symbols"], [])
                self.assertAlmostEqual(tel_empty["abtp_tightness_factor"], 1.0, places=3)
                self.assertIsNone(tel_empty["mfe_profit_capture_ratio"])
                self.assertEqual(tel_empty["effective_min_dte"], 7)
                self.assertFalse(tel_empty["high_score_equity_intraday_enabled"])
                self.assertNotIn("Traceback", cts.render_portfolio_widget())
                self.assertNotIn("Traceback", cts.render_options_harvester_widget())
                self.assertNotIn("Traceback", cts.render_options_leaderboard_widget())

    def test_09_persist_calibrated_parameters_honors_alias_db_kwargs_and_never_leaks(self) -> None:
        """Regression guard (#144): alias DB kwargs (tm_db_path/ctrl_db_path) must route strictly
        to the caller's isolated temp DBs and NEVER fall through to live DEFAULT_TRADING_MEMORY_DB."""
        import engine.weekend_historical_regression as whr

        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            sentinel_tm = tp / "sentinel_live_trading_memory.db"
            sentinel_ctrl = tp / "sentinel_live_control.db"
            iso_tm = tp / "isolated_tm.db"
            iso_ctrl = tp / "isolated_ctrl.db"
            with closing(sqlite3.connect(str(iso_ctrl))) as cconn:
                cconn.execute("CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                cconn.commit()

            with patch.object(whr, "DEFAULT_TRADING_MEMORY_DB", sentinel_tm), patch.object(
                whr, "DEFAULT_CONTROL_DB", sentinel_ctrl
            ):
                row_id = whr.persist_calibrated_parameters(
                    params={
                        "strategy_name": whr.DEFAULT_STRATEGY_EQUITIES,
                        "min_catalyst_score": 0.70,
                        "rapid_tp_pct": 5.5,
                        "post_spike_dip_exit_pct": 2.0,
                        "stop_loss_pct": 6.0,
                        "win_rate": 0.60,
                        "profit_factor": 1.75,
                        "sharpe_ratio": 1.5,
                        "sample_trades": 20,
                    },
                    tm_db_path=iso_tm,
                    ctrl_db_path=iso_ctrl,
                )
            self.assertGreater(row_id, 0)
            self.assertFalse(sentinel_tm.exists(), "Alias kwarg tm_db_path leaked into DEFAULT_TRADING_MEMORY_DB!")
            self.assertFalse(sentinel_ctrl.exists(), "Alias kwarg ctrl_db_path leaked into DEFAULT_CONTROL_DB!")
            with closing(sqlite3.connect(str(iso_tm))) as conn:
                row = conn.execute(
                    "SELECT strategy_name, sample_count FROM campaign_regression_parameters WHERE id = ?",
                    (row_id,),
                ).fetchone()
            self.assertEqual(row, (whr.DEFAULT_STRATEGY_EQUITIES, 20))
            with closing(sqlite3.connect(str(iso_ctrl))) as cconn:
                srow = cconn.execute(
                    "SELECT value FROM state WHERE key = 'campaign_regression_parameters'"
                ).fetchone()
            self.assertIsNotNone(srow)
            self.assertEqual(json.loads(srow[0])[whr.DEFAULT_STRATEGY_EQUITIES]["sample_count"], 20)


if __name__ == "__main__":
    unittest.main()
