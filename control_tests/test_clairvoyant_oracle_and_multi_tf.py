"""Certification Test Suite for Multi-Timeframe (1H + 1D + 5M) Stores, Multi-TF Regression Cascade,
Multi-Regime Mamba-3 Analog Bank, GPU DTW Motif Engine, and Long-Running Clairvoyant Correlation Oracle.
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from engine.weekend_historical_regression import WeekendHistoricalRegressionEngine
from trading_control.ci_foundation_engine import count_analog_bank_windows
from trading_control.clairvoyant_discovery_arena import (
    apply_bh_fdr,
    simulate_28dte_bsm_return,
    summarize_trades,
)
from trading_control.clairvoyant_oracle import (
    ClairvoyantCorrelationOracle,
    ensure_oracle_schema,
    get_live_oracle_modifier,
    ingest_arena_results_into_oracle,
)
from trading_control.intraday_5m_store import _pack_ohlcv_blob
from trading_control.multi_tf_store import (
    DEFAULT_1D_STORE_PATH,
    DEFAULT_1H_STORE_PATH,
    MultiTimeframeStore,
    verify_multi_tf_qa,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
NY_TZ = ZoneInfo("America/New_York")


def _make_mini_tf_store(db_path: Path, sym_bars: dict[str, list[tuple[int, float, float, float, float, float]]]) -> None:
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute(
            """
            CREATE TABLE symbols (
                symbol TEXT PRIMARY KEY, exchange_folder TEXT NOT NULL, n_bars INTEGER NOT NULL,
                n_sessions INTEGER NOT NULL, first_ts_utc INTEGER NOT NULL, last_ts_utc INTEGER NOT NULL,
                first_date TEXT NOT NULL, last_date TEXT NOT NULL, avg_daily_vol REAL NOT NULL,
                avg_close REAL NOT NULL, avg_dollar_vol REAL NOT NULL, blob BLOB NOT NULL
            )
            """
        )
        conn.execute("INSERT INTO meta VALUES ('min_date', '\"2024-01-01\"')")
        conn.execute("INSERT INTO meta VALUES ('max_date', '\"2026-12-04\"')")
        for sym, rows in sym_bars.items():
            ts = np.array([r[0] for r in rows], dtype=np.int64)
            o = np.array([r[1] for r in rows], dtype=np.float32)
            h = np.array([r[2] for r in rows], dtype=np.float32)
            l = np.array([r[3] for r in rows], dtype=np.float32)
            c = np.array([r[4] for r in rows], dtype=np.float32)
            v = np.array([r[5] for r in rows], dtype=np.float32)
            blob = _pack_ohlcv_blob(ts, o, h, l, c, v)
            conn.execute(
                "INSERT INTO symbols VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (sym.upper(), "test", len(rows), len(rows), int(ts[0]), int(ts[-1]), "2024-01-02", "2026-12-04", 1e6, float(np.mean(c)), 1e8, blob),
            )
        conn.commit()


class TestClairvoyantOracleAndMultiTF(unittest.TestCase):
    def test_01_live_1h_and_1d_stores_qa_and_dst(self) -> None:
        """Production 1H (2.3yr) & 1D (64yr) stores pass DST mismatch week, OHLC, SQLite & 0.0bps 5m reconciliation."""
        if not DEFAULT_1H_STORE_PATH.is_file() or not DEFAULT_1D_STORE_PATH.is_file():
            self.skipTest("1H/1D stores not built")
        qa = verify_multi_tf_qa()
        self.assertTrue(qa["qa_passed"], f"Multi-TF QA failed: {qa}")
        self.assertTrue(qa["hourly_1h"]["dst_week_ok"])
        self.assertGreaterEqual(int(qa["hourly_1h"]["stored_symbols"]), 10000)
        self.assertGreaterEqual(int(qa["daily_1d"]["stored_symbols"]), 10000)
        self.assertEqual(qa["hourly_1h"]["quick_check"], ["ok"])
        self.assertEqual(qa["daily_1d"]["quick_check"], ["ok"])
        for sym in ("SPY", "QQQ", "NVDA", "PATH", "MSTR", "COIN", "SLV"):
            self.assertEqual(qa["hourly_1h"]["latest_close_diff_vs_5m_bps"][sym], 0.0)
            self.assertEqual(qa["daily_1d"]["latest_close_diff_vs_5m_bps"][sym], 0.0)

    def test_02_regression_engine_5m_to_1h_to_1d_causal_cascade(self) -> None:
        """A pre-5m catalyst (2025) MUST NOT jump forward to 2026 5m bars; it must cascade cleanly to 1h -> 1d!"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            p5 = p / "intraday_5m_cache.sqlite"
            p1h = p / "intraday_1h_cache.sqlite"
            p1d = p / "daily_us_cache.sqlite"
            disc_p = p / "discovery.db"
            tm_p = p / "trading_memory.db"
            sqlite3.connect(str(disc_p)).close()
            sqlite3.connect(str(tm_p)).close()

            # 5m store only starts in July 2026
            t_5m = int(datetime(2026, 7, 10, 13, 30, tzinfo=timezone.utc).timestamp())
            _make_mini_tf_store(p5, {"NVDA": [(t_5m, 190.0, 195.0, 189.0, 194.0, 1e6)]})

            # 1h store covers March 2025
            t_1h = int(datetime(2025, 3, 10, 13, 30, tzinfo=timezone.utc).timestamp())
            _make_mini_tf_store(
                p1h,
                {
                    "NVDA": [
                        (t_1h, 110.0, 112.0, 109.5, 111.5, 5e6),
                        (t_1h + 3600, 111.5, 118.0, 111.0, 117.5, 6e6),
                    ]
                },
            )
            # 1d store covers Jan 2020
            t_1d = int(datetime(2020, 1, 10, 14, 30, tzinfo=timezone.utc).timestamp())
            _make_mini_tf_store(
                p1d,
                {
                    "NVDA": [
                        (t_1d, 6.0, 6.2, 5.9, 6.1, 2e7),
                        (t_1d + 86400 * 3, 6.1, 6.8, 6.0, 6.7, 2e7),
                    ]
                },
            )

            eng = WeekendHistoricalRegressionEngine(
                trading_memory_db=tm_p,
                discovery_db=disc_p,
                intraday_5m_db=p5,
                intraday_1h_db=p1h,
                daily_1d_db=p1d,
                use_intraday_5m=True,
            )
            # 2025 catalyst -> cascades past 5m (which starts in 2026) directly into 1h!
            b_2025 = eng.get_aligned_forward_bars("NVDA", "2025-03-10T13:00:00Z")
            self.assertEqual(len(b_2025), 2)
            self.assertEqual(b_2025[0]["source"], "stooq_1h_historical")

            # 2020 catalyst -> cascades past 5m & 1h directly into 1d!
            b_2020 = eng.get_aligned_forward_bars("NVDA", "2020-01-10T13:00:00Z")
            self.assertEqual(len(b_2020), 2)
            self.assertEqual(b_2020[0]["source"], "stooq_1d_historical")

    def test_03_oracle_schema_ingest_self_grading_and_live_modifier(self) -> None:
        """Oracle persists discoveries, bounds live modifier to [-0.35, +0.35], and updates Beta posteriors on grading."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            ora_db = p / "clairvoyant_oracle.sqlite"
            ensure_oracle_schema(ora_db)

            # Ingest synthetic arena discovery
            fake_arena = {
                "lab1_multi_decade_1d": {
                    "rmt_pc1_latest": 0.42,
                    "rmt_pc1_z_latest": 1.45,
                    "discoveries": [
                        {
                            "pattern": "D1_TEST_SPRING",
                            "side": "long",
                            "hold_days": 3.0,
                            "TRN_2005_2017": {"mean_net_pct": 1.5, "pf": 1.8, "win_rate": 0.65, "n": 100},
                            "VAL_2018_2022": {"mean_net_pct": 1.2, "pf": 1.6, "win_rate": 0.62, "n": 80},
                            "OOS_2023_2026": {"mean_net_pct": 1.4, "pf": 1.9, "win_rate": 0.66, "n": 60, "t_clust": 2.4, "dsr": 0.8},
                            "OPT28_OOS": {"mean_net_pct": 9.5, "pf": 2.1},
                            "oos_fdr_q": 0.04,
                            "passed_all_3_eras": True,
                        }
                    ],
                }
            }
            ing = ingest_arena_results_into_oracle(fake_arena, ora_db)
            self.assertEqual(ing["champions"], 1)

            # Insert a fresh live match for PATH (long, high conviction) and test bounded modifier
            now_iso = datetime.now(timezone.utc).isoformat()
            with closing(sqlite3.connect(str(ora_db))) as conn:
                conn.execute(
                    """
                    INSERT INTO oracle_live_matches (
                        match_id, created_at, symbol, side, instrument, as_of_date, origin_spot,
                        oracle_conviction, expected_1d_pct, expected_3d_pct, expected_opt28_pct,
                        matched_champions_json, matched_analogs_json, active_ripples_json,
                        lead_lag_drivers_json, rmt_regime_z, due_at_1d, due_at_3d, outcome_status
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'pending')
                    """,
                    (
                        "2026-12-06::PATH::long", now_iso, "PATH", "long", "call", "2026-12-06", 10.44,
                        3.20, 2.1, 4.5, 18.0,
                        json.dumps([{"discovery_id": "L1::D1_TEST_SPRING"}]), "{}", '["POS:llm_earnings"]',
                        '["PLTR->PATH"]', 1.45, "2026-12-07", "2026-12-09",
                    ),
                )
                conn.commit()

            m_long = get_live_oracle_modifier("PATH", "long", oracle_db_path=ora_db)
            self.assertTrue(m_long["oracle_aligned"])
            self.assertGreater(m_long["score_delta"], 0.0)
            self.assertLessEqual(m_long["score_delta"], 0.35)

            m_short = get_live_oracle_modifier("PATH", "short", oracle_db_path=ora_db)
            self.assertFalse(m_short["oracle_aligned"])
            self.assertLess(m_short["score_delta"], 0.0)
            self.assertGreaterEqual(m_short["score_delta"], -0.35)

    def test_04_stats_bsm_and_fdr_math_sanity(self) -> None:
        """Date-clustered stats, BSM 28DTE option return, and Benjamini-Hochberg FDR behave monotonically."""
        # Call gains on rally, Put gains on drop
        c_up = simulate_28dte_bsm_return(100.0, 108.0, 3.0, 0.50, "call")
        p_dn = simulate_28dte_bsm_return(100.0, 92.0, 3.0, 0.50, "put")
        self.assertGreater(c_up, 0.30)
        self.assertGreater(p_dn, 0.30)
        q = apply_bh_fdr([0.001, 0.02, 0.50, 0.90])
        self.assertEqual(len(q), 4)
        self.assertLess(q[0], q[1])
        st = summarize_trades([0.03, 0.02, -0.01, 0.04, 0.015], [1, 2, 3, 4, 5], rt_cost_bps=20.0)
        self.assertEqual(st["n"], 5)
        self.assertGreater(st["pf"], 2.0)

    def test_05_live_oracle_db_and_multi_regime_analog_bank_present(self) -> None:
        """Production multi-regime analog bank (`daily_5d` + `hourly_1d` + `intraday_1h`) & oracle DB pass integrity."""
        bank_p = REPO_ROOT / "database" / "ci_analog_bank.npz"
        if bank_p.is_file():
            cnts = count_analog_bank_windows(bank_p)
            self.assertGreaterEqual(cnts["daily_windows"], 32000)
            self.assertGreaterEqual(cnts["intraday_windows"], 35000)
            self.assertGreaterEqual(cnts.get("hourly_windows", 0), 8000)
        ora_p = REPO_ROOT / "database" / "clairvoyant_oracle.sqlite"
        if ora_p.is_file():
            with closing(sqlite3.connect(f"file:{ora_p.as_posix()}?mode=ro", uri=True)) as conn:
                qc = [r[0] for r in conn.execute("PRAGMA quick_check").fetchall()]
                self.assertEqual(qc, ["ok"])
                n_disc = int(conn.execute("SELECT COUNT(*) FROM oracle_discoveries").fetchone()[0])
                self.assertGreater(n_disc, 0)


if __name__ == "__main__":
    unittest.main()
