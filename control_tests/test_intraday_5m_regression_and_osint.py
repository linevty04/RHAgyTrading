"""Regression & Integration Suite for 5-Minute Intraday Store, Pessimistic Intrabar Regression,
Dual-Clock OSINT Modifiers, and Upgraded `ci-proto` Time-of-Day Analog & Backfill Grading.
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
from trading_control.ci_foundation_engine import (
    CI_HORIZON_CONTRACT_VERSION,
    CrossTickerAnalogIndex,
    backfill_grade_intraday_forecasts_from_5m_store,
    count_analog_bank_windows,
    load_mamba3_residual_adapter,
)
from trading_control.intraday_5m_store import (
    DEFAULT_STORE_PATH,
    Intraday5mStore,
    _pack_ohlcv_blob,
    verify_store_qa,
)
from trading_control.osint_event_study import _next_nyse_open_utc_after_date
from trading_control.pattern_shape_engine import evaluate_osint_pattern_modifier

REPO_ROOT = Path(__file__).resolve().parent.parent
NY_TZ = ZoneInfo("America/New_York")


def _create_mini_5m_store(db_path: Path, sym_bars: dict[str, list[tuple[int, float, float, float, float, float]]]) -> None:
    """Creates a minimal synthetic `intraday_5m_cache.sqlite` for isolated unit testing."""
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
        conn.execute("INSERT INTO meta VALUES ('min_date', '\"2026-11-01\"')")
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
                (sym.upper(), "test", len(rows), 1, int(ts[0]), int(ts[-1]), "2026-11-10", "2026-11-10", 1e6, float(np.mean(c)), 1e8, blob),
            )
        conn.commit()


class TestIntraday5mRegressionAndOsint(unittest.TestCase):
    def test_01_live_5m_store_dst_hygiene_and_reconciliation(self) -> None:
        """Production 5-minute store passes Europe/Warsaw->ET DST week (2026-10-26..30), OHLC & SQLite QA."""
        if not DEFAULT_STORE_PATH.is_file():
            self.skipTest("intraday_5m_cache.sqlite not built")
        qa = verify_store_qa(DEFAULT_STORE_PATH)
        self.assertTrue(qa["qa_passed"], f"QA failed: {qa}")
        self.assertTrue(qa["dst_week_2026_10_26_to_30_ok"])
        self.assertTrue(qa["ohlc_and_monotonic_ok"])
        self.assertEqual(qa["sqlite_quick_check"], ["ok"])
        self.assertGreaterEqual(int(qa["meta"]["stored_symbols"]), 10000)
        self.assertEqual(qa["spy_sessions"], 108)
        for d_iso in ("2026-10-26", "2026-10-27", "2026-10-28", "2026-10-29", "2026-10-30"):
            self.assertEqual(qa["dst_week_detail"][d_iso], ("09:30", "15:55", 78))

    def test_02_pessimistic_5m_intrabar_stop_before_tp_ordering(self) -> None:
        """When a single 5-minute bar's [low, high] spans BOTH stop-loss AND take-profit, stop-loss MUST fill first."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            st_p = p / "intraday_5m_cache.sqlite"
            disc_p = p / "discovery.db"
            tm_p = p / "trading_memory.db"
            sqlite3.connect(str(disc_p)).close()
            sqlite3.connect(str(tm_p)).close()

            t0 = int(datetime(2026, 11, 10, 14, 30, tzinfo=timezone.utc).timestamp())
            # Bar 0 (entry bar): opens at 100.00, closes 100.50 (no stop/TP)
            # Bar 1 (volatile whip bar): opens 100.50, low=96.00 (-4% hits 3% SL!), high=108.00 (+8% hits 5% TP!)
            _create_mini_5m_store(
                st_p,
                {
                    "TEST": [
                        (t0, 100.0, 100.8, 99.6, 100.5, 50000.0),
                        (t0 + 300, 100.5, 108.0, 96.0, 107.0, 120000.0),
                    ]
                },
            )
            eng = WeekendHistoricalRegressionEngine(
                trading_memory_db=tm_p,
                discovery_db=disc_p,
                intraday_5m_db=st_p,
                use_intraday_5m=True,
            )
            cat = {
                "symbol": "TEST",
                "direction": 1.0,
                "score": 0.85,
                "effective_score": 0.85,
                "observed_at": datetime.fromtimestamp(t0 - 60, tz=timezone.utc).isoformat(),
                "usable_at": datetime.fromtimestamp(t0 - 60, tz=timezone.utc).isoformat(),
                "source_domain": "test.com",
            }
            tr = eng.simulate_trade_for_catalyst(
                cat,
                rapid_tp_pct=5.0,
                post_spike_dip_exit_pct=1.5,
                stop_loss_pct=3.0,
                slippage_pct=0.0,
                min_catalyst_score=0.65,
            )
            self.assertIsNotNone(tr)
            # Must trigger STOP-LOSS first (pessimistic intrabar ordering), NOT take_profit!
            self.assertEqual(tr.exit_reason, "stop_loss")
            self.assertLessEqual(tr.return_pct, -2.99)

    def test_03_ci_proto_tod_analog_reranking_and_zero_lookahead(self) -> None:
        """Stage-2 Time-of-Day re-ranking favors same-hour intraday twins and strictly enforces zero lookahead."""
        # Two identical latent+zpath+vol twins: Twin A at 14:30 UTC (09:30 ET), Twin B at 20:00 UTC (15:00 ET),
        # plus Twin C in the FUTURE (realized_due > query_origin -> MUST be strictly excluded!).
        q_ep = datetime(2026, 11, 20, 14, 30, tzinfo=timezone.utc).timestamp()
        ep_a = datetime(2026, 11, 10, 14, 30, tzinfo=timezone.utc).timestamp()
        ep_b = datetime(2026, 11, 10, 20, 0, tzinfo=timezone.utc).timestamp()
        ep_future = datetime(2026, 11, 20, 14, 25, tzinfo=timezone.utc).timestamp()  # due 2h later > q_ep!

        lat_vec = np.ones((1, 640), dtype=np.float32)
        lat_vec /= np.linalg.norm(lat_vec)
        zp_vec = np.ones((1, 16), dtype=np.float32)
        zp_vec /= np.linalg.norm(zp_vec)

        idx = CrossTickerAnalogIndex(
            symbols=np.array(["AAA", "BBB", "FUTURE"], dtype="<U16"),
            horizon_keys=np.array(["intraday_1h", "intraday_1h", "intraday_1h"], dtype="<U16"),
            end_ts_epochs=np.array([ep_a, ep_b, ep_future], dtype=np.float64),
            realized_due_epochs=np.array([ep_a + 7200, ep_b + 7200, ep_future + 7200], dtype=np.float64),
            end_ts_isos=np.array(["2026-11-10T14:30:00", "2026-11-10T20:00:00", "2026-11-20T14:25:00"], dtype="<U32"),
            latents=np.repeat(lat_vec, 3, axis=0),
            zpaths=np.repeat(zp_vec, 3, axis=0),
            log_vols=np.array([-4.0, -4.0, -4.0], dtype=np.float32),
            forward_paths=np.array([
                np.full(24, 0.02, dtype=np.float32),
                np.full(24, -0.02, dtype=np.float32),
                np.full(24, 0.25, dtype=np.float32),
            ]),
            mfe_rets=np.array([0.03, 0.01, 0.30], dtype=np.float32),
            mae_rets=np.array([-0.01, -0.03, 0.0], dtype=np.float32),
            device="cpu",
        )
        res = idx.query(
            symbol="QQQ",
            horizon_key="intraday_1h",
            query_origin_epoch=q_ep,
            query_latent=lat_vec[0],
            query_zpath=zp_vec[0],
            query_vol=float(np.exp(-4.0)),
            horizon_steps=12,
            bar_seconds=300,
        )
        self.assertEqual(res["analog_n"], 2)  # FUTURE strictly excluded!
        matches = res["analog_top_matches"]
        self.assertEqual([m["symbol"] for m in matches], ["AAA", "BBB"])
        self.assertGreater(matches[0]["score"], matches[1]["score"])

    def test_04_causal_5m_backfill_grader_rejects_future_marks(self) -> None:
        """backfill_grade_intraday_forecasts_from_5m_store ONLY accepts bar_end_dt <= due_dt."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            st_p = p / "intraday_5m_cache.sqlite"
            mem_p = p / "trading_memory.db"
            t_open = int(datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc).timestamp())
            # Single 5m bar covering 15:00..15:05 UTC (bar_end_ts = 15:05:00Z, close = 102.0)
            _create_mini_5m_store(st_p, {"NVDA": [(t_open, 100.0, 102.5, 99.5, 102.0, 100000.0)]})

            with closing(sqlite3.connect(str(mem_p))) as conn:
                conn.execute(
                    """
                    CREATE TABLE ci_forecasts (
                        forecast_id TEXT PRIMARY KEY, symbol TEXT, horizon_key TEXT, horizon_steps INTEGER,
                        bar_seconds INTEGER, origin_ts TEXT, target_due_ts TEXT, template_id TEXT,
                        origin_spot REAL, raw_quantiles_json TEXT, cal_quantiles_json TEXT,
                        t0_quantiles_json TEXT, analog_summary_json TEXT, realized_spot REAL,
                        resolved_at TEXT, pinball_loss REAL, rw_pinball_loss REAL, covered_80 INTEGER,
                        outcome_status TEXT, matched_mark_ts TEXT, matched_mark_source TEXT,
                        matched_mark_receipt_ts TEXT, horizon_contract_version TEXT
                    )
                    """
                )
                q9 = json.dumps([98.0, 99.0, 99.5, 100.0, 100.5, 101.0, 101.5, 102.5, 104.0])
                # Row 1: due at 15:06:00Z -> bar closing at 15:05:00Z is 60s BEFORE due (VALID!)
                conn.execute(
                    "INSERT INTO ci_forecasts (forecast_id, symbol, horizon_key, horizon_steps, bar_seconds, origin_ts, target_due_ts, template_id, origin_spot, raw_quantiles_json, cal_quantiles_json, outcome_status, horizon_contract_version) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("f_ok", "NVDA", "intraday_1h", 12, 300, "2026-11-10T14:06:00Z", "2026-11-10T15:06:00Z", "T2", 100.0, q9, q9, "ungradable", CI_HORIZON_CONTRACT_VERSION),
                )
                # Row 2: due at 15:04:59Z -> bar closing at 15:05:00Z is 1s AFTER due (MUST REJECT!)
                conn.execute(
                    "INSERT INTO ci_forecasts (forecast_id, symbol, horizon_key, horizon_steps, bar_seconds, origin_ts, target_due_ts, template_id, origin_spot, raw_quantiles_json, cal_quantiles_json, outcome_status, horizon_contract_version) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("f_future", "NVDA", "intraday_1h", 12, 300, "2026-11-10T14:04:59Z", "2026-11-10T15:04:59Z", "T2", 100.0, q9, q9, "ungradable", CI_HORIZON_CONTRACT_VERSION),
                )
                conn.commit()

            res = backfill_grade_intraday_forecasts_from_5m_store(mem_p, st_p, max_tolerance_seconds=300)
            self.assertEqual(res["recovered"], 1)
            with closing(sqlite3.connect(str(mem_p))) as conn:
                r_ok = conn.execute("SELECT outcome_status, matched_mark_source, realized_spot FROM ci_forecasts WHERE forecast_id='f_ok'").fetchone()
                r_fut = conn.execute("SELECT outcome_status, realized_spot FROM ci_forecasts WHERE forecast_id='f_future'").fetchone()
            self.assertEqual(r_ok, ("scored", "stooq_5m_historical", 102.0))
            self.assertEqual(r_fut, ("ungradable", None))

    def test_05_osint_date_only_anchor_and_pattern_modifier(self) -> None:
        """Date-only OSINT strictly anchors to D+1 09:30 ET; sec_424B5 vetoes longs & boosts bear puts."""
        # Friday 2026-12-04 date-only filing -> strictly Monday 2026-12-07 09:30 ET!
        ep_next = _next_nyse_open_utc_after_date("2026-12-04")
        dt_ny = datetime.fromtimestamp(ep_next, tz=timezone.utc).astimezone(NY_TZ)
        self.assertEqual(dt_ny.strftime("%Y-%m-%d %H:%M"), "2026-12-07 09:30")

        with tempfile.TemporaryDirectory() as tmp:
            disc_p = Path(tmp) / "discovery.db"
            with closing(sqlite3.connect(str(disc_p))) as conn:
                conn.execute("CREATE TABLE catalysts (symbol TEXT, kind TEXT, direction REAL, score REAL, observed_at TEXT)")
                conn.execute("INSERT INTO catalysts VALUES ('DILU', 'sec_424B5', -0.45, 0.90, '2026-12-04T00:00:00Z')")
                conn.execute("INSERT INTO catalysts VALUES ('BUYI', 'sec_form4_cluster', 0.80, 0.90, '2026-12-04T00:00:00Z')")
                conn.execute("INSERT INTO catalysts VALUES ('BUYI', 'llm_earnings', 0.72, 0.88, '2026-12-04T15:00:00Z')")
                conn.commit()

            m_long_dilu = evaluate_osint_pattern_modifier(disc_p, "DILU", "long", as_of_date="2026-12-05")
            self.assertTrue(m_long_dilu["hard_sec_dilution_veto"])
            self.assertLess(m_long_dilu["score_delta"], 0.0)

            m_short_dilu = evaluate_osint_pattern_modifier(disc_p, "DILU", "short", as_of_date="2026-12-05")
            self.assertFalse(m_short_dilu["hard_sec_dilution_veto"])
            self.assertAlmostEqual(m_short_dilu["score_delta"], 0.30, places=4)

            m_long_buy = evaluate_osint_pattern_modifier(disc_p, "BUYI", "long", as_of_date="2026-12-05")
            self.assertFalse(m_long_buy["hard_sec_dilution_veto"])
            self.assertAlmostEqual(m_long_buy["score_delta"], 0.45, places=4)

    def test_06_live_upgraded_ci_analog_bank_and_promoted_adapters(self) -> None:
        """Production ci_analog_bank.npz & quantile_residual_adapter.npz hold expanded 5m analogs & 3 promoted horizons."""
        bank_p = REPO_ROOT / "database" / "ci_analog_bank.npz"
        ad_p = REPO_ROOT / "models" / "ci-proto" / "adapters" / "quantile_residual_adapter.npz"
        counts = count_analog_bank_windows(bank_p)
        self.assertGreaterEqual(counts["daily_windows"], 32000)
        self.assertGreaterEqual(counts["intraday_windows"], 35000)
        ad = load_mamba3_residual_adapter(ad_p)
        self.assertIsNotNone(ad)
        promoted = set(ad.get("promoted_horizons") or [])
        self.assertTrue({"intraday_30m", "intraday_1h", "intraday_2h"}.issubset(promoted))


if __name__ == "__main__":
    unittest.main()
