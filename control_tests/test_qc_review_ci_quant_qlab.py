"""
Comprehensive QC Logic Code Review verification suite for:
  - CI Foundation Engine & Worker (R5, R6, Provenance)
  - Dynamic Capital Harvester (Bugs A, B, C)
  - Q-Lab Engines, Research Daemon & Quant Worker (Q1, Q2, Q3/Q4, R10, C09, R2, R4)
  - Weekend Historical Regression & Option Mechanics Replay (R3, R7)
  - Zero Pandas4Warning / deprecation warnings in Quant Worker off-hours calendar checks

Strictly hermetic: all SQLite DBs and state live under pytest `tmp_path`;
production `database/*.db` files are NEVER opened for writes or mutated.
"""

from __future__ import annotations

import json
import math
import sqlite3
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import numpy as np
import pytest


# =============================================================================
# 1. R5 — Bar Start vs Bar End, Tight Grading, Outcome Status, Session/DST, Provenance
# =============================================================================


def test_r5_bar_start_vs_bar_end_rejects_future_close(tmp_path: Path):
    """5-min bar beginning at 10:00 closes at 10:05 and MUST NEVER grade a 10:00 maturity target."""
    from trading_control.ci_foundation_engine import _match_realized_bar_price, _parse_iso_utc
    from trading_control.ci_foundation_worker import CIFoundationWorker

    orig_dt = _parse_iso_utc("2026-03-10T09:30:00+00:00")
    due_dt = _parse_iso_utc("2026-03-10T10:00:00+00:00")

    # Only a bar starting at 10:00 (which closes at 10:05) exists -> MUST NOT match!
    bars_future_only = [
        {
            "symbol": "NVDA",
            "begins_at": "2026-03-10T10:00:00+00:00",
            "bar_start_ts": "2026-03-10T10:00:00+00:00",
            "bar_end_ts": "2026-03-10T10:05:00+00:00",
            "as_of": "2026-03-10T10:00:00+00:00",  # even if legacy as_of held begins_at!
            "bar_seconds": 300,
            "close": 125.0,
        }
    ]
    assert (
        _match_realized_bar_price(
            bars_future_only, due_dt=due_dt, orig_dt=orig_dt, is_intraday=True, bar_seconds=300
        )
        is None
    )

    # Adding the 09:55-10:00 bar (bar_end_ts == 10:00) -> MUST match 120.0 (NOT 125.0)!
    bars_with_causal = [
        {
            "symbol": "NVDA",
            "begins_at": "2026-03-10T09:55:00+00:00",
            "bar_start_ts": "2026-03-10T09:55:00+00:00",
            "bar_end_ts": "2026-03-10T10:00:00+00:00",
            "as_of": "2026-03-10T10:00:00+00:00",
            "bar_seconds": 300,
            "close": 120.0,
        },
        bars_future_only[0],
    ]
    px, matched_ts, matched_src = _match_realized_bar_price(
        bars_with_causal,
        due_dt=due_dt,
        orig_dt=orig_dt,
        is_intraday=True,
        bar_seconds=300,
        return_meta=True,
    )
    assert px == pytest.approx(120.0)
    assert matched_src
    assert _parse_iso_utc(matched_ts) == due_dt

    # Also verify CIFoundationWorker._load_observed_intraday_bars resamples observed quotes into bar_start_ts vs bar_end_ts!
    quotes_dir = tmp_path / "database" / "observed" / "quotes"
    quotes_dir.mkdir(parents=True, exist_ok=True)
    (quotes_dir / "2026-03-10.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"symbol": "NVDA", "observed_at": "2026-03-10T10:00:10Z", "last": 121.0}),
                json.dumps({"symbol": "NVDA", "observed_at": "2026-03-10T10:04:50Z", "last": 125.0}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    w = object.__new__(CIFoundationWorker)
    w.root = tmp_path
    w._observed_file_cache = {}
    loaded_map = w._load_observed_intraday_bars(["NVDA"])
    assert "NVDA" in loaded_map and len(loaded_map["NVDA"]) == 1
    b0 = loaded_map["NVDA"][0]
    assert _parse_iso_utc(b0["bar_start_ts"]) == _parse_iso_utc("2026-03-10T10:00:00Z")
    assert _parse_iso_utc(b0["bar_end_ts"]) == _parse_iso_utc("2026-03-10T10:05:00Z")
    assert _parse_iso_utc(b0["as_of"]) == _parse_iso_utc("2026-03-10T10:05:00Z")
    assert b0["close"] == pytest.approx(125.0)


def test_r5_tight_tolerances_and_explicit_outcome_status_denominator(tmp_path: Path):
    """Eliminate +/-15m intraday, 1h late spot fallback, 3-day daily drift, and exclude null/premature rows from denominator."""
    from trading_control.ci_foundation_engine import (
        ensure_ci_tables,
        get_forecast_outcome_counts,
        grade_matured_forecasts,
        recalibrate_ci_state_from_history,
    )

    mem_db = tmp_path / "trading_memory.db"
    ensure_ci_tables(mem_db)

    now_dt = datetime(2026, 3, 12, 16, 0, 0, tzinfo=timezone.utc)
    q9_aapl = json.dumps([98.0, 98.5, 99.0, 99.5, 100.5, 101.0, 101.5, 102.0, 102.5])
    q9_msft = json.dumps([196.0, 197.0, 198.0, 199.0, 201.0, 202.0, 203.0, 204.0, 205.0])
    q9_nvda = json.dumps([145.0, 146.5, 148.0, 149.5, 152.0, 154.0, 156.0, 158.0, 160.0])
    q9_amd = json.dumps([115.0, 117.0, 118.5, 120.0, 122.0, 123.5, 125.0, 126.5, 128.0])
    q9_tsla = json.dumps([240.0, 242.0, 244.0, 246.0, 250.0, 253.0, 256.0, 258.0, 260.0])

    with sqlite3.connect(str(mem_db)) as conn:
        conn.execute(
            """
            INSERT INTO ci_forecasts(
                forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                origin_ts, target_due_ts, target_session_date, template_id, origin_spot,
                raw_quantiles_json, cal_quantiles_json, analog_summary_json, outcome_status
            ) VALUES
            ('f_aapl', 'AAPL', 'intraday_30m', 6, 300, '2026-03-12T15:29:15+00:00', '2026-03-12T15:59:15+00:00', '2026-03-12', 'T4', 100.0, ?, ?, '{}', 'pending'),
            ('f_msft', 'MSFT', 'intraday_30m', 6, 300, '2026-03-12T14:30:00+00:00', '2026-03-12T15:00:00+00:00', '2026-03-12', 'T4', 200.0, ?, ?, '{}', 'pending'),
            ('f_nvda', 'NVDA', 'daily_5d', 5, 86400, '2026-03-04T21:00:00+00:00', '2026-03-11T20:00:00+00:00', '2026-03-11', 'T4', 150.0, ?, ?, '{}', 'pending'),
            ('f_amd', 'AMD', 'daily_5d', 5, 86400, '2026-03-04T21:00:00+00:00', '2026-03-11T20:00:00+00:00', '2026-03-11', 'T4', 120.0, ?, ?, '{}', 'pending')
            """,
            (q9_aapl, q9_aapl, q9_msft, q9_msft, q9_nvda, q9_nvda, q9_amd, q9_amd),
        )
        conn.execute(
            """
            INSERT INTO ci_forecasts(
                forecast_id, symbol, horizon_key, horizon_steps, bar_seconds,
                origin_ts, target_due_ts, template_id, origin_spot,
                raw_quantiles_json, cal_quantiles_json, analog_summary_json,
                resolved_at, realized_spot, pinball_loss, rw_pinball_loss, covered_80, outcome_status
            ) VALUES
            ('f_tsla_bad', 'TSLA', 'intraday_30m', 6, 300, '2026-03-12T10:00:00+00:00', '2026-03-12T12:00:00+00:00', 'T4', 250.0,
             ?, ?, '{}', '2026-03-12T11:00:00+00:00', NULL, NULL, NULL, NULL, 'ungradable')
            """,
            (q9_tsla, q9_tsla),
        )
        conn.commit()

    res = grade_matured_forecasts(
        mem_db_path=mem_db,
        spots={"AAPL": 101.0, "MSFT": 205.0, "NVDA": 155.0, "AMD": 123.0},
        spot_timestamps={
            "AAPL": "2026-03-12T15:59:10+00:00",  # causal quote <= due, within 5s!
            "MSFT": "2026-03-12T16:00:00+00:00",  # 1h AFTER due -> MUST BE REJECTED!
        },
        daily_bars={
            "NVDA": [
                {"as_of": "2026-03-10T20:00:00+00:00", "close": 151.0},
                {"as_of": "2026-03-12T20:00:00+00:00", "close": 158.0},
            ],
            "AMD": [
                {"as_of": "2026-03-11T20:00:00+00:00", "close": 122.4},
            ],
        },
        now_utc=now_dt,
    )
    assert res["graded"] == 2

    with sqlite3.connect(str(mem_db)) as conn:
        conn.row_factory = sqlite3.Row
        rows = {r["symbol"]: dict(r) for r in conn.execute("SELECT * FROM ci_forecasts").fetchall()}

    assert rows["AAPL"]["outcome_status"] == "scored"
    assert rows["AAPL"]["realized_spot"] == pytest.approx(101.0)
    assert rows["AMD"]["outcome_status"] == "scored"
    assert rows["AMD"]["realized_spot"] == pytest.approx(122.4)
    assert rows["MSFT"]["outcome_status"] != "scored"
    assert rows["MSFT"]["realized_spot"] is None
    assert rows["NVDA"]["outcome_status"] != "scored"
    assert rows["NVDA"]["realized_spot"] is None

    # After 50h pass (>48h intraday expiry), MSFT transitions explicitly to 'expired' (excluded from denominator!)
    res_later = grade_matured_forecasts(
        mem_db_path=mem_db,
        spots={"MSFT": 205.0},
        spot_timestamps={"MSFT": "2026-03-14T18:00:00+00:00"},
        now_utc=now_dt + timedelta(hours=50),
    )
    assert res_later["expired"] >= 1
    counts = get_forecast_outcome_counts(mem_db)
    assert counts["scored"] == 2
    assert counts["expired"] >= 1
    assert counts["ungradable"] >= 1

    # Recalibration & ci_calibration_state denominator MUST count ONLY the 2 genuinely scored rows (never TSLA/MSFT/NVDA)!
    recalibrate_ci_state_from_history(mem_db)
    with sqlite3.connect(str(mem_db)) as conn:
        tot_n = conn.execute(
            "SELECT SUM(resolved_n) FROM ci_calibration_state WHERE scope_key = 'T4'"
        ).fetchone()[0]
    assert int(tot_n) == 2


def test_r5_exchange_session_maturity_and_dst_calendar_features(tmp_path: Path):
    """daily_5d ALWAYS advances 5 NYSE trading sessions (never Sunday), and calendar features respect sessions & per-bar DST."""
    from trading_control import ci_foundation_engine as cfe
    from trading_control.ci_foundation_worker import CIFoundationWorker, _advance_nyse_sessions_utc

    # Nov 24, 2026 (Tue): +5 calendar days would be Sunday Nov 29 (the QC review bug!).
    # Skipping Thanksgiving Thu Nov 26 & weekend Nov 28-29 -> 5 NYSE sessions = Wed Dec 2, 2026!
    tue_before_thanksgiving = datetime(2026, 11, 24, 19, 0, 0, tzinfo=timezone.utc)
    due_worker_dt, due_worker_date = _advance_nyse_sessions_utc(tue_before_thanksgiving, 5)
    due_engine_dt = cfe._advance_nyse_trading_days(tue_before_thanksgiving, 5, use_session_close=True)
    assert due_worker_date == "2026-12-02"
    assert due_worker_dt.date().isoformat() == "2026-12-02"
    assert due_worker_dt.weekday() == 2  # Wednesday, NEVER Sunday!
    assert due_engine_dt.date().isoformat() == "2026-12-02"

    # Verify worker fallback _persist_signal_dict persists exact NYSE session target_due_ts for daily_5d
    mem_db = tmp_path / "mem.db"
    w = object.__new__(CIFoundationWorker)
    w.root = tmp_path
    w._ensure_fallback_schema(mem_db, cfe)
    payload = {
        "as_of": tue_before_thanksgiving.isoformat(),
        "source_ts": tue_before_thanksgiving.isoformat(),
        "spot": 140.0,
        "q10": -0.02,
        "q25": -0.01,
        "q50": 0.02,
        "q75": 0.04,
        "q90": 0.06,
        "expected_return_pct": 2.0,
        "uncertainty_width_pct": 8.0,
        "ci_rank_score": 0.5,
        "ci_uncertainty": 0.04,
        "prob_positive": 0.65,
        "effective_weight": 0.25,
        "promotion_mode": "PILOT",
        "backend_used": "numpy_fallback",
        "checkpoint_sha256": "abc123",
        "artifact_revision": "rev1",
    }
    w._persist_signal_dict(mem_db, "NVDA", "daily_5d", payload)
    with sqlite3.connect(str(mem_db)) as conn:
        row = conn.execute(
            "SELECT target_due_ts, target_session_date, outcome_status, checkpoint_sha256, backend_used "
            "FROM ci_forecasts WHERE horizon_key = 'daily_5d'"
        ).fetchone()
    assert row is not None
    assert row[1] == "2026-12-02"
    assert row[0].startswith("2026-12-02")
    assert row[2] == "pending"
    assert row[3] == "abc123"
    assert row[4] == "numpy_fallback"

    # Calendar-feature builder returns shape (4, length + horizon):
    #   Daily:    [sin_doy, cos_doy, sin(2*pi*dow/5), cos(2*pi*dow/5)]
    #   Intraday: [sin_tod, cos_tod, session_ramp,    cos(2*pi*dow/5)]
    # Origin Friday 2026-03-06 (doy=65 -> tm_yday-1=64, dow=4):
    #   Next daily trading session MUST be Monday 2026-03-09 (tm_yday-1=67, dow=0), NEVER Saturday 2026-03-07 (tm_yday-1=65)!
    fri_origin = datetime(2026, 3, 6, 21, 0, 0, tzinfo=timezone.utc)
    cal_daily = cfe.build_et_calendar_covariates(fri_origin, length=2, horizon=5, bar_seconds=86400)
    assert cal_daily.shape == (4, 7)
    fut_daily = cal_daily[:, 2:]  # shape (4, 5)
    mon_doy_sin = math.sin(2.0 * math.pi * 67.0 / 365.25)
    mon_doy_cos = math.cos(2.0 * math.pi * 67.0 / 365.25)
    assert fut_daily[0, 0] == pytest.approx(mon_doy_sin, abs=1e-4)
    assert fut_daily[1, 0] == pytest.approx(mon_doy_cos, abs=1e-4)
    # Monday has dow=0 -> sin(0)=0.0, cos(0)=1.0; next 5 sessions are Mon(0), Tue(1), Wed(2), Thu(3), Fri(4)
    for k in range(5):
        assert fut_daily[2, k] == pytest.approx(math.sin(2.0 * math.pi * float(k) / 5.0), abs=1e-4)
        assert fut_daily[3, k] == pytest.approx(math.cos(2.0 * math.pi * float(k) / 5.0), abs=1e-4)

    # Per-timestamp DST offset check on intraday bars spanning 2026-03-08 02:00 AM spring-forward:
    # 2026-03-08T06:00:00Z = 01:00 EST; +2h = 2026-03-08T08:00:00Z = 04:00 EDT (NOT 03:00 EST!)
    dst_origin = datetime(2026, 3, 8, 6, 0, 0, tzinfo=timezone.utc)
    cal_dst = cfe.build_et_calendar_covariates(dst_origin, length=1, horizon=2, bar_seconds=3600)
    assert cal_dst.shape == (4, 3)
    expected_sin_4 = math.sin(2.0 * math.pi * 240.0 / 1440.0)
    expected_cos_4 = math.cos(2.0 * math.pi * 240.0 / 1440.0)
    assert cal_dst[0, 2] == pytest.approx(expected_sin_4, abs=1e-4)
    assert cal_dst[1, 2] == pytest.approx(expected_cos_4, abs=1e-4)


def test_r5_forecast_provenance_recorded(tmp_path: Path):
    """Forecast records carry checkpoint_sha256, artifact_revision, backend_used, and t0_quantiles_json."""
    from trading_control.ci_foundation_engine import CIFoundationEngine, _compute_file_sha256

    mem_db = tmp_path / "trading_memory.db"
    disc_db = tmp_path / "discovery.db"
    model_dir = tmp_path / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = model_dir / "dummy_ckpt.pt"
    ckpt_file.write_bytes(b"ci_mamba_checkpoint_payload_v1")
    sha = _compute_file_sha256(ckpt_file)
    assert sha is not None and len(sha) == 64

    engine = CIFoundationEngine(
        root=tmp_path,
        model_dir=model_dir,
        mem_db_path=mem_db,
        disc_db_path=disc_db,
        analog_bank_path=tmp_path / "analog.npz",
        adapter_path=tmp_path / "adapter.json",
        device="cpu",
    )
    engine.checkpoint_sha256 = sha
    now_dt = datetime(2026, 3, 12, 16, 0, 0, tzinfo=timezone.utc)
    bars_5m = [
        {
            "as_of": (now_dt - timedelta(minutes=5 * (20 - i))).isoformat(),
            "bar_start_ts": (now_dt - timedelta(minutes=5 * (21 - i))).isoformat(),
            "bar_end_ts": (now_dt - timedelta(minutes=5 * (20 - i))).isoformat(),
            "close": 100.0 + 0.1 * i,
            "volume": 10000,
        }
        for i in range(21)
    ]
    bars_1d = [
        {
            "as_of": (now_dt - timedelta(days=35 - i)).isoformat(),
            "close": 90.0 + 0.3 * i,
            "volume": 500000,
        }
        for i in range(36)
    ]
    out = engine.run_tactical_cycle(
        symbols=["NVDA"],
        spots={"NVDA": 102.0},
        spot_timestamps={"NVDA": now_dt.isoformat()},
        intraday_bars={"NVDA": bars_5m},
        daily_bars={"NVDA": bars_1d},
        now_utc=now_dt,
    )
    assert out["symbols_scored"] == 1
    assert out["stale_abstained_count"] == 0
    assert out["backend_used"] in ("numpy_fallback", "cpu_mamba", "cuda_mamba")
    assert out["checkpoint_sha256"] == sha
    assert out["artifact_revision"]

    with sqlite3.connect(str(mem_db)) as conn:
        conn.row_factory = sqlite3.Row
        frows = [dict(r) for r in conn.execute("SELECT * FROM ci_forecasts WHERE symbol = 'NVDA'").fetchall()]
    assert len(frows) >= 2
    for fr in frows:
        assert fr["outcome_status"] == "pending"
        assert fr["checkpoint_sha256"] == sha
        assert fr["artifact_revision"]
        assert fr["backend_used"] in ("numpy_fallback", "cpu_mamba", "cuda_mamba")
        assert fr["t0_quantiles_json"]
        t0q = json.loads(fr["t0_quantiles_json"])
        assert isinstance(t0q, list) and len(t0q) == 9


# =============================================================================
# 2. R6 — Fresh Output Timestamps Hiding Stale Inputs
# =============================================================================


def test_r6_stale_inputs_preserve_source_ts_and_abstain(tmp_path: Path):
    """Frozen/stale bars & quotes preserve true source_ts, mark stale_input=1 / STALE_ABSTAIN, and yield zero actionable signals."""
    from trading_control.ci_foundation_engine import CIFoundationEngine, load_ci_signals_map

    mem_db = tmp_path / "trading_memory.db"
    disc_db = tmp_path / "discovery.db"
    empty_model_dir = tmp_path / "empty_models"
    empty_model_dir.mkdir(parents=True, exist_ok=True)
    engine = CIFoundationEngine(
        root=tmp_path,
        model_dir=empty_model_dir,
        mem_db_path=mem_db,
        disc_db_path=disc_db,
        analog_bank_path=tmp_path / "analog.npz",
        adapter_path=tmp_path / "adapter.json",
        device="cpu",
    )
    # Simulate a 7-day feed freeze: inputs frozen at March 5, cycle running March 12!
    frozen_ts = datetime(2026, 3, 5, 16, 0, 0, tzinfo=timezone.utc)
    now_dt = datetime(2026, 3, 12, 16, 0, 0, tzinfo=timezone.utc)
    stale_5m = [
        {"as_of": (frozen_ts - timedelta(minutes=5 * (15 - i))).isoformat(), "close": 100.0 + 0.05 * i, "volume": 1000}
        for i in range(16)
    ]
    stale_1d = [
        {"as_of": (frozen_ts - timedelta(days=35 - i)).isoformat(), "close": 95.0 + 0.1 * i, "volume": 100000}
        for i in range(36)
    ]

    out = engine.run_tactical_cycle(
        symbols=["AAPL"],
        spots={"AAPL": 100.75},
        spot_timestamps={"AAPL": frozen_ts.isoformat()},
        intraday_bars={"AAPL": stale_5m},
        daily_bars={"AAPL": stale_1d},
        max_input_age_seconds=900.0,
        now_utc=now_dt,
    )
    assert out["stale_abstained_count"] >= 1
    assert "AAPL" in out["stale_symbols"]

    # Live ci_forecasts MUST NOT be logged for stale inputs!
    with sqlite3.connect(str(mem_db)) as conn:
        conn.row_factory = sqlite3.Row
        fc_cnt = conn.execute("SELECT COUNT(*) FROM ci_forecasts WHERE symbol = 'AAPL'").fetchone()[0]
        srows = [dict(r) for r in conn.execute("SELECT * FROM ci_tactical_signals WHERE symbol = 'AAPL'").fetchall()]
    assert fc_cnt == 0
    assert len(srows) >= 1
    for row in srows:
        assert row["stale_input"] == 1
        assert float(row["effective_weight"]) == 0.0
        assert row["promotion_mode"] == "STALE_ABSTAIN"
        assert row["abstain_reason"]
        assert str(row["source_ts"]).startswith("2026-03-05")
        assert str(row["as_of"]).startswith("2026-03-05")
        assert float(row["worst_input_age_seconds"]) >= 6 * 86400.0

    # Downstream load_ci_signals_map MUST return zero actionable entries!
    actionable = load_ci_signals_map(mem_db, max_age_intraday_s=900.0, max_age_daily_s=86400.0, now_utc=now_dt)
    assert actionable == {}
    with_stale = load_ci_signals_map(
        mem_db, max_age_intraday_s=900.0, max_age_daily_s=86400.0, now_utc=now_dt, include_stale=True
    )
    assert "AAPL" in with_stale
    assert float(with_stale["AAPL"].get("effective_weight", 0.0)) == 0.0
    assert with_stale["AAPL"].get("stale_input") is True


# =============================================================================
# 3. Harvester — Bugs A, B, C
# =============================================================================


def test_harvester_bug_a_default_and_scheduled_vol_parity(tmp_path: Path, monkeypatch):
    """Default DB route (holdings=None) and scheduled route (holdings=list) produce BIT-IDENTICAL vol & targets."""
    from engine import qlab_dynamic_capital_harvester as h_mod

    mem_db = tmp_path / "trading_memory.db"
    monkeypatch.setattr(h_mod, "DB_PATH", str(mem_db))

    with sqlite3.connect(str(mem_db)) as conn:
        conn.executescript(
            """
            CREATE TABLE live_positions (
                symbol TEXT PRIMARY KEY,
                shares REAL,
                avg_cost REAL,
                current_price REAL,
                current_value REAL,
                unrealized_pnl REAL,
                unrealized_pnl_pct REAL,
                updated_at TEXT
            );
            CREATE TABLE experimental_positions (
                symbol TEXT PRIMARY KEY,
                shares REAL,
                entry_price REAL,
                current_price REAL,
                take_profit_price REAL,
                stop_loss_price REAL
            );
            CREATE TABLE qlab_signals (
                symbol TEXT,
                timestamp TEXT,
                compound_evidence_score REAL,
                quantum_expected_return REAL,
                vol_of_vol REAL,
                current_price REAL,
                bates_expected_price REAL,
                ising_susceptibility REAL,
                annualized_vol REAL,
                is_synthetic INTEGER DEFAULT 0
            );
            """
        )
        # Case 1: Legacy row with ONLY vol_of_vol=2.50 (NULL annualized_vol)
        conn.execute("INSERT INTO live_positions VALUES ('NVDA', 10, 100.0, 102.0, 1020.0, 20.0, 2.0, '2026-03-12T15:00:00Z')")
        conn.execute("INSERT INTO experimental_positions VALUES ('NVDA', 10, 100.0, 102.0, 0.0, 0.0)")
        conn.execute("INSERT INTO qlab_signals VALUES ('NVDA', '2026-03-12T15:00:00Z', 60.0, 1.5, 2.50, 102.0, 103.5, 2.0, NULL, 0)")
        # Case 2: Modern row with real annualized_vol=0.42 AND vol_of_vol=2.10
        conn.execute("INSERT INTO live_positions VALUES ('AMD', 10, 100.0, 104.0, 1040.0, 40.0, 4.0, '2026-03-12T15:00:00Z')")
        conn.execute("INSERT INTO experimental_positions VALUES ('AMD', 10, 100.0, 104.0, 0.0, 0.0)")
        conn.execute("INSERT INTO qlab_signals VALUES ('AMD', '2026-03-12T15:00:00Z', 60.0, 1.5, 2.10, 104.0, 105.5, 2.0, 0.42, 0)")
        conn.commit()

    harvester = h_mod.DynamicCapitalHarvester(device="cpu")
    res_default = harvester.evaluate_holdings(holdings=None, enforce_live_guards=False)
    res_sched = harvester.evaluate_holdings(
        holdings=[
            {"symbol": "NVDA", "shares": 10.0, "avg_cost": 100.0, "current_price": 102.0},
            {"symbol": "AMD", "shares": 10.0, "avg_cost": 100.0, "current_price": 104.0},
        ],
        enforce_live_guards=False,
    )
    by_def = {r["symbol"]: r for r in res_default["holdings"]}
    by_sch = {r["symbol"]: r for r in res_sched["holdings"]}

    for sym in ("NVDA", "AMD"):
        assert by_def[sym]["vol_pct"] == by_sch[sym]["vol_pct"]
        assert by_def[sym]["dynamic_tp"] == by_sch[sym]["dynamic_tp"]
        assert by_def[sym]["dynamic_sl"] == by_sch[sym]["dynamic_sl"]
        assert by_def[sym]["action"] == by_sch[sym]["action"]
    # AMD MUST use real annualized_vol=42% (not vol_of_vol=210%!)
    assert by_def["AMD"]["vol_pct"] == pytest.approx(42.0, abs=0.01)


def test_harvester_bug_b_zero_or_null_tactical_stop_preserves_trailing_stop(tmp_path: Path, monkeypatch):
    """Counterexample: entry=100, peak=100, mark=80, fixed_tp=110, fixed_sl=0 or NULL MUST trigger STOP_LOSS_EXIT."""
    from engine import qlab_dynamic_capital_harvester as h_mod

    mem_db = tmp_path / "trading_memory.db"
    monkeypatch.setattr(h_mod, "DB_PATH", str(mem_db))

    with sqlite3.connect(str(mem_db)) as conn:
        conn.executescript(
            """
            CREATE TABLE live_positions (
                symbol TEXT PRIMARY KEY,
                shares REAL,
                avg_cost REAL,
                current_price REAL,
                current_value REAL,
                unrealized_pnl REAL,
                unrealized_pnl_pct REAL,
                updated_at TEXT
            );
            CREATE TABLE experimental_positions (
                symbol TEXT PRIMARY KEY,
                shares REAL,
                entry_price REAL,
                current_price REAL,
                take_profit_price REAL,
                stop_loss_price REAL
            );
            CREATE TABLE qlab_signals (
                symbol TEXT,
                timestamp TEXT,
                compound_evidence_score REAL,
                quantum_expected_return REAL,
                vol_of_vol REAL,
                current_price REAL,
                bates_expected_price REAL,
                ising_susceptibility REAL,
                annualized_vol REAL,
                is_synthetic INTEGER DEFAULT 0
            );
            """
        )
        # SQL NULL on stop_loss_price MUST NOT raise TypeError!
        conn.execute("INSERT INTO live_positions VALUES ('NULLSL', 10, 100.0, 80.0, 800.0, -200.0, -20.0, '2026-03-12T15:00:00Z')")
        conn.execute("INSERT INTO live_positions VALUES ('ZEROSL', 10, 100.0, 80.0, 800.0, -200.0, -20.0, '2026-03-12T15:00:00Z')")
        conn.execute("INSERT INTO live_positions VALUES ('VALIDSL', 10, 100.0, 95.0, 950.0, -50.0, -5.0, '2026-03-12T15:00:00Z')")
        conn.execute("INSERT INTO experimental_positions VALUES ('NULLSL', 10, 100.0, 80.0, 110.0, NULL)")
        conn.execute("INSERT INTO experimental_positions VALUES ('ZEROSL', 10, 100.0, 80.0, 110.0, 0.0)")
        conn.execute("INSERT INTO experimental_positions VALUES ('VALIDSL', 10, 100.0, 95.0, 110.0, 92.0)")
        conn.execute("INSERT INTO qlab_signals VALUES ('NULLSL', '2026-03-12T15:00:00Z', 55.0, 0.5, 0.25, 80.0, 81.0, 2.0, 0.35, 0)")
        conn.execute("INSERT INTO qlab_signals VALUES ('ZEROSL', '2026-03-12T15:00:00Z', 55.0, 0.5, 0.25, 80.0, 81.0, 2.0, 0.35, 0)")
        conn.execute("INSERT INTO qlab_signals VALUES ('VALIDSL', '2026-03-12T15:00:00Z', 55.0, 0.5, 0.25, 95.0, 96.0, 2.0, 0.35, 0)")
        conn.commit()

    devices_to_test: List[Any] = ["cpu"]
    if h_mod.HAS_TORCH and h_mod.HAS_CUDA:
        devices_to_test.append("cuda")

    for dev in devices_to_test:
        harvester = h_mod.DynamicCapitalHarvester(device=dev)
        # Default DB path (SQL NULL + 0.0)
        res_db = {r["symbol"]: r for r in harvester.evaluate_holdings(holdings=None, enforce_live_guards=False)["holdings"]}
        for sym in ("NULLSL", "ZEROSL"):
            assert res_db[sym]["dynamic_sl"] > 80.0
            assert res_db[sym]["action"] == "STOP_LOSS_EXIT"
        assert res_db["VALIDSL"]["dynamic_sl"] == pytest.approx(92.0)

        # Explicit scheduled path
        res_ex = {
            r["symbol"]: r
            for r in harvester.evaluate_holdings(
                holdings=[
                    {"symbol": "ZEROSL", "shares": 10.0, "avg_cost": 100.0, "current_price": 80.0},
                    {"symbol": "NULLSL", "shares": 10.0, "avg_cost": 100.0, "current_price": 80.0},
                    {"symbol": "VALIDSL", "shares": 10.0, "avg_cost": 100.0, "current_price": 95.0},
                ],
                enforce_live_guards=False,
            )["holdings"]
        }
        assert res_ex["ZEROSL"]["action"] == "STOP_LOSS_EXIT"
        assert res_ex["ZEROSL"]["dynamic_sl"] > 80.0
        assert res_ex["NULLSL"]["action"] == "STOP_LOSS_EXIT"
        assert res_ex["NULLSL"]["dynamic_sl"] > 80.0
        assert res_ex["VALIDSL"]["dynamic_sl"] == pytest.approx(92.0)


def test_harvester_bug_c_first_passage_time_zero_boundary(tmp_path: Path, monkeypatch):
    """When S0 == target (or already past target), first-passage returns hit_prob=1.0 and expected_time=0.0 deterministically."""
    from engine import qlab_dynamic_capital_harvester as h_mod

    monkeypatch.setattr(h_mod, "DB_PATH", str(tmp_path / "m.db"))
    if not h_mod.HAS_TORCH:
        pytest.skip("PyTorch not installed in this venv; first-passage tensor simulator requires torch")

    import torch

    harvester = h_mod.DynamicCapitalHarvester(device="cpu")
    probs, exp_t = harvester.simulate_first_passage_times_gpu(
        prices=torch.tensor([100.0, 105.0], dtype=torch.float32),
        drifts=torch.tensor([0.05, 0.05], dtype=torch.float32),
        vols=torch.tensor([0.40, 0.40], dtype=torch.float32),
        targets=torch.tensor([100.0, 100.0], dtype=torch.float32),
        num_paths=512,
        time_horizon_days=5.0,
        direction="upper",
    )
    assert float(probs[0]) == pytest.approx(1.0)
    assert float(exp_t[0]) == pytest.approx(0.0)
    assert float(probs[1]) == pytest.approx(1.0)
    assert float(exp_t[1]) == pytest.approx(0.0)

    probs_lo, exp_t_lo = harvester.simulate_first_passage_times_gpu(
        prices=torch.tensor([95.0, 90.0], dtype=torch.float32),
        drifts=torch.tensor([0.05, 0.05], dtype=torch.float32),
        vols=torch.tensor([0.40, 0.40], dtype=torch.float32),
        targets=torch.tensor([95.0, 95.0], dtype=torch.float32),
        num_paths=512,
        time_horizon_days=5.0,
        direction="lower",
    )
    assert float(probs_lo[0]) == pytest.approx(1.0)
    assert float(exp_t_lo[0]) == pytest.approx(0.0)
    assert float(probs_lo[1]) == pytest.approx(1.0)
    assert float(exp_t_lo[1]) == pytest.approx(0.0)


# =============================================================================
# 4. Q1, Q2, Q3/Q4, R10 — Q-Lab Engines, Daemon, and Quant Worker
# =============================================================================


def test_q2_portfolio_optimizer_separate_weights_simplex_and_atomic_run_retention(tmp_path: Path, monkeypatch):
    """Q2: Persist kelly_weight & sharpe_weight separately + run_id; sum(top_weight) <= 100%; atomic run_id retention."""
    from engine import qlab_quantum_portfolio_optimizer as qpo
    from engine import quant_analyzer as qa

    mem_db = tmp_path / "trading_memory.db"
    disc_db = tmp_path / "discovery.db"
    monkeypatch.setattr(qpo, "DB_PATH", str(mem_db))

    with sqlite3.connect(str(mem_db)) as conn:
        conn.executescript(
            """
            CREATE TABLE live_positions (symbol TEXT, shares REAL, current_value REAL);
            CREATE TABLE qlab_signals (symbol TEXT, compound_evidence_score REAL, quantum_expected_return REAL, current_price REAL, bates_expected_price REAL);
            """
        )
        conn.commit()
    with sqlite3.connect(str(disc_db)) as conn:
        conn.execute("CREATE TABLE bars (symbol TEXT, as_of TEXT, close REAL, volume REAL)")
        conn.commit()

    opt = qpo.QuantumPortfolioOptimizer(device="cpu")

    # Persist 125 batches of 4 symbols each (exceeds retention cap of 120 complete run_id batches!)
    # Intentionally pass raw weights whose Kelly + Sharpe sum to 200% to verify normalization fixes 199.93% bug!
    allocs = [
        {"symbol": "NVDA", "optimal_kelly_pct": 80.0, "optimal_sharpe_pct": 50.0, "optimal_sortino_pct": 60.0},
        {"symbol": "AMD", "optimal_kelly_pct": 60.0, "optimal_sharpe_pct": 50.0, "optimal_sortino_pct": 40.0},
        {"symbol": "MSFT", "optimal_kelly_pct": 40.0, "optimal_sharpe_pct": 50.0, "optimal_sortino_pct": 60.0},
        {"symbol": "AAPL", "optimal_kelly_pct": 20.0, "optimal_sharpe_pct": 50.0, "optimal_sortino_pct": 40.0},
    ]
    for i in range(125):
        opt._record_optimization_to_db(
            {
                "run_id": f"batch_{i:03d}",
                "device": "CPU",
                "simulations": 1000,
                "duration_sec": 0.1,
                "max_sharpe_ratio": 1.8,
                "max_sortino_ratio": 2.1,
                "max_kelly_growth": 0.22,
                "allocations": allocs,
                "observed_as_of": "2026-03-12T16:00:00+00:00",
                "is_synthetic": False,
            }
        )

    with sqlite3.connect(str(mem_db)) as conn:
        conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute("SELECT * FROM qlab_portfolio_optimization").fetchall()]

    # Atomic run_id retention -> EXACTLY 120 complete batches x 4 symbols = 480 rows (NEVER partial slices!)
    runs: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        runs.setdefault(r["run_id"], []).append(r)
    assert len(runs) == 120
    assert "batch_124" in runs and "batch_000" not in runs
    for rid, batch in runs.items():
        assert len(batch) == 4
        assert sum(float(x["top_weight"]) for x in batch) <= 100.0 + 1e-6
        assert sum(float(x["allocation_weight"]) for x in batch) <= 1.0 + 1e-6
        assert sum(float(x["kelly_weight"]) for x in batch) == pytest.approx(1.0, abs=1e-4)
        assert sum(float(x["sharpe_weight"]) for x in batch) == pytest.approx(1.0, abs=1e-4)
        assert all(int(x["is_synthetic"]) == 0 for x in batch)

    # Sparse historicals (<3 real symbols) MUST abort cleanly instead of synthesizing sine waves!
    with sqlite3.connect(str(mem_db)) as conn:
        cnt_before = conn.execute("SELECT COUNT(*) FROM qlab_portfolio_optimization").fetchone()[0]
    dummy_bridge = mock.MagicMock()
    dummy_bridge.call_tool.return_value = {"data": {"results": []}}
    with mock.patch.object(qa, "RobinhoodBridge", return_value=dummy_bridge):
        sweep = qpo.run_portfolio_optimization_sweep()
    assert isinstance(sweep, dict)
    assert sweep["status"] == "insufficient_real_data"
    assert sweep["is_synthetic"] is True
    with sqlite3.connect(str(mem_db)) as conn:
        cnt_after = conn.execute("SELECT COUNT(*) FROM qlab_portfolio_optimization").fetchone()[0]
    assert cnt_after == cnt_before


def test_q1_crypto_alpha_target_basket_and_no_synthetic_fallback(tmp_path: Path, monkeypatch):
    """Q1: Persist explicit target_basket + model_version; NEVER write hardcoded bullish fallback prices when quotes fail."""
    from engine import qlab_crypto_alpha_engine as cae

    mem_db = tmp_path / "trading_memory.db"
    monkeypatch.setattr(cae, "DB_PATH", str(mem_db))

    mock_bridge = mock.MagicMock()
    mock_bridge.call_tool.side_effect = RuntimeError("mcp_offline")
    eng = cae.CryptoAlphaEngine(bridge=mock_bridge, device="cpu")
    expected_basket = ",".join(cae.HIGH_BETA_EQUITY)

    quotes_offline = eng.fetch_crypto_quotes()
    assert quotes_offline == {}

    res_miss = eng.compute_cross_market_alpha(quotes_offline, persist=True)
    assert res_miss["status"] == "missing_live_quotes"
    assert res_miss["persisted"] is False
    assert res_miss["is_synthetic"] is True
    with sqlite3.connect(str(mem_db)) as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM qlab_crypto_signals").fetchone()[0]
    assert cnt == 0

    fake_live = {
        "BTCUSD": {"mark": 71000.0, "open": 70000.0, "bid": 70990.0, "ask": 71010.0, "change_pct": 1.43, "spread_pct": 0.03},
        "ETHUSD": {"mark": 2600.0, "open": 2550.0, "bid": 2599.0, "ask": 2601.0, "change_pct": 1.96, "spread_pct": 0.08},
        "SOLUSD": {"mark": 180.0, "open": 175.0, "bid": 179.9, "ask": 180.1, "change_pct": 2.86, "spread_pct": 0.11},
    }
    res_ok = eng.compute_cross_market_alpha(fake_live, observed_as_of="2026-03-12T16:00:00+00:00", persist=True)
    assert res_ok["persisted"] is True
    assert res_ok["is_synthetic"] is False
    assert res_ok["target_basket"] == expected_basket

    with sqlite3.connect(str(mem_db)) as conn:
        conn.row_factory = sqlite3.Row
        row = dict(conn.execute("SELECT * FROM qlab_crypto_signals").fetchone())
    assert row["target_basket"] == expected_basket
    assert row["model_version"]
    assert row["producer_version"]
    assert row["is_synthetic"] == 0
    assert row["observed_as_of"] == "2026-03-12T16:00:00+00:00"


def test_q3_q4_lead_lag_provenance_and_no_sine_waves(tmp_path: Path, monkeypatch):
    """Q3/Q4: Persist issued_at, due_at, trigger_ts, producer_version, data_vintage, is_synthetic; no sine waves."""
    from engine import qlab_lead_lag_arbitrage as lla
    from engine import quant_analyzer as qa

    mem_db = tmp_path / "trading_memory.db"
    disc_db = tmp_path / "discovery.db"
    monkeypatch.setattr(lla, "DB_PATH", str(mem_db))

    with sqlite3.connect(str(mem_db)) as conn:
        conn.execute(
            "CREATE TABLE qlab_signals (symbol TEXT, current_price REAL, bates_expected_price REAL, compound_evidence_score REAL, neural_sde_regime TEXT)"
        )
        conn.commit()
    with sqlite3.connect(str(disc_db)) as conn:
        conn.execute("CREATE TABLE bars (symbol TEXT, as_of TEXT, close REAL, volume REAL)")
        conn.commit()

    eng = lla.LeadLagArbitrageEngine(device="cpu")
    eng.save_signals_to_db(
        lead_lag_res={
            "top_lead_lag_pairs": [
                {
                    "leader": "NVDA",
                    "follower": "AMD",
                    "cross_corr": 0.88,
                    "lag_periods": 2,
                }
            ]
        },
        ou_res=[],
        is_synthetic=False,
        data_vintage="2026-03-12T15:59:00+00:00",
        observed_as_of="2026-03-12T16:00:00+00:00",
        trigger_ts="2026-03-12T16:00:00+00:00",
    )
    with sqlite3.connect(str(mem_db)) as conn:
        conn.row_factory = sqlite3.Row
        row = dict(conn.execute("SELECT * FROM qlab_lead_lag_arbitrage").fetchone())
    assert row["issued_at"]
    assert row["due_at"]
    assert row["trigger_ts"] == "2026-03-12T16:00:00+00:00"
    assert row["producer_version"]
    assert row["data_vintage"] == "2026-03-12T15:59:00+00:00"
    assert row["is_synthetic"] == 0

    # Sparse historicals (<4 real symbols) MUST abort cleanly instead of synthesizing correlated sine waves!
    with sqlite3.connect(str(mem_db)) as conn:
        cnt_before = conn.execute("SELECT COUNT(*) FROM qlab_lead_lag_arbitrage").fetchone()[0]
    dummy_bridge = mock.MagicMock()
    dummy_bridge.call_tool.return_value = {"data": {"results": []}}
    with mock.patch.object(qa, "RobinhoodBridge", return_value=dummy_bridge):
        res = lla.run_arbitrage_analysis()
    assert isinstance(res, dict)
    assert res["status"] == "insufficient_real_data"
    assert res["is_synthetic"] is True
    with sqlite3.connect(str(mem_db)) as conn:
        cnt_after = conn.execute("SELECT COUNT(*) FROM qlab_lead_lag_arbitrage").fetchone()[0]
    assert cnt_after == cnt_before


def test_r10_advanced_physics_thresholds_nocuda_and_daemon_no_fabrication(tmp_path: Path, monkeypatch):
    """R10: RoughBergomi +-2% thresholds aligned, no-CUDA fallback has num_paths (no KeyError), daemon skips <5 bars."""
    from engine import qlab_advanced_physics as ap_mod
    from engine import qlab_gpu_engine as ge_mod
    import qlab_research_daemon as daemon

    mem_db = tmp_path / "trading_memory.db"
    monkeypatch.setattr(ge_mod, "DB_PATH", str(mem_db))
    monkeypatch.setattr(daemon, "DB_PATH", str(mem_db))
    monkeypatch.setattr(ap_mod, "HAS_CUDA", False)

    # 1) RoughBergomi no-CUDA fallback MUST include 'num_paths' and aligned +/-2.0% threshold labels
    rb = ap_mod.RoughBergomiSimulator(device=None)
    res_nc = rb.simulate(current_price=100.0)
    assert "num_paths" in res_nc
    assert res_nc["num_paths"] == 0
    assert res_nc["threshold_up_pct"] == pytest.approx(0.02)
    assert res_nc["threshold_down_pct"] == pytest.approx(-0.02)
    assert res_nc["is_synthetic"] == 1
    assert res_nc["producer_version"]

    # Source check: exact 1.020 / 0.980 thresholds (not mismatched 1.025 / 0.982!)
    rb_src = Path("engine/qlab_advanced_physics.py").read_text(encoding="utf-8")
    assert "1.025" not in rb_src
    assert "0.982" not in rb_src
    assert "1.020" in rb_src and "0.980" in rb_src

    # 2) QLabGPUEngine persists annualized_vol + provenance + is_synthetic without KeyError on no-CUDA fallback
    gpu_eng = ge_mod.QLabGPUEngine(device="cpu")
    gpu_eng.has_cuda = False
    if hasattr(gpu_eng, "rbergomi") and gpu_eng.rbergomi is not None:
        gpu_eng.rbergomi.has_cuda = False
        gpu_eng.rbergomi.device = None
    hist = [100.0 + 0.5 * math.sin(i * 0.4) + 0.2 * i for i in range(25)]
    sig = gpu_eng.evaluate_compound_signal(
        symbol="NVDA",
        current_price=hist[-1],
        price_history=hist,
        num_sim_paths=128,
        is_synthetic=False,
        observed_as_of="2026-03-12T16:00:00+00:00",
        persist=True,
    )
    # Under no-CUDA RoughBergomi fallback, engine honestly propagates is_synthetic=1 instead of claiming GPU simulation!
    assert sig["annualized_vol"] > 0.0
    assert sig["is_synthetic"] == 1
    with sqlite3.connect(str(mem_db)) as conn:
        conn.row_factory = sqlite3.Row
        row = dict(conn.execute("SELECT * FROM qlab_signals WHERE symbol = 'NVDA'").fetchone())
    assert row["annualized_vol"] > 0.0
    assert row["producer_version"]
    assert row["horizon_spec"]
    assert row["is_synthetic"] == 1
    assert row["observed_as_of"] == "2026-03-12T16:00:00+00:00"

    # 3) QLabResearchDaemon skips symbols with <5 bars (NEVER fabricates 5 fake prices!)
    d_obj = object.__new__(daemon.QLabResearchDaemon)
    d_obj.engine = gpu_eng
    test_sym = daemon.CORE_SYMBOLS[0]
    d_obj.bridge = mock.MagicMock()
    d_obj.bridge.call_tool.return_value = {
        "structuredContent": {"data": {"results": [{"quote": {"symbol": test_sym, "last_trade_price": "50.0"}}]}}
    }
    d_obj.fetch_historical_series_batch = lambda syms, **kw: {test_sym: [50.0, 49.5]}
    out_daemon = d_obj.execute_research_cycle()
    assert int(out_daemon.get("assets_simulated", 0)) == 0
    assert int(out_daemon.get("skipped_insufficient_history", 0)) >= 1


def test_r10_quant_worker_honest_surrogate_and_real_compute_time(tmp_path: Path):
    """QuantWorker records real measured compute_time_ms (not literal 15.0), real annualized_vol, and honest surrogate label."""
    from trading_control.ledger import Ledger
    from trading_control.quant_worker import QuantWorker

    db_dir = tmp_path / "database"
    db_dir.mkdir(parents=True, exist_ok=True)
    ctrl_db = db_dir / "control.db"
    mem_db = db_dir / "trading_memory.db"
    ledger = Ledger(ctrl_db)

    class _MemStore:
        def __init__(self):
            self._d: Dict[str, Any] = {}

        def get(self, k, default=None):
            return self._d.get(k, default)

        def set(self, k, v):
            self._d[k] = v

    w = object.__new__(QuantWorker)
    w.root = tmp_path
    w.ledger = ledger
    w.store = _MemStore()
    w.torch = None
    w.device = "cpu"
    w.num_paths = 64
    w.cfg = {"quant_worker": {"symbols": ["NVDA"], "auto_recalibration_enabled": False}}

    hist = [
        {"as_of": f"2026-02-{i + 1:02d}T21:00:00Z", "close": 100.0 + i * 0.8 + (1.2 if i % 2 else -0.5), "volume": 100000}
        for i in range(28)
    ]
    closes = [b["close"] for b in hist]
    dated_rets = {
        "NVDA": {
            hist[i]["as_of"][:10]: math.log(closes[i] / closes[i - 1])
            for i in range(1, len(hist))
        }
    }
    simulated = [
        {
            "symbol": "NVDA",
            "spot": closes[-1],
            "expected_return_pct": 1.2,
            "prob_profit": 0.58,
            "var_95_pct": -3.1,
            "cvar_95_pct": -4.2,
            "vpin_toxicity": 0.22,
            "vol_of_vol": 0.30,
            "annualized_vol": 0.44,
            "hurst_exponent": 0.55,
            "levy_alpha": 1.78,
            "ising_susceptibility": 3.2,
            "ising_regime": "DISORDERED_INDEPENDENT",
            "ising_order_parameter": 0.20,
            "rbergomi_up_prob": 0.45,
            "rbergomi_down_prob": 0.30,
            "compute_time_ms": 2.345,
            "observed_as_of": hist[-1]["as_of"],
        }
    ]
    w._sync_qlab_memory_tables(
        histories={"NVDA": hist},
        dated_returns=dated_rets,
        simulated=simulated,
        account={"positions": {}, "equity": 25000.0},
    )

    with sqlite3.connect(str(mem_db)) as conn:
        conn.row_factory = sqlite3.Row
        sig_row = dict(conn.execute("SELECT * FROM qlab_signals WHERE symbol = 'NVDA'").fetchone())
        sur_row = dict(conn.execute("SELECT * FROM qlab_deep_surrogates WHERE symbol = 'NVDA'").fetchone())

    assert sig_row["compute_time_ms"] > 0.0
    assert sig_row["compute_time_ms"] != 15.0
    # Empirical annualized return volatility computed from real bar history (~0.246), distinct from vol_of_vol!
    assert 0.15 < sig_row["annualized_vol"] < 0.40
    assert sig_row["annualized_vol"] != pytest.approx(sig_row["vol_of_vol"], abs=1e-4)
    assert sig_row["is_synthetic"] == 0
    assert sig_row["horizon_spec"]
    assert sig_row["observed_as_of"] == hist[-1]["as_of"]
    assert sur_row["producer_version"] == "analytical_bsm_surrogate"
    assert sur_row["horizon_spec"]
    assert "analytical_bsm_surrogate" in sur_row["horizon_spec"]
    assert "1h_+1.5pct_gaussian" in sig_row["horizon_spec"]
    assert sur_row["is_synthetic"] == 0


# =============================================================================
# 5. C09 — Wire Quant Ising Systemic Veto to control.db & RiskManager
# =============================================================================


def test_c09_quant_worker_ising_systemic_veto_set_and_clear(tmp_path: Path):
    """Ising critical avalanche writes authoritative systemic_veto into control.db (blocking RiskManager) and clears when normal."""
    from trading_control.ledger import Ledger
    from trading_control.quant_worker import QuantWorker
    from trading_control.risk import RiskManager
    from trading_control.types import OrderIntent

    ctrl_db = tmp_path / "control.db"
    ledger = Ledger(ctrl_db)

    w = object.__new__(QuantWorker)
    w.root = tmp_path
    w.ledger = ledger
    w.cfg = {"quant_worker": {"ising_veto_ttl_seconds": 900}}

    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    w._update_ising_systemic_veto(
        ising_regime="CRITICAL_AVALANCHE",
        ising_chi=18.5,
        order_parameter=0.92,
        observed_at=now_iso,
    )
    veto = ledger.get("systemic_veto")
    assert isinstance(veto, dict)
    assert veto["active"] is True
    assert veto["producer"] == "quant_worker_ising"
    assert veto["regime"] == "CRITICAL_AVALANCHE"
    assert veto["order_parameter"] == pytest.approx(0.92)
    assert veto["expires_at"] > now_iso

    # Verify RiskManager actually enforces the systemic veto written by QuantWorker!
    rm_cfg = {
        "account_number": "TEST_ACCT",
        "mode": "live",
        "quote_max_age_seconds": 300,
        "account_max_age_seconds": 300,
        "max_open_positions": 10,
        "max_order_notional": 10000.0,
        "max_daily_loss_pct": 0.10,
        "max_symbol_exposure_pct": 0.50,
    }
    rm = RiskManager(rm_cfg, ledger)
    intent = OrderIntent(
        ref_id="ref_c09",
        account_number="TEST_ACCT",
        asset="equity",
        symbol="NVDA",
        side="buy",
        quantity=5.0,
        limit_price=100.0,
        effect="open",
        strategy_id="test_strat",
        model_version="v1",
        planned_loss=25.0,
        maximum_loss=50.0,
        stop_price=95.0,
        quote={
            "symbol": "NVDA",
            "source": "robinhood",
            "synthetic": False,
            "bid": 99.95,
            "ask": 100.05,
            "last": 100.0,
            "price": 100.0,
            "timestamp": now_iso,
            "observed_at": now_iso,
            "received_at": now_iso,
            "as_of": now_iso,
            "live": True,
            "fresh": True,
        },
    )
    account = {
        "account_number": "TEST_ACCT",
        "complete": True,
        "exposure_complete": True,
        "observed_at": now_iso,
        "equity": 25000.0,
        "buying_power": 25000.0,
        "cash": 25000.0,
        "positions": {},
        "option_positions": {},
        "orders": [],
        "day_pnl": 0.0,
    }
    res_blocked = rm.evaluate(intent, account, now=now_dt)
    assert res_blocked.allowed is False
    assert res_blocked.binding_constraint == "systemic_veto"
    assert "Systemic quant veto" in res_blocked.reason

    # Regime normalizes -> clears systemic_veto!
    w._update_ising_systemic_veto(
        ising_regime="DISORDERED_INDEPENDENT",
        ising_chi=2.1,
        order_parameter=0.18,
        observed_at=datetime.now(timezone.utc).isoformat(),
    )
    assert ledger.get("systemic_veto") is None
    res_after = rm.evaluate(intent, account, now=now_dt)
    assert res_after.binding_constraint != "systemic_veto"


# =============================================================================
# 6. R4 / R2 — Canonical Dataset Digest & Locked OOS Comparison
# =============================================================================


def test_r4_canonical_dataset_digest_detects_feature_and_ohlcv_changes():
    """R4: Digest hashes full canonical rows (features, OHLCV, label maturity, schema & code hash), not just (symbol, as_of, ret)."""
    from trading_control.quant_worker import compute_canonical_dataset_digest

    row_a = {
        "symbol": "NVDA",
        "as_of": "2026-03-01",
        "net_return": 0.032500,
        "label_maturity": "2026-03-15",
        "open": 100.0,
        "high": 105.0,
        "low": 99.0,
        "close": 104.0,
        "volume": 5000000,
        "features": {"mom_10d": 0.12, "vol_20d": 0.35},
    }
    row_b_diff_high = {**row_a, "high": 108.5}  # same (symbol, as_of, net_return)!
    row_c_diff_feat = {**row_a, "features": {"mom_10d": 0.25, "vol_20d": 0.35}}
    row_d_diff_mat = {**row_a, "label_maturity": "2026-03-16"}

    h_a = compute_canonical_dataset_digest([row_a], feature_schema="v2", code_hash="code1")
    h_b = compute_canonical_dataset_digest([row_b_diff_high], feature_schema="v2", code_hash="code1")
    h_c = compute_canonical_dataset_digest([row_c_diff_feat], feature_schema="v2", code_hash="code1")
    h_d = compute_canonical_dataset_digest([row_d_diff_mat], feature_schema="v2", code_hash="code1")
    h_schema = compute_canonical_dataset_digest([row_a], feature_schema="v3", code_hash="code1")
    h_code = compute_canonical_dataset_digest([row_a], feature_schema="v2", code_hash="code2")

    assert len({h_a, h_b, h_c, h_d, h_schema, h_code}) == 6


def test_r2_nonlinear_meta_uses_locked_oos_and_separates_cpcv_from_forward(tmp_path: Path):
    """R2: _maybe_train_gpu_nonlinear_10d_meta compares challenger vs incumbent on locked identical OOS & separates CPCV from forward OOS."""
    from trading_control.ledger import Ledger
    from trading_control.quant_worker import QuantWorker

    res_dir = tmp_path / "database" / "research"
    res_dir.mkdir(parents=True, exist_ok=True)
    ctrl_db = tmp_path / "database" / "control.db"
    ledger = Ledger(ctrl_db)

    ledger.set(
        "multifactor_10d_model",
        {
            "version": "inc_v1",
            "kind": "orthogonal_ridge_logistic_10d",
            "cpcv_brier": 0.05,  # stale/fake uncomparable label!
            "weights": [0.01] * 10,
        },
    )

    base_d = datetime(2025, 1, 2, tzinfo=timezone.utc)
    fake_rows = [
        {
            "symbol": f"S{i % 6}",
            "as_of": (base_d + timedelta(days=i)).strftime("%Y-%m-%d"),
            "net_return": 0.03 if i % 2 == 0 else -0.02,
            "features": {"f1": float(i % 5), "f2": 0.1 * (i % 3)},
        }
        for i in range(320)
    ]
    (res_dir / "multifactor_10d_dataset.json").write_text(json.dumps(fake_rows), encoding="utf-8")

    class _MemStore:
        def __init__(self):
            self._d: Dict[str, Any] = {}

        def get(self, k, default=None):
            return self._d.get(k, default)

        def set(self, k, v):
            self._d[k] = v

    w = object.__new__(QuantWorker)
    w.root = tmp_path
    w.ledger = ledger
    w.store = _MemStore()
    w.torch = None
    w.device = "cpu"
    w.cfg = {"quant_worker": {"nonlinear_10d_meta_enabled": True}}

    fake_cand = {
        "version": "nl_v2",
        "kind": "gpu_nonlinear_mlp_10d",
        "backend": "cpu",
        "scale": [1.0] * 10,
        "fit_samples": 260,
        "calibration_samples": 60,
        "train_end": "2025-11-18",
    }
    fake_cpcv_rep = {
        "model": fake_cand,
        "cpcv_brier": 0.210,
        "cpcv_unique_rows": 320,
        "cpcv_scored_predictions": 1280,  # 4x pooled!
        "cpcv_top_decile_net_return": 0.025,
        "linear_cpcv_brier": 0.235,
        "forward_oos_brier": 0.215,
        "forward_oos_signals": 64,
        "forward_oos_unique_rows": 64,
        "forward_oos_mean_net_return": 0.018,
        "forward_oos_top_decile_mean": 0.022,
        "linear_forward_oos_brier": 0.238,
        "incumbent_locked_comparison": {
            "protocol": "locked_identical_oos",
            "locked_identical_oos": True,
            "comparison_sample_count": 64,
            "challenger_brier": 0.215,
            "incumbent_brier": 0.245,
        },
        "oos_samples": 1280,
        "n_folds_evaluated": 15,
        "aborted_by_stop_flag": False,
    }

    with mock.patch("trading_control.research.evaluate_cpcv_nonlinear", autospec=True, return_value=fake_cpcv_rep) as m_eval:
        out = w._maybe_train_gpu_nonlinear_10d_meta(force=True)

    assert m_eval.called
    assert m_eval.call_args.kwargs.get("incumbent_model") is not None
    assert out["promoted"] is True
    st = out.get("status") if isinstance(out.get("status"), dict) else out
    assert st["comparison_protocol"] == "locked_identical_oos"
    assert st["challenger_cmp_brier"] == pytest.approx(0.215)
    assert st["active_brier"] == pytest.approx(0.245)  # Locked eval, NOT fake 0.05!
    saved = ledger.get("multifactor_10d_model")
    assert saved["walk_forward_signals"] == 64
    assert saved["walk_forward_brier"] == pytest.approx(0.215)
    assert saved["cpcv_scored_predictions"] == 1280
    assert saved["cpcv_brier"] == pytest.approx(0.210)


# =============================================================================
# 7. R3 & R7 — Weekend Historical Regression & Options Mechanics Replay
# =============================================================================


def test_r3_late_article_earns_zero_of_earlier_jump_and_dedup_and_no_retroactive_trust(tmp_path: Path):
    """R3: Late-received article earns 0% of earlier jump; keyword+LLM deduplicate to 1 vote; no retroactive trust."""
    from engine.weekend_historical_regression import (
        WeekendHistoricalRegressionEngine,
        deduplicate_catalysts_by_article,
    )

    disc_db = tmp_path / "discovery.db"
    sed_db = tmp_path / "sediment_ledger.db"
    tm_db = tmp_path / "trading_memory.db"

    with sqlite3.connect(str(disc_db)) as conn:
        conn.executescript(
            """
            CREATE TABLE articles (
                id TEXT PRIMARY KEY,
                source TEXT,
                title TEXT,
                body TEXT,
                url TEXT,
                published_at TEXT,
                received_at TEXT,
                symbols TEXT
            );
            CREATE TABLE catalysts (
                id TEXT PRIMARY KEY,
                symbol TEXT,
                kind TEXT,
                direction REAL,
                score REAL,
                payload TEXT,
                observed_at TEXT,
                expires_at TEXT
            );
            CREATE TABLE bars (
                symbol TEXT,
                as_of TEXT,
                close REAL,
                volume REAL
            );
            """
        )
        conn.execute(
            "INSERT INTO articles VALUES ('art_jump', 'reuters.com', 'Big beat', 'body', 'https://reuters.com/1', "
            "'2026-03-10T14:00:00Z', '2026-03-10T16:00:00Z', '[\"NVDA\"]')"
        )
        conn.execute(
            "INSERT INTO catalysts VALUES ('news:art_jump:NVDA', 'NVDA', 'earnings_beat', 1.0, 0.70, ?, '2026-03-10T14:00:00Z', '2026-03-12T14:00:00Z')",
            (json.dumps({"source_domain": "reuters.com", "article_id": "art_jump", "published_at": "2026-03-10T14:00:00Z"}),),
        )
        conn.execute(
            "INSERT INTO catalysts VALUES ('llm:art_jump:NVDA', 'NVDA', 'llm_earnings', 1.0, 0.72, ?, '2026-03-10T14:00:00Z', '2026-03-12T14:00:00Z')",
            (
                json.dumps(
                    {
                        "source_domain": "reuters.com",
                        "article_id": "art_jump",
                        "producer_kind": "llm",
                        "published_at": "2026-03-10T14:00:00Z",
                        "extracted_at": "2026-03-10T16:30:00Z",
                    }
                ),
            ),
        )
        for ts, px in (
            ("2026-03-10T14:00:00Z", 100.0),
            ("2026-03-10T15:00:00Z", 110.0),
            ("2026-03-10T16:00:00Z", 110.0),
            ("2026-03-10T16:30:00Z", 110.0),
            ("2026-03-10T17:00:00Z", 110.0),
            ("2026-03-10T18:00:00Z", 110.0),
            ("2026-03-14T18:00:00Z", 110.0),
        ):
            conn.execute("INSERT INTO bars VALUES ('NVDA', ?, ?, 100000)", (ts, px))
        conn.commit()

    with sqlite3.connect(str(sed_db)) as conn:
        conn.execute("CREATE TABLE source_trust_registry (source_domain TEXT PRIMARY KEY, calibrated_weight REAL)")
        conn.execute("INSERT INTO source_trust_registry VALUES ('reuters.com', 1.85)")
        conn.commit()

    eng = WeekendHistoricalRegressionEngine(trading_memory_db=tm_db, discovery_db=disc_db, sediment_db=sed_db)
    cats = eng.load_catalysts(min_score=0.50, apply_trust_weights=True)

    assert len(cats) == 1
    c = cats[0]
    assert c["id"] == "llm:art_jump:NVDA"
    assert c["usable_at"].startswith("2026-03-10T16:30:00")
    assert c["effective_score"] == pytest.approx(0.72)
    assert c.get("trust_weight_retroactive_skipped") is True

    trade = eng.simulate_trade_for_catalyst(c, min_catalyst_score=0.50)
    assert trade is not None
    assert trade.entry_price >= 110.0
    assert trade.return_pct <= 0.0

    dedup = deduplicate_catalysts_by_article(
        [
            {"id": "news:a1:AAPL", "symbol": "AAPL", "score": 0.8, "observed_at": "2026-03-10T14:00:00Z"},
            {"id": "llm:a1:AAPL", "symbol": "AAPL", "score": 0.75, "observed_at": "2026-03-10T15:00:00Z"},
            {"id": "news:a2:AAPL", "symbol": "AAPL", "score": 0.7, "observed_at": "2026-03-10T16:00:00Z"},
        ]
    )
    assert len(dedup) == 2
    assert {d["id"] for d in dedup} == {"llm:a1:AAPL", "news:a2:AAPL"}


def test_r7_grid_search_untouched_outer_oos_and_15_to_19_reject(tmp_path: Path):
    """R7: Mutating final 30% outer OOS block leaves selected parameters bit-identical; 15-19 catalysts reject promotion."""
    from engine.weekend_historical_regression import (
        WeekendHistoricalRegressionEngine,
        load_calibrated_regression_parameters,
    )

    tm_db = tmp_path / "trading_memory.db"
    disc_db = tmp_path / "discovery.db"
    eng = WeekendHistoricalRegressionEngine(trading_memory_db=tm_db, discovery_db=disc_db)

    def _make_cats(n: int, outer_gain_pct: float) -> List[Dict[str, Any]]:
        out = []
        base_dt = datetime(2026, 1, 5, 14, 0, 0, tzinfo=timezone.utc)
        outer_start = int(n * 0.70)
        for i in range(n):
            t0 = base_dt + timedelta(days=i)
            if i < outer_start:
                p1, p2, p3 = 104.5, 101.0, 101.5
            else:
                p1 = 100.0 * (1.0 + outer_gain_pct / 100.0)
                p2 = p1 * 0.99
                p3 = p1
            out.append(
                {
                    "id": f"cat_{i}",
                    "symbol": f"SYM{i % 5}",
                    "direction": 1.0,
                    "score": 0.85,
                    "effective_score": 0.85,
                    "observed_at": t0.isoformat(),
                    "usable_at": t0.isoformat(),
                    "_forward_bars": [
                        {"as_of": t0.isoformat(), "close": 100.0},
                        {"as_of": (t0 + timedelta(hours=2)).isoformat(), "close": p1},
                        {"as_of": (t0 + timedelta(hours=4)).isoformat(), "close": p2},
                        {"as_of": (t0 + timedelta(hours=6)).isoformat(), "close": p3},
                    ],
                }
            )
        return out

    grid = {
        "rapid_tp_pct": [3.0, 4.0, 8.0],
        "post_spike_dip_exit_pct": [1.5, 2.5],
        "stop_loss_pct": [3.0, 6.0],
        "min_catalyst_score": [0.70, 0.80],
    }

    p_pos, _ = eng.run_grid_search(catalysts=_make_cats(24, outer_gain_pct=+15.0), param_grid=grid)
    p_neg, _ = eng.run_grid_search(catalysts=_make_cats(24, outer_gain_pct=-12.0), param_grid=grid)

    assert (p_pos.rapid_tp_pct, p_pos.post_spike_dip_exit_pct, p_pos.stop_loss_pct, p_pos.min_catalyst_score) == (
        p_neg.rapid_tp_pct,
        p_neg.post_spike_dip_exit_pct,
        p_neg.stop_loss_pct,
        p_neg.min_catalyst_score,
    )
    meta_pos = json.loads(p_pos.metadata_json)
    meta_neg = json.loads(p_neg.metadata_json)
    assert meta_pos["outer_oos_untouched"] is True
    assert meta_pos["outer_oos_available"] is True
    assert meta_pos["oos_sample_count"] == 8
    assert meta_pos["oos_profit_factor"] > 1.5
    assert meta_neg["oos_profit_factor"] < 0.5

    cats_17 = _make_cats(17, outer_gain_pct=+10.0)
    with mock.patch.object(eng, "load_catalysts", return_value=cats_17):
        res_17 = eng.run_regression_cycle(param_grid=grid, enforce_gates=True, min_dsr=0.0)
    meta_17 = json.loads(res_17.metadata_json)
    assert meta_17["walk_forward_enabled"] is False
    assert meta_17["outer_oos_available"] is False
    assert meta_17["oos_profit_factor"] is None
    assert meta_17["rejected_negative_fit"] is True
    assert meta_17["rejected_no_outer_oos"] is True
    loaded = load_calibrated_regression_parameters(tm_db)
    assert loaded["is_default"] is True


def test_r7_option_mechanics_replay_excludes_after_close_news_and_rejects_zero_real_anchors(tmp_path: Path):
    """R7: Excludes same-UTC-date after-close news; separates synthetic vs real metrics; 0 real anchors + PF=5.0 REJECTS warm-start."""
    from engine.weekend_historical_regression import (
        evaluate_bandit_warm_start_gate,
        run_gpu_option_mechanics_replay,
    )

    disc_db = tmp_path / "discovery.db"
    tm_db = tmp_path / "trading_memory.db"

    with sqlite3.connect(str(disc_db)) as conn:
        conn.executescript(
            """
            CREATE TABLE bars (symbol TEXT, as_of TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL);
            CREATE TABLE catalysts (id TEXT PRIMARY KEY, symbol TEXT, kind TEXT, direction REAL, score REAL, payload TEXT, observed_at TEXT, expires_at TEXT);
            """
        )
        d = datetime(2026, 1, 5, 0, 0, 0, tzinfo=timezone.utc)
        dates: List[str] = []
        while len(dates) < 40:
            if d.weekday() < 5:
                dates.append(d.strftime("%Y-%m-%d"))
            d += timedelta(days=1)
        for i, ds in enumerate(dates):
            spy_px = 500.0 * (1.003 ** i)
            nvda_px = 100.0 * (1.006 ** i)
            conn.execute("INSERT INTO bars VALUES ('SPY', ?, ?, ?, ?, ?, 1000000)", (ds, spy_px, spy_px * 1.005, spy_px * 0.995, spy_px))
            conn.execute("INSERT INTO bars VALUES ('NVDA', ?, ?, ?, ?, ?, 2000000)", (ds, nvda_px, nvda_px * 1.01, nvda_px * 0.99, nvda_px))
            dt_obj = datetime.fromisoformat(ds)
            if dt_obj.weekday() == 4:
                conn.execute(
                    "INSERT INTO catalysts VALUES (?, 'NVDA', 'earnings', 1.0, 0.95, '{}', ?, ?)",
                    (f"news:afterclose_{ds}:NVDA", f"{ds}T23:30:00Z", f"{ds}T23:59:00Z"),
                )
        conn.commit()

    with sqlite3.connect(str(tm_db)) as conn:
        conn.execute("CREATE TABLE option_sim_anchors (id INTEGER PRIMARY KEY, symbol TEXT, status TEXT)")
        conn.commit()

    rep = run_gpu_option_mechanics_replay(discovery_db=disc_db, trading_memory_db=tm_db, device="cpu")
    assert rep["causal_catalyst_alignment"] == "usable_at<=entry_decision_ts"
    assert rep["synthetic_causal_catalyst_hits"] == 0
    assert rep["synthetic_count"] > 0
    assert rep["real_count"] == 0
    assert rep["real_pf"] == 0.0
    assert rep["real_dsr"] == 0.0
    assert "synthetic_pf" in rep and "synthetic_dsr" in rep
    assert rep["warm_start_eligible"] is False
    assert "insufficient_real_anchors" in rep["warm_start_rejection_reason"]

    ok_zero, reason_zero = evaluate_bandit_warm_start_gate(
        {
            "real_count": 0,
            "real_pf": 0.0,
            "real_dsr": 0.0,
            "real_sharpe": 0.0,
            "synthetic_count": 300,
            "synthetic_pf": 5.0,
            "synthetic_dsr": 0.99,
            "overall_profit_factor": 5.0,
            "overall_dsr": 0.99,
            "overall_sharpe": 4.5,
        },
        min_real_anchors=15,
    )
    assert ok_zero is False
    assert "insufficient_real_anchors:0<15" in reason_zero

    ok_real, reason_real = evaluate_bandit_warm_start_gate(
        {
            "real_count": 20,
            "real_pf": 1.65,
            "real_dsr": 0.85,
            "real_sharpe": 1.40,
            "synthetic_count": 0,
            "synthetic_pf": 0.0,
            "synthetic_dsr": 0.0,
        },
        min_real_anchors=15,
    )
    assert ok_real is True
    assert reason_real == "approved"


# =============================================================================
# 8. Pandas Deprecation Warnings
# =============================================================================


def test_zero_pandas_deprecation_warnings_in_quant_worker_offhours_check():
    """QuantWorker._is_offhours_downtime() emits ZERO Pandas4Warning / DeprecationWarning / FutureWarning."""
    from trading_control.quant_worker import QuantWorker

    w = object.__new__(QuantWorker)
    w.cfg = {}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = w._is_offhours_downtime()

    bad = [
        f"{type(x.message).__name__}: {x.message}"
        for x in caught
        if "pandas" in type(x.message).__name__.lower()
        or "Series.values" in str(x.message)
        or "DatetimeIndex.values" in str(x.message)
    ]
    assert bad == [], f"Unexpected Pandas deprecation warnings: {bad}"


def test_quant_worker_qlab_reload_workspace_isolation(tmp_path: Path):
    """QuantWorker(tmp_root)._sync_qlab_memory_tables scopes qpo_mod/dch_mod DB_PATH & LOG_PATH strictly to self.root."""
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch not installed in this venv")

    from trading_control.ledger import Ledger
    from trading_control.quant_worker import QuantWorker

    db_dir = tmp_path / "database"
    db_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)
    ctrl_db = db_dir / "control.db"
    mem_db = db_dir / "trading_memory.db"
    ledger = Ledger(ctrl_db)

    class _MemStore:
        def __init__(self):
            self._d: Dict[str, Any] = {}

        def get(self, k, default=None):
            return self._d.get(k, default)

        def set(self, k, v):
            self._d[k] = v

    w = object.__new__(QuantWorker)
    w.root = tmp_path
    w.ledger = ledger
    w.store = _MemStore()
    w.torch = torch
    w.device = "cpu"
    w.num_paths = 64
    w.cfg = {"quant_worker": {"symbols": ["AAPL", "AMZN", "NVDA"], "auto_recalibration_enabled": False}}

    syms = ["AAPL", "AMZN", "NVDA"]
    histories: Dict[str, List[Dict[str, Any]]] = {}
    dated_rets: Dict[str, Dict[str, float]] = {}
    simulated: List[Dict[str, Any]] = []
    for s_idx, sym in enumerate(syms):
        hist = [
            {
                "as_of": f"2026-02-{i + 1:02d}T21:00:00Z",
                "close": 100.0 + (s_idx + 1) * 10.0 + i * 0.5 + (0.9 if (i + s_idx) % 2 else -0.4),
                "volume": 100000,
            }
            for i in range(25)
        ]
        histories[sym] = hist
        closes = [b["close"] for b in hist]
        dated_rets[sym] = {
            hist[i]["as_of"][:10]: math.log(closes[i] / closes[i - 1])
            for i in range(1, len(hist))
        }
        simulated.append(
            {
                "symbol": sym,
                "spot": closes[-1],
                "mean_return": 0.02,
                "expected_return_pct": 1.2,
                "prob_profit": 0.58,
                "var_95_pct": -3.0,
                "cvar_95_pct": -4.0,
                "vpin_toxicity": 0.2,
                "vol_of_vol": 0.3,
                "annualized_vol": 0.35,
                "hurst_exponent": 0.55,
                "levy_alpha": 1.8,
                "ising_susceptibility": 2.0,
                "ising_regime": "DISORDERED_INDEPENDENT",
                "ising_order_parameter": 0.15,
                "rbergomi_up_prob": 0.4,
                "rbergomi_down_prob": 0.3,
                "compute_time_ms": 1.5,
                "observed_as_of": hist[-1]["as_of"],
            }
        )

    live_mem = Path(__file__).resolve().parent.parent / "database" / "trading_memory.db"
    live_stat_before = (live_mem.stat().st_mtime_ns, live_mem.stat().st_size) if live_mem.exists() else None

    w._sync_qlab_memory_tables(
        histories=histories,
        dated_returns=dated_rets,
        simulated=simulated,
        account={
            "positions": {
                "AAPL": {"quantity": 5.0, "average_buy_price": 105.0, "price": 120.0, "market_value": 600.0},
            },
            "equity": 25000.0,
        },
    )

    # 1. Isolated tmp_path DB received BOTH QTPO and Harvester outputs
    with sqlite3.connect(str(mem_db)) as conn:
        qpo_rows = conn.execute("SELECT DISTINCT run_id FROM qlab_portfolio_optimization").fetchall()
        cnt_qpo = conn.execute("SELECT COUNT(*) FROM qlab_portfolio_optimization").fetchone()[0]
        cnt_harv = conn.execute("SELECT COUNT(*) FROM qlab_harvest_signals").fetchone()[0]
    assert cnt_qpo >= 3
    assert cnt_harv >= 1
    tmp_run_ids = [r[0] for r in qpo_rows if r and r[0]]
    assert tmp_run_ids

    # 2. Live production trading_memory.db received ZERO leaked test rows (concurrency-safe even while live workers run!)
    if live_mem.exists():
        with sqlite3.connect(f"file:{live_mem}?mode=ro", uri=True) as lconn:
            ph = ",".join("?" for _ in tmp_run_ids)
            leaked_by_run = lconn.execute(
                f"SELECT COUNT(*) FROM qlab_portfolio_optimization WHERE run_id IN ({ph})",
                tmp_run_ids,
            ).fetchone()[0]
            leaked_by_obs = lconn.execute(
                "SELECT COUNT(*) FROM qlab_portfolio_optimization WHERE observed_as_of = ?",
                ("2026-02-25T21:00:00Z",),
            ).fetchone()[0]
        assert leaked_by_run == 0
        assert leaked_by_obs == 0

