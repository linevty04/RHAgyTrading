"""Comprehensive regression tests for the 3rd-Party QC Logic Code Review findings
owned by the `options-gpu` workstream:

1. GPU Batched Kernel Trailing-Stop Gap Counted as Win (`gpu_options_pricer.py`, `options_worker.py`)
2. COS Low-Vol-of-Vol Deterministic Integrated Variance Bug (`gpu_options_pricer.py`)
3. R9 Explicit CVaR Units & Elimination of `> 1.5` Magnitude Heuristic (`gpu_options_pricer.py`, `options_worker.py`)
4. Options Expiration Clock Early Closes (`options_worker.py`, `gpu_options_pricer.py`)
5. D1 GPU Drift Path Respecting LLM Dossier Promotion, Uncertainty, Expiry & Enable Flag (`downtime_llm.py`, `options_worker.py`)
6. D2 Opening-Session Playbook Guard & Separate Modeled vs Observed Quotes (`downtime_playbook.py`)
7. D3 Earnings IV Crush Surface Alignment & Sample/Uncertainty Metadata (`downtime_regime_and_iv.py`, `options_worker.py`)
8. D4 HMM Regime Model Final Input Session Freshness (`downtime_regime_and_iv.py`)
9. C06 / Anchor Clocks / Held-Option Liquidatable vs Marked P&L / PFE Runner Floor / R8 / R12 / Docstring
   (`option_sim_tracker.py`, `equity_sim_tracker.py`, `options_worker.py`)
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "Options_Trading_Campaign") not in sys.path:
    sys.path.insert(0, str(ROOT / "Options_Trading_Campaign"))

from Options_Trading_Campaign.gpu_options_pricer import GPUOptionsPricer, HAS_TORCH
from trading_control.downtime_llm import is_dossier_eligible_for_drift, synthesize_symbol_dossiers
from trading_control.downtime_playbook import (
    assemble_opening_gap_playbook,
    evaluate_opening_gap_playbook_eligibility,
    interpolate_opening_gap_playbook,
)
from trading_control.downtime_regime_and_iv import (
    compute_earnings_iv_crush_surface,
    fit_hmm_regime_transitions,
    get_expected_latest_settled_nyse_session,
    validate_hmm_freshness,
)
from trading_control.equity_sim_tracker import (
    _pure_rth_hours_elapsed,
    close_equity_anchor,
    compute_posterior_equity_drift,
    ensure_equity_sim_tables,
    evaluate_held_equity_sim_vs_reality,
    get_open_anchor_for_equity,
    record_pretrade_equity_anchor,
    update_equity_anchor_clocks,
)
from trading_control.option_sim_tracker import (
    allocate_option_lots_fifo,
    backfill_option_sim_anchors,
    close_option_anchor,
    compute_armed_trailing_stop_floor,
    compute_conformal_ev_and_cvar_bounds,
    compute_posterior_option_drift,
    effective_trading_hours_elapsed,
    ensure_option_sim_tables,
    evaluate_held_option_sim_vs_reality,
    fit_option_sim_calibrator,
    get_anchor_exposure_start_ts,
    get_open_anchor_for_contract,
    persist_held_option_evaluation,
    record_pretrade_option_anchor,
    regular_trading_hours_elapsed,
    update_option_anchor_clocks,
)
from trading_control.options_worker import (
    compute_intraday_dte_years,
    compute_llm_dossier_drift_adjustment,
    eval_option_eligibility,
    evaluate_earnings_iv_crush_veto,
    resolve_cvar_outlay_fraction,
)

NY_TZ = ZoneInfo("America/New_York")


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bs_price_from_integrated_var(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    V_int: float,
    option_type: str = "call",
) -> float:
    std = math.sqrt(max(1e-18, V_int))
    d1 = (math.log(S / K) + (r - q) * T + 0.5 * V_int) / std
    d2 = d1 - std
    df_r = math.exp(-r * T)
    df_q = math.exp(-q * T)
    if option_type.lower() == "call":
        return S * df_q * _norm_cdf(d1) - K * df_r * _norm_cdf(d2)
    return K * df_r * _norm_cdf(-d2) - S * df_q * _norm_cdf(-d1)


# ===========================================================================
# 1. GPU Batched Kernel Trailing-Stop Gap Counted as Win
# ===========================================================================


class TestTrailingStopGapSemantics:
    def test_armed_trailing_floor_gapping_to_loss_is_never_counted_as_win(self):
        """Exact QC review replay: +15% arms +4% trailing floor, then gaps to -20% before TP.
        MUST yield 0% profitable outcomes (pop=0), 100% losing stop, 100% trail armed, negative EV.
        """
        n_paths = 128
        # Step 0: +15% (running_peak becomes 0.15 after step 0)
        # Step 1: +15% (arms +4% floor since running_peak >= 0.15, no stop triggered)
        # Step 2: -20% (gaps cleanly through +4% trailing floor to -20% executed return!)
        # Step 3..5: stays -20% (never reaches +30% TP)
        traj = np.array(
            [
                np.full(n_paths, 0.15, dtype=np.float32),
                np.full(n_paths, 0.15, dtype=np.float32),
                np.full(n_paths, -0.20, dtype=np.float32),
                np.full(n_paths, -0.20, dtype=np.float32),
                np.full(n_paths, -0.20, dtype=np.float32),
                np.full(n_paths, -0.20, dtype=np.float32),
            ],
            dtype=np.float32,
        )
        res = GPUOptionsPricer.evaluate_trailing_stop_paths(
            traj,
            entry_price=2.00,
            dte_years=14.0 / 365.0,
            risk_free_rate=0.045,
            tp_pct=0.30,
            sl_pct=0.25,
        )
        assert res["pop"] == 0.0
        assert res["phys_pop"] == 0.0
        assert res["win_rate"] == 0.0
        assert res["first_passage_tp_pop"] == 0.0
        assert res["trail_armed_rate"] == 1.0
        assert res["stop_triggered_rate"] == 1.0
        assert res["losing_stop_rate"] == 1.0
        assert res["stop_out_prob"] == 1.0
        assert res["pathwise_ev"] < 0.0
        # Entry $2.00 -> outlay $200, -20% executed return -> ~$40 loss
        assert res["pathwise_ev"] <= -39.0
        assert res["pathwise_cvar99_usd"] == pytest.approx(40.0, abs=0.5)
        assert res["pathwise_cvar99_outlay_frac"] == pytest.approx(0.20, abs=1e-4)
        assert res["cvar_unit"] == "usd_per_contract"

    def test_profitable_trailing_stop_exit_is_win_and_not_losing_stop(self):
        """When contract arms +4% floor at +15% and exits at +3% (still strictly positive net return),
        pop MUST be 1.0, stop_triggered_rate=1.0, losing_stop_rate=0.0, positive EV.
        """
        n_paths = 64
        traj = np.array(
            [
                np.full(n_paths, 0.15, dtype=np.float32),
                np.full(n_paths, 0.15, dtype=np.float32),
                np.full(n_paths, 0.03, dtype=np.float32),
                np.full(n_paths, -0.10, dtype=np.float32),
            ],
            dtype=np.float32,
        )
        res = GPUOptionsPricer.evaluate_trailing_stop_paths(
            traj,
            entry_price=2.00,
            dte_years=14.0 / 365.0,
            tp_pct=0.30,
            sl_pct=0.25,
        )
        assert res["pop"] == 1.0
        assert res["trail_armed_rate"] == 1.0
        assert res["stop_triggered_rate"] == 1.0
        assert res["losing_stop_rate"] == 0.0
        assert res["stop_out_prob"] == 0.0
        assert res["pathwise_ev"] > 0.0

    @pytest.mark.skipif(not HAS_TORCH, reason="Requires PyTorch for end-to-end batched kernel check")
    def test_batched_kernel_emits_separated_rates_and_explicit_cvar_units(self):
        pricer = GPUOptionsPricer(device="cpu")
        specs = [
            {
                "symbol": "AAPL",
                "contract_id": "AAPL_20261218_200C",
                "spot": 200.0,
                "strike": 200.0,
                "bid": 4.80,
                "ask": 5.00,
                "iv": 0.30,
                "dte_years": 21.0 / 365.0,
                "option_type": "call",
                "mu_eff": 0.08,
            }
        ]
        out = pricer.price_contracts_batched(specs, paths=4096, steps=32)
        assert len(out) == 1
        r = out[0]
        assert 0.0 <= r["phys_pop"] <= 1.0
        assert 0.0 <= r["losing_stop_rate"] <= r["stop_triggered_rate"] <= 1.0
        assert 0.0 <= r["trail_armed_rate"] <= 1.0
        assert r["stop_out_prob"] == pytest.approx(r["losing_stop_rate"], abs=1e-4)
        assert r["cvar_unit"] == "usd_per_contract"
        assert r["pathwise_cvar99"] == pytest.approx(r["pathwise_cvar99_usd"], abs=1e-2)
        assert r["pathwise_cvar99_usd"] == pytest.approx(r["stopped_cvar_99"], abs=1e-2)
        assert 0.0 <= r["pathwise_cvar99_outlay_frac"] <= 1.0
        outlay_usd = r["cvar_outlay_usd"]
        assert outlay_usd > 0.0
        assert r["pathwise_cvar99_outlay_frac"] == pytest.approx(
            r["pathwise_cvar99_usd"] / outlay_usd, abs=1e-3
        )


# ===========================================================================
# 2. COS Low-Vol-of-Vol Deterministic Integrated Variance Bug
# ===========================================================================


class TestCosLowXiDeterministicVariance:
    def test_review_exact_example_v0_lt_theta(self):
        """Exact review test case:
        S=K=100, T=1.0, r=0.04, q=0.01, v0=0.04, theta=0.16, kappa=2.0, xi=1e-6
        V_int = 0.16*1.0 + (0.04 - 0.16)*(1 - exp(-2.0))/2.0 = 0.108120117...
        Exact deterministic BS call price = $14.25354 (NOT $9.31974!).
        """
        S, K, T, r, q = 100.0, 100.0, 1.0, 0.04, 0.01
        v0, theta, kappa, xi = 0.04, 0.16, 2.0, 1e-6
        v_int = theta * T + (v0 - theta) * (1.0 - math.exp(-kappa * T)) / kappa
        assert v_int == pytest.approx(0.108120117, abs=1e-8)

        bs_call = _bs_price_from_integrated_var(S, K, T, r, q, v_int, "call")
        bs_put = _bs_price_from_integrated_var(S, K, T, r, q, v_int, "put")
        assert bs_call == pytest.approx(14.25354, abs=1e-5)

        cos_call = float(
            GPUOptionsPricer.price_heston_cos_vectorized(
                S=S, K_arr=[K], T=T, r=r, q=q, v0=v0, kappa=kappa, theta=theta, xi=xi, rho=-0.6, is_call_arr=[True]
            )[0]
        )
        cos_put = float(
            GPUOptionsPricer.price_heston_cos_vectorized(
                S=S, K_arr=[K], T=T, r=r, q=q, v0=v0, kappa=kappa, theta=theta, xi=xi, rho=-0.6, is_call_arr=[False]
            )[0]
        )
        assert abs(cos_call - bs_call) < 1e-6
        assert abs(cos_put - bs_put) < 1e-6
        assert cos_call > 14.0  # Definitely not the buggy $9.31974

    def test_v0_gt_theta_and_kappa_zero_limit(self):
        S, K, T, r, q = 100.0, 105.0, 0.75, 0.04, 0.01
        # Case A: v0 > theta (variance decaying toward lower long-run mean)
        v0, theta, kappa, xi = 0.25, 0.04, 3.0, 1e-7
        v_int_down = theta * T + (v0 - theta) * (1.0 - math.exp(-kappa * T)) / kappa
        bs_down = _bs_price_from_integrated_var(S, K, T, r, q, v_int_down, "call")
        cos_down = float(
            GPUOptionsPricer.price_heston_cos_vectorized(
                S=S, K_arr=[K], T=T, r=r, q=q, v0=v0, kappa=kappa, theta=theta, xi=xi, rho=-0.5, is_call_arr=[True]
            )[0]
        )
        assert abs(cos_down - bs_down) < 1e-6

        # Case B: kappa -> 0 limit => V_int -> v0 * T
        bs_k0 = _bs_price_from_integrated_var(S, K, T, r, q, v0 * T, "put")
        cos_k0 = float(
            GPUOptionsPricer.price_heston_cos_vectorized(
                S=S, K_arr=[K], T=T, r=r, q=q, v0=v0, kappa=1e-14, theta=theta, xi=xi, rho=-0.5, is_call_arr=[False]
            )[0]
        )
        assert abs(cos_k0 - bs_k0) < 1e-6


# ===========================================================================
# 3. R9 Explicit CVaR Units & Zero `> 1.5` Heuristic
# ===========================================================================


class TestR9ExplicitCvarUnits:
    def test_no_magic_1_5_discontinuity_in_cvar_resolution(self):
        """$1.49, $1.50, $1.51 per-contract CVaR on $100 outlay MUST map smoothly to
        0.0149, 0.0150, 0.0151 — never flipping $1.49 into 149% outlay fraction!
        """
        for usd_val in (1.49, 1.50, 1.51):
            c_usd, c_frac, src = resolve_cvar_outlay_fraction(
                {"pathwise_cvar99": usd_val}, outlay_usd=100.0
            )
            assert c_usd == pytest.approx(usd_val, abs=1e-4)
            assert c_frac == pytest.approx(usd_val / 100.0, abs=1e-6)
            assert "usd_per_contract" in src

        # Explicit unit-named fields take highest precedence
        c_usd2, c_frac2, src2 = resolve_cvar_outlay_fraction(
            {
                "pathwise_cvar99": 85.0,
                "pathwise_cvar99_usd": 85.0,
                "pathwise_cvar99_outlay_frac": 0.425,
                "cvar_unit": "usd_per_contract",
            },
            outlay_usd=200.0,
        )
        assert c_usd2 == pytest.approx(85.0, abs=1e-4)
        assert c_frac2 == pytest.approx(0.425, abs=1e-6)
        assert src2 == "pathwise_cvar99_outlay_frac"


# ===========================================================================
# 4. Options Expiration Clock Early Closes
# ===========================================================================


class TestOptionsExpirationEarlyCloseClock:
    def test_black_friday_nov_27_2026_1230_et_both_modules(self):
        """Nov 27, 2026 (Black Friday) closes at 13:00 ET (cash) / 13:15 ET (+15m eligible options).
        At 12:30 ET, remaining time MUST be 30 minutes (default offset=0) or 45 minutes (offset=15),
        NEVER 210 minutes (3.5h to 16:00)!
        """
        now_et = datetime(2026, 11, 27, 12, 30, tzinfo=NY_TZ)

        dte_ow_cash = compute_intraday_dte_years("2026-11-27", now_dt=now_et)
        dte_gpu_cash = GPUOptionsPricer.compute_effective_dte_years("2026-11-27", now_dt=now_et)
        assert dte_ow_cash * 365.0 * 1440.0 == pytest.approx(30.0, abs=1e-6)
        assert dte_gpu_cash * 365.0 * 1440.0 == pytest.approx(30.0, abs=1e-6)

        dte_ow_opt = compute_intraday_dte_years("2026-11-27", now_dt=now_et, option_close_offset_minutes=15)
        dte_gpu_opt = GPUOptionsPricer.compute_effective_dte_years("2026-11-27", now_dt=now_et, option_close_offset_minutes=15)
        assert dte_ow_opt * 365.0 * 1440.0 == pytest.approx(45.0, abs=1e-6)
        assert dte_gpu_opt * 365.0 * 1440.0 == pytest.approx(45.0, abs=1e-6)

    def test_christmas_eve_preopen_postexpiry_normal_and_holiday(self):
        # Dec 24, 2026 early close at 13:00 ET: pre-open 08:30 ET (60m before 09:30)
        # Session length is 210m (09:30-13:00), plus 0.15 * 60m = 219m (NOT 390 + 9 = 399m!)
        pre_open = datetime(2026, 12, 24, 8, 30, tzinfo=NY_TZ)
        assert compute_intraday_dte_years("2026-12-24", now_dt=pre_open) * 365.0 * 1440.0 == pytest.approx(219.0, abs=1e-6)
        assert GPUOptionsPricer.compute_effective_dte_years("2026-12-24", now_dt=pre_open) * 365.0 * 1440.0 == pytest.approx(219.0, abs=1e-6)

        # Post-expiry at 13:05 ET on early close day -> 0.5 minute epsilon
        post_exp = datetime(2026, 11, 27, 13, 5, tzinfo=NY_TZ)
        assert compute_intraday_dte_years("2026-11-27", now_dt=post_exp) * 365.0 * 1440.0 == pytest.approx(0.5, abs=1e-6)
        assert GPUOptionsPricer.compute_effective_dte_years("2026-11-27", now_dt=post_exp) * 365.0 * 1440.0 == pytest.approx(0.5, abs=1e-6)

        # Normal session Dec 1, 2026 at 12:30 ET -> 210 minutes remaining until 16:00 ET
        norm_et = datetime(2026, 12, 1, 12, 30, tzinfo=NY_TZ)
        assert compute_intraday_dte_years("2026-12-01", now_dt=norm_et) * 365.0 * 1440.0 == pytest.approx(210.0, abs=1e-6)
        assert GPUOptionsPricer.compute_effective_dte_years("2026-12-01", now_dt=norm_et) * 365.0 * 1440.0 == pytest.approx(210.0, abs=1e-6)

        # Holiday (Thanksgiving Nov 26, 2026) -> 0.5 minute epsilon
        thx_et = datetime(2026, 11, 26, 11, 0, tzinfo=NY_TZ)
        assert compute_intraday_dte_years("2026-11-26", now_dt=thx_et) * 365.0 * 1440.0 == pytest.approx(0.5, abs=1e-6)
        assert GPUOptionsPricer.compute_effective_dte_years("2026-11-26", now_dt=thx_et) * 365.0 * 1440.0 == pytest.approx(0.5, abs=1e-6)


# ===========================================================================
# 5. D1 GPU Drift Path Respecting LLM Dossier Promotion, Uncertainty, Expiry & Enable Flag
# ===========================================================================


class TestD1LlmDossierDriftGate:
    def _valid_dossier(self, now_utc: datetime) -> dict:
        return {
            "symbol": "NVDA",
            "conviction": 0.70,
            "uncertainty": 0.25,
            "fresh_unpriced_catalyst": True,
            "promoted": True,
            "promoted_catalyst": True,
            "risk_veto": False,
            "stale": False,
            "expired": False,
            "updated_at": (now_utc - timedelta(hours=1)).isoformat(),
            "evidence_at": (now_utc - timedelta(hours=2)).isoformat(),
            "expires_at": (now_utc + timedelta(hours=12)).isoformat(),
        }

    def test_missing_disabled_unpromoted_uncertain_stale_vetoed_yield_zero_drift(self):
        now_utc = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)
        valid = self._valid_dossier(now_utc)

        # Positive control: fresh promoted dossier applies bounded drift
        ok = compute_llm_dossier_drift_adjustment(valid, enabled=True, now_dt=now_utc)
        assert ok["eligible"] is True
        assert ok["mu_contrib"] == pytest.approx(0.70 * 0.18, abs=1e-4)

        # 1. Missing dossier
        r_miss = compute_llm_dossier_drift_adjustment(None, enabled=True, now_dt=now_utc)
        assert r_miss["mu_contrib"] == 0.0 and r_miss["eligible"] is False

        # 2. Disabled via config flag `downtime_llm_dossiers_enabled=False`
        r_dis = compute_llm_dossier_drift_adjustment(valid, enabled=False, now_dt=now_utc)
        assert r_dis["mu_contrib"] == 0.0 and r_dis["reason"] == "dossiers_disabled"

        # 3. Unpromoted dossier
        d_unp = dict(valid, promoted=False, promoted_catalyst=False)
        r_unp = compute_llm_dossier_drift_adjustment(d_unp, enabled=True, now_dt=now_utc)
        assert r_unp["mu_contrib"] == 0.0 and r_unp["eligible"] is False

        # 4. High uncertainty (> 0.40)
        d_unc = dict(valid, uncertainty=0.55)
        r_unc = compute_llm_dossier_drift_adjustment(d_unc, enabled=True, now_dt=now_utc)
        assert r_unc["mu_contrib"] == 0.0 and r_unc["reason"] == "high_uncertainty"

        # 5. Low conviction (< 0.45)
        d_lowc = dict(valid, conviction=0.30)
        r_lowc = compute_llm_dossier_drift_adjustment(d_lowc, enabled=True, now_dt=now_utc)
        assert r_lowc["mu_contrib"] == 0.0 and r_lowc["reason"] == "low_conviction"

        # 6. Expired dossier
        d_exp = dict(valid, expires_at=(now_utc - timedelta(minutes=5)).isoformat())
        r_exp = compute_llm_dossier_drift_adjustment(d_exp, enabled=True, now_dt=now_utc)
        assert r_exp["mu_contrib"] == 0.0 and r_exp["reason"] == "expired_dossier"

        # 7. Missing timestamps
        d_nots = {k: v for k, v in valid.items() if k not in ("expires_at", "evidence_at")}
        r_nots = compute_llm_dossier_drift_adjustment(d_nots, enabled=True, now_dt=now_utc)
        assert r_nots["mu_contrib"] == 0.0 and r_nots["eligible"] is False

        # 8. Stale evidence (> 72h old)
        d_stev = dict(valid, evidence_at=(now_utc - timedelta(hours=80)).isoformat())
        r_stev = compute_llm_dossier_drift_adjustment(d_stev, enabled=True, now_dt=now_utc)
        assert r_stev["mu_contrib"] == 0.0 and r_stev["reason"] == "stale_evidence_at"

        # 9. Risk veto respected
        d_veto = dict(valid, risk_veto=True)
        r_veto = compute_llm_dossier_drift_adjustment(d_veto, enabled=True, now_dt=now_utc)
        assert r_veto["mu_contrib"] == 0.0 and r_veto["risk_veto"] is True

    def test_synthesize_symbol_dossiers_stamps_explicit_promotion_and_expiry(self, tmp_path, monkeypatch):
        """Verify synthesize_symbol_dossiers records explicit `promoted`, `expires_at`, `evidence_at`, `stale`."""
        now_utc = datetime(2026, 12, 1, 14, 0, tzinfo=timezone.utc)
        ev_iso = (now_utc - timedelta(hours=3)).isoformat()

        class _FakeStore:
            def __init__(self, db_p: Path):
                self.path = db_p
                self.upserted = []
                with closing(sqlite3.connect(str(db_p))) as c, c:
                    c.execute(
                        "CREATE TABLE articles (id TEXT, source TEXT, title TEXT, body TEXT, published_at TEXT, received_at TEXT, symbols TEXT, analysis TEXT)"
                    )
                    c.execute(
                        "CREATE TABLE catalysts (id TEXT, symbol TEXT, kind TEXT, direction REAL, score REAL, payload TEXT, observed_at TEXT, expires_at TEXT)"
                    )
                    c.execute(
                        "INSERT INTO articles VALUES ('art_1', 'reuters', 'Major cloud AI deal announced', 'Multi-billion enterprise AI win', ?, ?, ?, ?)",
                        (ev_iso, ev_iso, json.dumps(["MSFT"]), json.dumps({"summary": "Multi-billion enterprise AI win"})),
                    )

            def connect(self):
                conn = sqlite3.connect(str(self.path))
                conn.row_factory = sqlite3.Row
                return closing(conn)

            def upsert_catalyst(self, **kwargs):
                self.upserted.append(kwargs)

            def catalyst(self, *args, **kwargs):
                self.upserted.append((args, kwargs))

        class _FakeLedger:
            def __init__(self):
                self.state = {}

            def get(self, k, default=None):
                return self.state.get(k, default)

            def set(self, k, v):
                self.state[k] = v

        import trading_control.downtime_llm as dllm

        monkeypatch.setattr(
            dllm,
            "_call_ollama_json",
            lambda *args, **kwargs: (
                {
                    "fresh_unpriced_catalyst": True,
                    "conviction": 0.72,
                    "uncertainty": 0.22,
                    "event_horizon": "multi_day",
                    "thesis": "Strong unpriced enterprise AI catalyst",
                    "risk_veto": False,
                    "sympathy_peers": [],
                },
                None,
            ),
        )
        store = _FakeStore(tmp_path / "disc.db")
        ledger = _FakeLedger()
        res = synthesize_symbol_dossiers(
            root=tmp_path,
            store=store,
            ledger=ledger,
            cfg={"llm_endpoint": "http://127.0.0.1:11434/api/generate"},
            priority_symbols=["MSFT"],
            now_dt=now_utc,
        )
        d = ledger.state["weekend_symbol_dossiers"]["dossiers"]["MSFT"]
        assert res["last_cycle_stats"]["synthesized"] == 1
        assert d["promoted"] is True
        assert d["promoted_catalyst"] is True
        assert d["evidence_at"] == ev_iso
        assert d["expires_at"]
        assert d["stale"] is False
        ok, reason = is_dossier_eligible_for_drift(d, now_dt=now_utc + timedelta(hours=1))
        assert ok is True and reason == "promoted_fresh"
        ok_late, reason_late = is_dossier_eligible_for_drift(d, now_dt=now_utc + timedelta(hours=30))
        assert ok_late is False and reason_late == "expired_dossier"


# ===========================================================================
# 6. D2 Opening-Session Playbook Guard & Separate Modeled vs Observed Quotes
# ===========================================================================


class TestD2PlaybookFailClosedAndModeledTags:
    def _build_sample_playbook(self) -> dict:
        gen_ts = "2026-12-01T12:00:00+00:00"
        base_spec = {
            "contract_id": "SPY_20261218_600C",
            "symbol": "SPY",
            "option_type": "call",
            "strike": 600.0,
            "expiration": "2026-12-18",
            "anchor_spot": 600.0,
            "anchor_iv": 0.20,
        }
        grid_specs = [
            {**base_spec, "gap": -0.02, "spot": 588.0, "iv": 0.22, "bid": 4.20, "ask": 4.40, "entry_price": 4.30},
            {**base_spec, "gap": 0.0, "spot": 600.0, "iv": 0.20, "bid": 8.00, "ask": 8.20, "entry_price": 8.10},
            {**base_spec, "gap": 0.02, "spot": 612.0, "iv": 0.19, "bid": 14.00, "ask": 14.30, "entry_price": 14.15},
        ]
        batch_results = [
            {"gpu_mc_price": 4.35, "gpu_pathwise_ev": 18.0, "gpu_mc_pop": 0.52, "gpu_snell_ev": 22.0, "gpu_stopped_cvar99": 95.0},
            {"gpu_mc_price": 8.15, "gpu_pathwise_ev": 32.0, "gpu_mc_pop": 0.61, "gpu_snell_ev": 38.0, "gpu_stopped_cvar99": 120.0},
            {"gpu_mc_price": 14.20, "gpu_pathwise_ev": 45.0, "gpu_mc_pop": 0.68, "gpu_snell_ev": 50.0, "gpu_stopped_cvar99": 145.0},
        ]
        pb = assemble_opening_gap_playbook(
            grid_specs,
            batch_results,
            target_session_date="2026-12-01",
            generated_at=gen_ts,
        )
        return pb

    def test_missing_live_spot_or_iv_fails_closed(self):
        pb = self._build_sample_playbook()

        # Interpolate with active shock / max_entry_iv guards MUST return None when live_iv is None
        assert (
            interpolate_opening_gap_playbook(
                pb, "SPY_20261218_600C", 603.0, None, "2026-12-01", max_abs_iv_shock=0.20
            )
            is None
        )
        assert (
            interpolate_opening_gap_playbook(
                pb, "SPY_20261218_600C", 603.0, None, "2026-12-01", enforce_max_entry_iv=True
            )
            is None
        )

        # Structured fail-closed gate returns explicit reason `'missing_live_spot_or_iv'`
        ev_no_iv = evaluate_opening_gap_playbook_eligibility(
            pb, "SPY_20261218_600C", live_spot=603.0, live_iv=None, session_date="2026-12-01"
        )
        assert ev_no_iv["eligible"] is False
        assert ev_no_iv["reason"] == "missing_live_spot_or_iv"
        assert ev_no_iv["quote_source"] == "playbook_model"
        assert ev_no_iv["is_modeled"] is True

        ev_no_spot = evaluate_opening_gap_playbook_eligibility(
            pb, "SPY_20261218_600C", live_spot=None, live_iv=0.20, session_date="2026-12-01"
        )
        assert ev_no_spot["eligible"] is False
        assert ev_no_spot["reason"] == "missing_live_spot_or_iv"

    def test_modeled_quote_tags_and_self_anchor_rejection(self):
        pb = self._build_sample_playbook()
        now_live = datetime(2026, 12, 1, 14, 31, 0, tzinfo=timezone.utc)

        # Echoing the playbook's own generated_at timestamp => anchored_to_self=True, eligible=False
        ev_self_ts = evaluate_opening_gap_playbook_eligibility(
            pb,
            "SPY_20261218_600C",
            live_spot=600.0,
            live_iv=0.20,
            session_date="2026-12-01",
            live_spot_ts="2026-12-01T12:00:00+00:00",
            live_iv_ts="2026-12-01T12:00:00+00:00",
            now_dt=datetime(2026, 12, 1, 12, 0, 30, tzinfo=timezone.utc),
        )
        assert ev_self_ts["eligible"] is False
        assert ev_self_ts["anchored_to_self"] is True
        assert ev_self_ts["reason"] == "anchored_to_self"

        # Echoing anchor values with no live timestamps => anchored_to_self=True, eligible=False
        ev_echo_val = evaluate_opening_gap_playbook_eligibility(
            pb,
            "SPY_20261218_600C",
            live_spot=600.0,
            live_iv=0.20,
            session_date="2026-12-01",
        )
        assert ev_echo_val["eligible"] is False
        assert ev_echo_val["anchored_to_self"] is True

        # Fresh independent live spot + live IV timestamps => eligible=True AND explicitly tagged modeled
        live_ts = (now_live - timedelta(seconds=5)).isoformat()
        ev_ok = evaluate_opening_gap_playbook_eligibility(
            pb,
            "SPY_20261218_600C",
            live_spot=606.0,
            live_iv=0.195,
            session_date="2026-12-01",
            live_spot_ts=live_ts,
            live_iv_ts=live_ts,
            now_dt=now_live,
        )
        assert ev_ok["eligible"] is True
        assert ev_ok["reason"] == "ok"
        assert ev_ok["anchored_to_self"] is False
        assert ev_ok["quote_source"] == "playbook_model"
        assert ev_ok["is_modeled"] is True
        assert ev_ok["playbook_generated_at"] == "2026-12-01T12:00:00+00:00"
        assert ev_ok["playbook_bid"] == pytest.approx(11.0, abs=1e-4)
        assert ev_ok["playbook_ask"] == pytest.approx(11.25, abs=1e-4)


# ===========================================================================
# 7. D3 Earnings IV Crush Surface Alignment & Sample/Uncertainty Metadata
# ===========================================================================


class TestD3EarningsIvCrushAlignmentAndSampleGate:
    def _seed_earnings_db(self, db_path: Path) -> None:
        with closing(sqlite3.connect(str(db_path))) as c, c:
            c.execute("CREATE TABLE bars (symbol TEXT, as_of TEXT, open REAL, close REAL, volume REAL)")
            c.execute("CREATE TABLE catalysts (symbol TEXT, kind TEXT, observed_at TEXT, payload TEXT)")
            c.execute("CREATE TABLE option_research (updated_at TEXT, payload TEXT)")

            # Build 120 daily bars (~6 months) so we can fit 3 quarterly prints spaced >= 25 days apart
            base_d = datetime(2026, 5, 4, tzinfo=timezone.utc)
            dates = []
            cur = base_d
            while len(dates) < 120:
                if cur.weekday() < 5:
                    dates.append(cur.strftime("%Y-%m-%d"))
                cur += timedelta(days=1)

            ev_idxs = [25, 60, 95]

            # AMCSYM: 3 quarterly AMC releases (21:15 UTC = 17:15 ET).
            # Pre-release day (idx-1 -> idx) has HUGE +25% unrelated move;
            # Post-release gap (idx -> idx+1) is TINY (+1.0%)!
            # Aligned AMC MUST measure ~1.0%, NOT 25%!
            amc_c = [100.0] * len(dates)
            for idx in ev_idxs:
                for j in range(idx, len(dates)):
                    amc_c[j] *= 1.25  # +25% pre-release jump
                for j in range(idx + 1, len(dates)):
                    amc_c[j] *= 1.01  # +1.0% true post-AMC reaction
            for d_s, px in zip(dates, amc_c):
                c.execute("INSERT INTO bars VALUES ('AMCSYM', ?, ?, ?, 1000000)", (f"{d_s}T20:00:00+00:00", px, px))
            for idx in ev_idxs:
                c.execute(
                    "INSERT INTO catalysts VALUES ('AMCSYM', 'earnings', ?, ?)",
                    (f"{dates[idx]}T21:15:00+00:00", json.dumps({"timing": "amc"})),
                )

            # BMOSYM: 3 quarterly BMO releases (11:30 UTC = 07:30 ET).
            # Same-day reaction (idx-1 -> idx) is TINY (+1.5%);
            # Unrelated NEXT day (idx -> idx+1) has HUGE +22% move!
            # Aligned BMO MUST measure ~1.5%, NOT 22%!
            bmo_c = [100.0] * len(dates)
            for idx in ev_idxs:
                for j in range(idx, len(dates)):
                    bmo_c[j] *= 1.015  # +1.5% true BMO reaction
                for j in range(idx + 1, len(dates)):
                    bmo_c[j] *= 1.22  # +22% unrelated next-day move
            for d_s, px in zip(dates, bmo_c):
                c.execute("INSERT INTO bars VALUES ('BMOSYM', ?, ?, ?, 1000000)", (f"{d_s}T20:00:00+00:00", px, px))
            for idx in ev_idxs:
                c.execute(
                    "INSERT INTO catalysts VALUES ('BMOSYM', 'earnings', ?, ?)",
                    (f"{dates[idx]}T11:30:00+00:00", json.dumps({"timing": "bmo"})),
                )

            # SMALLSYM: 1 single event with contemporary chain snapshot -> sufficient_sample=False
            sm_c = [100.0] * len(dates)
            for j in range(60, len(dates)):
                sm_c[j] = 104.0
            for d_s, px in zip(dates, sm_c):
                c.execute("INSERT INTO bars VALUES ('SMALLSYM', ?, ?, ?, 1000000)", (f"{d_s}T20:00:00+00:00", px, px))
            c.execute(
                "INSERT INTO catalysts VALUES ('SMALLSYM', 'earnings', ?, ?)",
                (f"{dates[60]}T11:30:00+00:00", json.dumps({"timing": "bmo"})),
            )

            # PITSYM: 2 events with explicit point-in-time historical pre_iv / post_iv archive
            pit_c = [100.0] * len(dates)
            for idx in (30, 80):
                for j in range(idx, len(dates)):
                    pit_c[j] *= 1.08
            for d_s, px in zip(dates, pit_c):
                c.execute("INSERT INTO bars VALUES ('PITSYM', ?, ?, ?, 1000000)", (f"{d_s}T20:00:00+00:00", px, px))
            for idx in (30, 80):
                c.execute(
                    "INSERT INTO catalysts VALUES ('PITSYM', 'earnings', ?, ?)",
                    (
                        f"{dates[idx]}T11:30:00+00:00",
                        json.dumps({"timing": "bmo", "point_in_time_iv_pre": 0.80, "point_in_time_iv_post": 0.44}),
                    ),
                )

            # Contemporary option_research snapshots for AMCSYM, BMOSYM, SMALLSYM
            for sym_o in ("AMCSYM", "BMOSYM", "SMALLSYM"):
                c.execute(
                    "INSERT INTO option_research VALUES (?, ?)",
                    (
                        "2026-12-01T15:00:00+00:00",
                        json.dumps(
                            {
                                "symbol": sym_o,
                                "iv": 0.72,
                                "delta": 0.50,
                                "expiration": "2026-12-11",
                                "observed_at": "2026-12-01",
                            }
                        ),
                    ),
                )

    def test_amc_and_bmo_dissemination_alignment_and_provenance(self, tmp_path):
        db_p = tmp_path / "disc.db"
        self._seed_earnings_db(db_p)

        surf = compute_earnings_iv_crush_surface(
            db_p,
            symbols=["AMCSYM", "BMOSYM", "SMALLSYM", "PITSYM"],
            prior_strength=0.5,
        )
        amc = surf["AMCSYM"]
        bmo = surf["BMOSYM"]
        small = surf["SMALLSYM"]
        pit = surf["PITSYM"]

        # AMC MUST NOT pick up the 25% pre-release jump; aligned gap is ~1.0% (shrunk gently toward low baseline)
        assert amc["median_abs_earnings_gap_pct"] < 0.04
        assert amc["aligned_event_count"] == 3
        assert amc["historical_event_count"] == 3
        assert amc["sufficient_sample"] is True
        assert amc["iv_source"] == "contemporary_chain_proxy"

        # BMO MUST NOT pick up the 22% next-day move; aligned gap is ~1.5%
        assert bmo["median_abs_earnings_gap_pct"] < 0.04
        assert bmo["aligned_event_count"] == 3
        assert bmo["historical_event_count"] == 3
        assert bmo["iv_source"] == "contemporary_chain_proxy"

        # Single-print symbol honestly reports low count & high uncertainty
        assert small["historical_event_count"] == 1
        assert small["sufficient_sample"] is False
        assert small["sample_uncertainty"] > 0.50
        assert small["iv_source"] == "contemporary_chain_proxy"

        # Explicit point-in-time archive labeled cleanly
        assert pit["iv_source"] == "point_in_time_archive"
        assert pit["historical_event_count"] == 2

    def test_severe_21_dte_veto_requires_sufficient_sample(self):
        earnings_risk = {"binary_earnings_imminent": False, "days_to_earnings": 1.0}

        # 1 historical event with contemporary proxy -> MUST NOT veto 18 DTE even if crush is labeled severe!
        cand_low_n = {}
        veto_low_n = evaluate_earnings_iv_crush_veto(
            cand_low_n,
            earnings_risk=earnings_risk,
            iv_crush_info={
                "expected_iv_crush_pct": 0.42,
                "crush_severity": "severe",
                "historical_event_count": 1,
                "sample_uncertainty": 0.70,
                "sufficient_sample": False,
                "iv_source": "contemporary_chain_proxy",
            },
            dte_val=18.0,
            nlp_val=0.2,
        )
        assert veto_low_n is False
        assert cand_low_n["earnings_historical_event_count"] == 1
        assert cand_low_n["earnings_sufficient_sample"] is False

        # >= 3 historical events -> DOES extend severe veto to 21 DTE!
        cand_hi_n = {}
        veto_hi_n = evaluate_earnings_iv_crush_veto(
            cand_hi_n,
            earnings_risk=earnings_risk,
            iv_crush_info={
                "expected_iv_crush_pct": 0.42,
                "crush_severity": "severe",
                "historical_event_count": 4,
                "sample_uncertainty": 0.44,
                "sufficient_sample": True,
                "iv_source": "contemporary_chain_proxy",
            },
            dte_val=18.0,
            nlp_val=0.2,
        )
        assert veto_hi_n is True
        assert cand_hi_n["earnings_sufficient_sample"] is True

        # Uniform Finding #16 (D3) policy: <3 historical events MUST NOT trigger the severe veto even for point_in_time_archive
        cand_pit_2 = {}
        veto_pit_2 = evaluate_earnings_iv_crush_veto(
            cand_pit_2,
            earnings_risk=earnings_risk,
            iv_crush_info={
                "expected_iv_crush_pct": 0.42,
                "crush_severity": "severe",
                "historical_event_count": 2,
                "sample_uncertainty": 0.25,
                "sufficient_sample": False,
                "iv_source": "point_in_time_archive",
            },
            dte_val=18.0,
            nlp_val=0.2,
        )
        assert veto_pit_2 is False

        # >= 3 historical events on point_in_time_archive IS eligible for severe veto
        cand_pit_3 = {}
        veto_pit_3 = evaluate_earnings_iv_crush_veto(
            cand_pit_3,
            earnings_risk=earnings_risk,
            iv_crush_info={
                "expected_iv_crush_pct": 0.42,
                "crush_severity": "severe",
                "historical_event_count": 3,
                "sample_uncertainty": 0.25,
                "sufficient_sample": True,
                "iv_source": "point_in_time_archive",
            },
            dte_val=18.0,
            nlp_val=0.2,
        )
        assert veto_pit_3 is True


# ===========================================================================
# 8. D4 HMM Regime Model Final Input Session Freshness
# ===========================================================================


class TestD4HmmFreshnessValidation:
    def test_fit_emits_top_level_session_metadata_and_validates_freshness(self):
        rng = np.random.default_rng(42)
        obs = np.vstack(
            [
                rng.normal([-0.02, 1.3, 0.25], [0.008, 0.15, 0.1], size=(25, 3)),
                rng.normal([0.001, 1.0, 0.50], [0.006, 0.10, 0.1], size=(25, 3)),
                rng.normal([0.022, 0.85, 0.78], [0.008, 0.10, 0.1], size=(25, 3)),
            ]
        )
        # Fit on Tue Dec 1, 2026 at 20:20 ET (01:20 UTC Dec 2) with stale input ending Nov 30
        now_dec1_eve_utc = datetime(2026, 12, 1, 20, 20, tzinfo=NY_TZ).astimezone(timezone.utc)
        assert get_expected_latest_settled_nyse_session(now_dec1_eve_utc) == "2026-12-01"

        hmm_stale = fit_hmm_regime_transitions(
            obs,
            last_input_session="2026-11-30",
            now_dt=now_dec1_eve_utc,
        )
        assert hmm_stale["last_input_session"] == "2026-11-30"
        assert hmm_stale["fitted_at"]
        assert hmm_stale["expected_latest_session"] == "2026-12-01"

        chk_stale = validate_hmm_freshness(hmm_stale, now_utc=now_dec1_eve_utc, grace_sessions=0)
        assert chk_stale["fresh"] is False
        assert chk_stale["reason"] == "stale_input_session"
        assert chk_stale["session_lag"] == 1

        # Fresh fit ending 2026-12-01 passes
        hmm_fresh = fit_hmm_regime_transitions(
            obs,
            last_input_session="2026-12-01",
            now_dt=now_dec1_eve_utc,
        )
        chk_ok = validate_hmm_freshness(hmm_fresh, now_utc=now_dec1_eve_utc, grace_sessions=0)
        assert chk_ok["fresh"] is True
        assert chk_ok["session_lag"] == 0

    def test_rejects_missing_and_future_timestamps_and_respects_holidays(self):
        now_utc = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)  # 10:00 ET Dec 1 -> latest settled is Nov 30

        # Missing timestamps
        r_miss = validate_hmm_freshness({"last_input_session": "2026-11-30"}, now_utc=now_utc)
        assert r_miss["fresh"] is False and r_miss["reason"] == "missing_fitted_at"

        # Future fitted_at (negative age) MUST fail closed!
        r_fut = validate_hmm_freshness(
            {
                "fitted_at": (now_utc + timedelta(hours=2)).isoformat(),
                "last_input_session": "2026-11-30",
            },
            now_utc=now_utc,
        )
        assert r_fut["fresh"] is False and r_fut["reason"] == "future_fitted_at"

        # Missing last_input_session
        r_nosess = validate_hmm_freshness({"fitted_at": now_utc.isoformat()}, now_utc=now_utc)
        assert r_nosess["fresh"] is False and r_nosess["reason"] == "missing_last_input_session"

        # Black Friday Nov 27, 2026 closes at 13:00 ET -> settled by 13:35 ET!
        bf_after_close_utc = datetime(2026, 11, 27, 13, 35, tzinfo=NY_TZ).astimezone(timezone.utc)
        assert get_expected_latest_settled_nyse_session(bf_after_close_utc) == "2026-11-27"
        # Before Nov 27 settles (12:00 ET), latest settled is Wed Nov 25 (skipping Thanksgiving Nov 26!)
        bf_midday_utc = datetime(2026, 11, 27, 12, 0, tzinfo=NY_TZ).astimezone(timezone.utc)
        assert get_expected_latest_settled_nyse_session(bf_midday_utc) == "2026-11-25"


# ===========================================================================
# 9. C06 / Anchor Clocks / Held Marks / PFE Runner Floor / R8 / R12 / Docstring
# ===========================================================================


class TestOptionAndEquitySimTrackersQC:
    def test_c06_fifo_contract_identity_no_call_put_cross_match_and_multi_lot(self, tmp_path):
        """C06:
        - Same-strike call and put MUST NEVER cross-match.
        - Two 1-contract opens closed by one 2-contract close MUST both allocate chronologically
          without dropping the second contract on premature close-ID exhaustion.
        - An opening lot dated AFTER a close MUST NEVER match that earlier close.
        """
        opens = [
            {
                "lot_id": "open_call_1",
                "symbol": "AAPL",
                "expiration_date": "2026-12-18",
                "strike": 200.0,
                "option_type": "call",
                "quantity": 1.0,
                "price": 2.00,
                "fill_ts": "2026-12-01T14:35:00+00:00",
            },
            {
                "lot_id": "open_call_2",
                "symbol": "AAPL",
                "expiration_date": "2026-12-18",
                "strike": 200.0,
                "option_type": "call",
                "quantity": 1.0,
                "price": 2.40,
                "fill_ts": "2026-12-01T14:40:00+00:00",
            },
            {
                "lot_id": "open_put_same_strike",
                "symbol": "AAPL",
                "expiration_date": "2026-12-18",
                "strike": 200.0,
                "option_type": "put",
                "quantity": 2.0,
                "price": 3.10,
                "fill_ts": "2026-12-01T14:30:00+00:00",
            },
            {
                "lot_id": "open_call_future",
                "symbol": "AAPL",
                "expiration_date": "2026-12-18",
                "strike": 200.0,
                "option_type": "call",
                "quantity": 1.0,
                "price": 1.80,
                "fill_ts": "2026-12-01T16:00:00+00:00",
            },
        ]
        closes = [
            {
                "close_id": "close_call_2qty",
                "symbol": "AAPL",
                "expiration_date": "2026-12-18",
                "strike": 200.0,
                "option_type": "call",
                "quantity": 2.0,
                "price": 2.80,
                "fill_ts": "2026-12-01T15:00:00+00:00",
            }
        ]
        res = allocate_option_lots_fifo(opens, closes)
        allocs = res["allocations"]
        assert len(allocs) == 2
        assert allocs[0]["open_lot_id"] == "open_call_1"
        assert allocs[0]["option_type"] == "call"
        assert allocs[0]["quantity"] == 1.0
        assert allocs[0]["realized_pnl"] == pytest.approx(80.0, abs=1e-4)
        assert allocs[1]["open_lot_id"] == "open_call_2"
        assert allocs[1]["option_type"] == "call"
        assert allocs[1]["quantity"] == 1.0
        assert allocs[1]["realized_pnl"] == pytest.approx(40.0, abs=1e-4)

        # Put lot and future call lot MUST remain completely untouched
        unmatched_ids = {u["lot_id"] for u in res["unmatched_open_lots"]}
        assert "open_put_same_strike" in unmatched_ids
        assert "open_call_future" in unmatched_ids
        assert res["unmatched_close_lots"] == []

        # Also verify DB-level backfill_option_sim_anchors + close_option_anchor with same-strike call & put
        mem_db = tmp_path / "mem_c06.db"
        ctrl_db = tmp_path / "ctrl_c06.db"
        with closing(sqlite3.connect(str(mem_db))) as mc, mc:
            ensure_option_sim_tables(mc)
            mc.execute(
                "CREATE TABLE options_trades (order_id TEXT, symbol TEXT, option_type TEXT, strike REAL, "
                "expiration_date TEXT, position_effect TEXT, quantity REAL, fill_price REAL, limit_price REAL, "
                "premium_total REAL, status TEXT, created_at TEXT, closed_at TEXT, realized_pnl REAL, strategy TEXT)"
            )
            # 2 call opens (1 qty each) + 1 same-strike put open + 1 future call open + 1 2-contract call close
            mc.execute(
                "INSERT INTO options_trades VALUES ('ord_c1', 'AAPL', 'call', 200.0, '2026-12-18', 'open', 1.0, 2.00, 2.00, 200.0, 'filled', '2026-12-01T14:35:00+00:00', NULL, NULL, 'long_call')"
            )
            mc.execute(
                "INSERT INTO options_trades VALUES ('ord_c2', 'AAPL', 'call', 200.0, '2026-12-18', 'open', 1.0, 2.40, 2.40, 240.0, 'filled', '2026-12-01T14:40:00+00:00', NULL, NULL, 'long_call')"
            )
            mc.execute(
                "INSERT INTO options_trades VALUES ('ord_put1', 'AAPL', 'put', 200.0, '2026-12-18', 'open', 1.0, 3.10, 3.10, 310.0, 'filled', '2026-12-01T14:30:00+00:00', NULL, NULL, 'long_put')"
            )
            mc.execute(
                "INSERT INTO options_trades VALUES ('ord_c_fut', 'AAPL', 'call', 200.0, '2026-12-18', 'open', 1.0, 1.80, 1.80, 180.0, 'filled', '2026-12-01T16:00:00+00:00', NULL, NULL, 'long_call')"
            )
            mc.execute(
                "INSERT INTO options_trades VALUES ('c_close_1', 'AAPL', 'call', 200.0, '2026-12-18', 'close', 2.0, 2.80, 2.80, 560.0, 'filled', '2026-12-01T15:00:00+00:00', '2026-12-01T15:00:00+00:00', 120.0, 'long_call')"
            )
        bf = backfill_option_sim_anchors(mem_db, control_db_path=ctrl_db)
        assert bf["closed_synced"] == 2
        with closing(sqlite3.connect(str(mem_db))) as mc:
            mc.row_factory = sqlite3.Row
            rows = {r["order_id"]: dict(r) for r in mc.execute("SELECT * FROM option_sim_anchors").fetchall()}
        assert rows["ord_c1"]["status"] == "closed"
        assert rows["ord_c1"]["realized_pnl"] == pytest.approx(80.0, abs=1e-2)
        assert rows["ord_c2"]["status"] == "closed"
        assert rows["ord_c2"]["realized_pnl"] == pytest.approx(40.0, abs=1e-2)
        assert rows["ord_put1"]["status"] == "open"   # Same-strike put NOT cross-matched!
        assert rows["ord_c_fut"]["status"] == "open"  # Future call NOT matched to earlier close!

    def test_anchor_clocks_start_exposure_at_first_fill_ts_not_submitted_ts(self, tmp_path):
        """UBER review case: submitted_ts precedes first_fill_ts by 111.7s.
        Exposure/holding clocks MUST start at first_fill_ts!
        """
        mem_db = tmp_path / "mem_clocks.db"
        sub_ts = "2026-12-01T15:00:00+00:00"
        ack_ts = "2026-12-01T15:00:01+00:00"
        fill_ts = "2026-12-01T15:01:51.700000+00:00"  # +111.7s later
        now_dt = datetime(2026, 12, 1, 15, 30, 0, tzinfo=timezone.utc)  # 30.0m after submit, 28.138m after fill

        # Option anchor lifecycle clocks
        opt_aid = record_pretrade_option_anchor(
            mem_db,
            symbol="UBER",
            contract_id="UBER_20261218_80C",
            option_type="call",
            strike=80.0,
            expiration_date="2026-12-18",
            quantity=1,
            limit_price=2.50,
            order_id="opt_ord_1",
            decision_ts="2026-12-01T14:59:59+00:00",
            submitted_ts=sub_ts,
            acked_ts=ack_ts,
        )
        assert opt_aid is not None
        assert update_option_anchor_clocks(mem_db, anchor_id=opt_aid, first_fill_ts=fill_ts, fill_price=2.45) is True
        opt_anc = get_open_anchor_for_contract(mem_db, "UBER_20261218_80C")
        assert opt_anc["decision_ts"] == "2026-12-01T14:59:59+00:00"
        assert opt_anc["submitted_ts"] == sub_ts
        assert opt_anc["acked_ts"] == ack_ts
        assert opt_anc["first_fill_ts"] == fill_ts
        assert get_anchor_exposure_start_ts(opt_anc) == fill_ts

        opt_drift = compute_posterior_option_drift(opt_anc, current_spot=81.0, current_iv=0.35, live_prior_mu=0.10, now_dt=now_dt)
        assert opt_drift["wall_minutes"] == pytest.approx((now_dt - datetime.fromisoformat(fill_ts)).total_seconds() / 60.0, abs=0.05)

        # Equity anchor lifecycle clocks + DOA 30m timer check (28.14m since fill < 30m DOA threshold!)
        eq_aid = record_pretrade_equity_anchor(
            mem_db,
            symbol="UBER",
            quantity=10.0,
            limit_price=80.0,
            stop_price=78.0,
            order_id="eq_ord_1",
            decision_ts="2026-12-01T14:59:59+00:00",
            submitted_ts=sub_ts,
            acked_ts=ack_ts,
        )
        assert eq_aid is not None
        assert update_equity_anchor_clocks(mem_db, anchor_id=eq_aid, first_fill_ts=fill_ts, fill_price=79.90) is True
        eq_anc = get_open_anchor_for_equity(mem_db, "UBER")
        assert eq_anc["first_fill_ts"] == fill_ts
        eq_drift = compute_posterior_equity_drift(eq_anc, current_spot=79.2, sigma_annual=0.35, live_prior_mu=0.08, now_dt=now_dt)
        assert eq_drift["wall_minutes"] == pytest.approx((now_dt - datetime.fromisoformat(fill_ts)).total_seconds() / 60.0, abs=0.05)

        # DOA timer at 30.0m after submitted_ts is ONLY 28.14m after first_fill_ts -> MUST NOT prematurely cut DOA!
        eq_eval = evaluate_held_equity_sim_vs_reality(
            symbol="UBER",
            entry_cost=79.90,
            quantity=10.0,
            bid=79.10,
            ask=79.15,
            stop_price=78.0,
            target_price=84.0,
            peak_price=79.95,
            anchor=eq_anc,
            now_dt=now_dt,
            is_intraday_sniper=True,
            doa_minutes=30.0,
            fp_drift=-0.02,
        )
        assert eq_eval["rth_trading_hours"] < 0.50
        assert "sniper_doa_30m_cut" not in str(eq_eval.get("reason_detail") or "")

        # Closing stamps last_fill_ts and flat_ts
        close_ts = "2026-12-01T16:15:00+00:00"
        assert close_equity_anchor(mem_db, symbol="UBER", exit_price=81.5, realized_pnl=16.0, exit_ts=close_ts) is True
        with closing(sqlite3.connect(str(mem_db))) as mc:
            mc.row_factory = sqlite3.Row
            row_eq = dict(mc.execute("SELECT last_fill_ts, flat_ts FROM equity_sim_anchors WHERE anchor_id = ?", (eq_aid,)).fetchone())
        assert row_eq["last_fill_ts"] == close_ts
        assert row_eq["flat_ts"] == close_ts

    def test_held_option_liquidatable_vs_marked_pnl_persisted(self, tmp_path):
        """Underwater bid ($0.90) with positive midpoint ($1.10) on $1.00 entry:
        MUST distinguish marked_pnl (+$10) from liquidatable_pnl (-$10) and persist both.
        """
        mem_db = tmp_path / "mem_marks.db"
        with closing(sqlite3.connect(str(mem_db))) as mc, mc:
            ensure_option_sim_tables(mc)
        ev = evaluate_held_option_sim_vs_reality(
            symbol="XYZ",
            contract_id="XYZ_20261218_50C",
            option_type="call",
            strike=50.0,
            dte_days=14.0,
            entry_premium=1.00,
            quantity=1,
            bid=0.90,
            ask=1.30,
            peak_mark=1.05,
            spot=50.5,
            iv=0.45,
            side="long",
        )
        assert ev["marked_pnl"] == pytest.approx(10.0, abs=1e-2)
        assert ev["liquidatable_pnl"] == pytest.approx(-10.0, abs=1e-2)
        assert ev["liquidatable_profitable"] is False

        persist_held_option_evaluation(
            mem_db,
            symbol="XYZ",
            contract_id="XYZ_20261218_50C",
            option_type="call",
            strike=50.0,
            expiration_date="2026-12-18",
            quantity=1,
            entry_premium=1.00,
            bid=0.90,
            ask=1.30,
            spot=50.5,
            iv=0.45,
            delta=0.50,
            eval_result=ev,
            side="long",
        )
        with closing(sqlite3.connect(str(mem_db))) as mc:
            mc.row_factory = sqlite3.Row
            trow = dict(mc.execute("SELECT * FROM option_sim_trajectories ORDER BY id DESC LIMIT 1").fetchone())
        assert trow["marked_pnl"] == pytest.approx(10.0, abs=1e-2)
        assert trow["liquidatable_pnl"] == pytest.approx(-10.0, abs=1e-2)
        assert trow["position_side"] == "long"

    def test_pfe_runner_extension_never_loosens_armed_profit_stop_floor(self):
        """Exact PFE review case: entry=$1.02, peak=$1.27 (+24.5% winner!), bid=$1.10, ask=$1.32.
        Armed ratchet floor is ~$1.12; bid ($1.10) is already below armed floor.
        MUST record prior_stop_floor, proposed_stop_floor >= prior_stop_floor, bid, spread,
        and MUST NOT recommend `sim_runner_extension` to drop stop floor to $0.77!
        """
        stop_floor, armed = compute_armed_trailing_stop_floor(1.02, 1.27)
        assert armed is True
        assert stop_floor == pytest.approx(1.12, abs=0.02)

        ev_breached = evaluate_held_option_sim_vs_reality(
            symbol="PFE",
            contract_id="PFE_20261218_25C",
            option_type="call",
            strike=25.0,
            dte_days=18.0,
            entry_premium=1.02,
            quantity=1,
            bid=1.10,
            ask=1.32,
            peak_mark=1.27,
            spot=25.8,
            iv=0.35,
            live_nlp_score=0.55,
            prior_stop_floor=1.12,
        )
        assert ev_breached["prior_stop_floor"] == pytest.approx(1.12, abs=1e-4)
        assert ev_breached["proposed_stop_floor"] >= ev_breached["prior_stop_floor"]
        assert ev_breached["stop_floor_loosened"] is False
        assert ev_breached["bid"] == pytest.approx(1.10, abs=1e-4)
        assert ev_breached["spread"] == pytest.approx(0.22, abs=1e-4)
        assert ev_breached["armed_stop_breached_at_bid"] is True
        assert ev_breached["recommended_action"] != "sim_runner_extension"

        # Healthy winner cleanly above armed floor (bid=$1.26 >= floor $1.12) MAY extend runner
        # while STILL preserving proposed_stop_floor >= prior_stop_floor!
        ev_healthy = evaluate_held_option_sim_vs_reality(
            symbol="PFE",
            contract_id="PFE_20261218_25C",
            option_type="call",
            strike=25.0,
            dte_days=18.0,
            entry_premium=1.02,
            quantity=1,
            bid=1.26,
            ask=1.30,
            peak_mark=1.27,
            spot=26.1,
            iv=0.35,
            live_nlp_score=0.60,
            prior_stop_floor=1.12,
            anchor={
                "entry_ts": "2026-12-01T14:35:00+00:00",
                "first_fill_ts": "2026-12-01T14:35:00+00:00",
                "entry_spot": 25.0,
                "entry_iv": 0.35,
                "entry_mu_eff": 0.12,
                "pre_gpu_mc_pop": 0.55,
                "pre_gpu_ev": 18.0,
            },
            now_dt=datetime(2026, 12, 1, 15, 35, tzinfo=timezone.utc),
        )
        assert ev_healthy["armed_stop_breached_at_bid"] is False
        assert ev_healthy["proposed_stop_floor"] >= ev_healthy["prior_stop_floor"]
        assert ev_healthy["stop_floor_loosened"] is False

    def test_r8_zero_fit_rows_unclipped_tail_and_chronological_split_conformal(self, tmp_path):
        """R8:
        1. 82 excluded closes (37 missing GPU + 45 pre-sniper, 0 fit rows) =>
           total_closed_count=82, fit_sample_count=0, sample_count=0,
           calibration_mode='prior_fallback', empirical_ready=False.
        2. Unclipped tail loss > $500 (-$900 on $1000 outlay) preserved.
        3. 1%-frequency catastrophic loss on n=100 captured in empirical_cvar99_usd & conformal_cvar99_frac.
        4. Split-conformal residuals computed strictly on chronologically held-out sessions (in_sample_leakage=False).
        """
        # Part A: 82 excluded closes (37 missing GPU + 45 pre-sniper), 0 fit rows
        closed_zero = []
        for i in range(37):
            closed_zero.append(
                {
                    "anchor_id": f"miss_gpu_{i}",
                    "entry_ts": "2026-11-15T15:00:00+00:00",
                    "exit_ts": "2026-11-15T16:00:00+00:00",
                    "quantity": 1,
                    "fill_price": 2.0,
                    "realized_pnl": -20.0,
                    "pre_gpu_pathwise_ev": None,
                }
            )
        for i in range(45):
            closed_zero.append(
                {
                    "anchor_id": f"presniper_{i}",
                    "entry_ts": "2026-11-10T15:00:00+00:00",
                    "exit_ts": "2026-11-10T16:00:00+00:00",
                    "quantity": 1,
                    "fill_price": 2.0,
                    "realized_pnl": -15.0,
                    "pre_gpu_pathwise_ev": 25.0,
                }
            )
        cal_zero = fit_option_sim_calibrator(closed_zero, sniper_mode=True, sniper_start_ts="2026-11-12")
        assert cal_zero["total_closed_count"] == 82
        assert cal_zero["fit_sample_count"] == 0
        assert cal_zero["sample_count"] == 0
        assert cal_zero["excluded_missing_gpu"] == 37
        assert cal_zero["excluded_pre_sniper"] == 45
        assert cal_zero["calibration_mode"] == "prior_fallback"
        assert cal_zero["empirical_ready"] is False

        # Part B: n=100 fit rows across 10 chronological sessions with one -$900 catastrophic loss on $1000 outlay
        rng = np.random.default_rng(7)
        closed_full = []
        for idx in range(100):
            sess_day = 12 + (idx // 10)  # 10 distinct chronological dates (2026-11-12 .. 2026-11-21)
            ts_ent = f"2026-11-{sess_day:02d}T15:{(idx % 10)*4:02d}:00+00:00"
            ts_ext = f"2026-11-{sess_day:02d}T16:{(idx % 10)*4:02d}:00+00:00"
            if idx == 95:
                # 1%-frequency catastrophic loss > $500 clip!
                fill_px = 10.0  # $1000 outlay
                rpnl = -900.0
                pre_ev = 40.0
            else:
                fill_px = 2.50  # $250 outlay
                pre_ev = float(25.0 + rng.normal(0.0, 6.0))
                rpnl = float(18.0 + rng.normal(0.0, 35.0))
            closed_full.append(
                {
                    "anchor_id": f"fit_{idx}",
                    "entry_ts": ts_ent,
                    "exit_ts": ts_ext,
                    "quantity": 1,
                    "fill_price": fill_px,
                    "entry_ask": fill_px,
                    "entry_bid": fill_px * 0.96,
                    "pre_gpu_pathwise_ev": pre_ev,
                    "pre_mc_fair_ev": pre_ev * 0.5,
                    "pre_hist_mean_pnl": 10.0,
                    "realized_pnl": rpnl,
                }
            )

        cal_full = fit_option_sim_calibrator(closed_full, sniper_mode=True, sniper_start_ts="2026-11-12")
        assert cal_full["total_closed_count"] == 100
        assert cal_full["fit_sample_count"] == 100
        assert cal_full["sample_count"] == 100
        assert cal_full["calibration_mode"] == "empirical_calibrated"
        assert cal_full["empirical_ready"] is True
        assert cal_full["in_sample_leakage"] is False
        assert cal_full["oos_conformal_session_count"] >= 2
        assert cal_full["oos_conformal_sample_count"] >= 10
        # Unclipped -$900 loss MUST NOT be truncated to -$500!
        assert cal_full["max_observed_loss_usd"] == pytest.approx(900.0, abs=1e-2)
        assert cal_full["empirical_cvar99_usd"] >= 850.0
        assert cal_full["empirical_cvar99_frac"] >= 0.85

        bounds = compute_conformal_ev_and_cvar_bounds(
            {
                "ask": 10.0,
                "bid": 9.8,
                "gpu_pathwise_ev": 35.0,
                "gpu_mc_price": 10.2,
                "gpu_stopped_cvar99": 200.0,
                "pathwise_cvar99_usd": 200.0,
                "pathwise_cvar99_outlay_frac": 0.20,
                "cvar_unit": "usd_per_contract",
            },
            cal_full,
            live_bid=9.8,
            live_ask=10.0,
        )
        assert bounds["calibration_mode"] == "empirical_calibrated"
        assert bounds["empirical_ready"] is True
        assert bounds["conformal_cvar99_frac"] >= 0.85
        assert bounds["conformal_cvar99_usd"] >= 850.0
        assert bounds["tail_sample_uncertainty"] > 0.0

    def test_r12_thanksgiving_and_black_friday_hours_both_trackers(self):
        """R12:
        - Thanksgiving Nov 26, 2026 (09:30-16:00 ET) = 0.0 regular hours (NYSE closed).
        - Black Friday Nov 27, 2026 (09:30-16:00 ET) = 3.5 regular hours (closes 13:00 ET, NOT 6.5h!).
        """
        thx_open = datetime(2026, 11, 26, 9, 30, tzinfo=NY_TZ).isoformat()
        thx_close = datetime(2026, 11, 26, 16, 0, tzinfo=NY_TZ)
        assert regular_trading_hours_elapsed(thx_open, now_dt=thx_close) == pytest.approx(0.0, abs=1e-6)
        assert _pure_rth_hours_elapsed(thx_open, now_dt=thx_close) == pytest.approx(0.0, abs=1e-6)
        _, eff_thx = effective_trading_hours_elapsed(thx_open, now_dt=thx_close)
        # Closed holiday day accrues zero regular-session hours (only minimal off-hours 0.15 weight)
        assert eff_thx < 1.5

        bf_open = datetime(2026, 11, 27, 9, 30, tzinfo=NY_TZ).isoformat()
        bf_1600 = datetime(2026, 11, 27, 16, 0, tzinfo=NY_TZ)
        assert regular_trading_hours_elapsed(bf_open, now_dt=bf_1600) == pytest.approx(3.5, abs=1e-6)
        assert _pure_rth_hours_elapsed(bf_open, now_dt=bf_1600) == pytest.approx(3.5, abs=1e-6)
        # Effective variance hours: 3.5h regular + 3.0h post-close * 0.15 = 3.95h (NOT 6.5h!)
        _, eff_bf = effective_trading_hours_elapsed(bf_open, now_dt=bf_1600)
        assert eff_bf == pytest.approx(3.95, abs=1e-3)

    def test_eval_option_eligibility_docstring_matches_config_thresholds(self):
        doc = eval_option_eligibility.__doc__ or ""
        assert "$1.50" in doc
        assert "0.6%" in doc
        assert "$3.00" in doc
        assert "1.0%" in doc
