"""Tests for Pillars 4, 6 & 7: Pre-Weekend/Early-Close Cutoffs, Anti-Tilt Behavioral Governor,
Volatility-Parity + Apex Sizing, Equity Payoff Asymmetry (DOA Cut & Breakeven Shield),
Extended-Hours Wide-Spread Quote Hygiene, and Glance Winning-Side Telemetry."""

from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import tempfile
import unittest

from trading_control.behavioral_governor import evaluate_behavioral_tilt_state, evaluate_equity_apex_alignment
from trading_control.calendar import get_pre_closure_entry_cutoff_status
from trading_control.equity_sim_tracker import (
    ensure_equity_sim_tables,
    evaluate_held_equity_sim_vs_reality,
    persist_held_equity_evaluation,
    record_pretrade_equity_anchor,
)
from trading_control.option_sim_tracker import ensure_option_sim_tables
from trading_control.portfolio_greeks import calculate_cvar_kelly_sizing


class TestWinningSideBehavioralSizingAndHygiene(unittest.TestCase):
    def test_pre_closure_cutoff_blocks_black_friday_and_friday_afternoon(self):
        cfg = {
            "pre_weekend_entry_cutoff_enabled": True,
            "pre_weekend_option_cutoff_minutes": 150.0,
            "pre_weekend_audit_window_minutes": 30.0,
            "half_day_option_budget_mult": 0.50,
        }
        # Black Friday 2026-11-27 11:42 ET (78m before 13:00 early close) -> BLOCKED (XLF entry blocked!)
        bf_1142 = datetime(2026, 11, 27, 16, 42, 0, tzinfo=timezone.utc)
        st_bf = get_pre_closure_entry_cutoff_status(now_dt=bf_1142, session={"session": "2026-11-27"}, config=cfg)
        self.assertTrue(st_bf["is_early_close"])
        self.assertTrue(st_bf["block_new_options"])
        self.assertTrue(st_bf["half_day_strict_mode"])
        self.assertEqual(st_bf["half_day_budget_mult"], 0.50)

        # Black Friday 2026-11-27 12:38 ET (22m before 13:00 early close) -> in pre-weekend audit window!
        bf_1238 = datetime(2026, 11, 27, 17, 38, 0, tzinfo=timezone.utc)
        st_aud = get_pre_closure_entry_cutoff_status(now_dt=bf_1238, session={"session": "2026-11-27"}, config=cfg)
        self.assertTrue(st_aud["in_pre_weekend_audit_window"])

        # Normal Friday 2026-11-20 13:45 ET (135m before 16:00 close) -> BLOCKED (WULF/MARA Fri PM blocked!)
        fri_1345 = datetime(2026, 11, 20, 18, 45, 0, tzinfo=timezone.utc)
        st_fri = get_pre_closure_entry_cutoff_status(now_dt=fri_1345, session={"session": "2026-11-20"}, config=cfg)
        self.assertTrue(st_fri["is_pre_weekend_or_holiday"])
        self.assertTrue(st_fri["block_new_options"])

        # Normal Monday 2026-11-30 14:30 ET -> NOT blocked
        mon_1430 = datetime(2026, 11, 30, 19, 30, 0, tzinfo=timezone.utc)
        st_mon = get_pre_closure_entry_cutoff_status(now_dt=mon_1430, session={"session": "2026-11-30"}, config=cfg)
        self.assertFalse(st_mon["block_new_options"])
        self.assertFalse(st_mon["in_pre_weekend_audit_window"])

    def test_behavioral_tilt_governor_progression_and_winner_reset(self):
        now_utc = datetime(2026, 11, 30, 16, 0, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            db_p = Path(td) / "tm_tilt.db"
            with closing(sqlite3.connect(db_p)) as conn:
                ensure_option_sim_tables(conn)
                # 1 recent option stop-out 8m ago -> CAUTION + cluster cooldown
                t1 = (now_utc - timedelta(minutes=8)).isoformat()
                conn.execute(
                    """
                    INSERT INTO option_sim_anchors (
                        anchor_id, contract_id, symbol, option_type, strike, expiration_date,
                        quantity, entry_ts, exit_ts, status, realized_pnl, exit_reason
                    ) VALUES ('a1', 'c1', 'IREN', 'put', 15.0, '2026-12-24', 1, ?, ?, 'closed', -55.0, 'protection_stop')
                    """,
                    (t1, t1),
                )
                conn.commit()
            st1 = evaluate_behavioral_tilt_state(
                db_p, account={"equity": 3300.0}, risk_marks={"day_start": 3320.0},
                themes_map={"IREN": "crypto_miners_beta"}, now_utc=now_utc,
            )
            self.assertEqual(st1["mode"], "CAUTION")
            self.assertEqual(st1["size_mult"], 0.75)
            self.assertIn("crypto_miners_beta", st1["blocked_clusters"])

            # 2nd consecutive stop-out -> CAPITAL_PRESERVATION (50% size, regime aligned only)
            with closing(sqlite3.connect(db_p)) as conn:
                t2 = (now_utc - timedelta(minutes=3)).isoformat()
                conn.execute(
                    """
                    INSERT INTO option_sim_anchors (
                        anchor_id, contract_id, symbol, option_type, strike, expiration_date,
                        quantity, entry_ts, exit_ts, status, realized_pnl, exit_reason
                    ) VALUES ('a2', 'c2', 'SLV', 'put', 37.0, '2026-12-18', 1, ?, ?, 'closed', -60.0, 'protection_stop')
                    """,
                    (t2, t2),
                )
                conn.commit()
            st2 = evaluate_behavioral_tilt_state(
                db_p, account={"equity": 3250.0}, risk_marks={"day_start": 3320.0},
                themes_map={"IREN": "crypto_miners_beta"}, now_utc=now_utc,
            )
            self.assertEqual(st2["mode"], "CAPITAL_PRESERVATION")
            self.assertEqual(st2["size_mult"], 0.50)
            self.assertTrue(st2["require_regime_aligned"])

            # Verified winner breaks loss streak -> back to NORMAL (when drawdown recovered)
            with closing(sqlite3.connect(db_p)) as conn:
                t3 = (now_utc - timedelta(minutes=1)).isoformat()
                conn.execute(
                    """
                    INSERT INTO option_sim_anchors (
                        anchor_id, contract_id, symbol, option_type, strike, expiration_date,
                        quantity, entry_ts, exit_ts, status, realized_pnl, exit_reason
                    ) VALUES ('a3', 'c3', 'RBLX', 'call', 55.0, '2026-12-18', 1, ?, ?, 'closed', 45.0, 'sim_peak_harvest')
                    """,
                    (t3, t3),
                )
                conn.commit()
            st3 = evaluate_behavioral_tilt_state(
                db_p, account={"equity": 3330.0}, risk_marks={"day_start": 3320.0},
                themes_map={"IREN": "crypto_miners_beta"}, now_utc=now_utc,
            )
            self.assertEqual(st3["mode"], "NORMAL")
            self.assertEqual(st3["size_mult"], 1.0)

    def test_volatility_parity_shrinks_high_iv_and_apex_scales_up_safely(self):
        # 130% IV crypto miner at $150/contract on $3,319 NAV -> vol parity restricts to 1 contract ($150) vs 2 contracts ($300)
        q_high_iv = calculate_cvar_kelly_sizing(
            ev_net=18.0, max_loss=150.0, cvar_99=0.55, confidence=0.58, nav=3319.0,
            stop_loss_frac=0.25, max_f=0.12, max_contracts=3, option_iv=1.30,
        )
        q_mod_iv = calculate_cvar_kelly_sizing(
            ev_net=18.0, max_loss=150.0, cvar_99=0.45, confidence=0.58, nav=3319.0,
            stop_loss_frac=0.25, max_f=0.12, max_contracts=3, option_iv=0.55,
        )
        q_apex = calculate_cvar_kelly_sizing(
            ev_net=22.0, max_loss=150.0, cvar_99=0.42, confidence=0.60, nav=3319.0,
            stop_loss_frac=0.25, max_f=0.12, max_contracts=3, option_iv=0.55, apex_size_mult=1.35,
        )
        self.assertEqual(q_high_iv, 1)
        self.assertGreaterEqual(q_mod_iv, 2)
        self.assertGreaterEqual(q_apex, q_mod_iv)
        self.assertLessEqual(q_apex * 150.0, 3319.0 * 0.145 + 1e-6)

    def test_equity_apex_alignment_and_doa_cut_and_extended_hours_quote_hygiene(self):
        # 1. Equity Apex alignment (Mamba-3 CI + News + OSINT + Quant MC)
        eq_ap = evaluate_equity_apex_alignment(
            probability=0.80,
            net_nlp=0.75,
            osint_bias=0.18,
            osint_risk_veto=False,
            ci_signal={"ci_rank_score": 1.10, "rank_weight": 0.35, "directional_weight": 0.30, "calibrated_continuation_prob": 0.62},
            quant_mean_ret=0.02,
            fp_drift=0.05,
            l2_obi=0.12,
        )
        self.assertTrue(eq_ap["is_apex_aligned"])
        self.assertEqual(eq_ap["size_mult"], 1.30)
        self.assertGreater(eq_ap["score_bonus"], 0.08)

        # 2. Equity 30m DOA cut (HPQ-style zero follow-through trade cut early at -0.8% instead of -1.8%)
        anc_doa = {"entry_ts": "2026-11-27T15:00:00+00:00", "entry_spot": 30.77, "entry_mu_eff": 0.10, "pre_tp_first_prob": 0.60}
        now_doa = datetime(2026, 11, 27, 15, 36, 0, tzinfo=timezone.utc)
        ev_doa = evaluate_held_equity_sim_vs_reality(
            symbol="HPQ",
            entry_cost=30.77,
            quantity=8.0,
            bid=30.50,
            ask=30.52,
            stop_price=30.38,
            target_price=31.54,
            peak_price=30.79,  # MFE = +0.065% < 0.25%
            vol20=0.018,
            live_nlp_score=0.0,
            fp_drift=-0.02,
            l2_obi=-0.12,
            anchor=anc_doa,
            now_dt=now_doa,
            is_intraday_sniper=True,
        )
        self.assertEqual(ev_doa["recommended_action"], "sim_divergence_stop")
        self.assertIn("sniper_doa_30m_cut", ev_doa["reason_detail"])

        # 3. Extended-hours wide-spread quote guard (CHD 18:59 ET 83.98 / 127.53 must NOT corrupt mae_pct or path_z_score!)
        with tempfile.TemporaryDirectory() as td:
            db_p = Path(td) / "tm_eq.db"
            record_pretrade_equity_anchor(
                db_p, symbol="CHD", quantity=2.0, limit_price=113.15, stop_price=111.74,
                quote={"bid": 113.05, "ask": 113.16}, entry_ts="2026-11-27T15:40:37+00:00",
            )
            ev_ext = evaluate_held_equity_sim_vs_reality(
                symbol="CHD", entry_cost=113.15, quantity=2.0,
                bid=83.98, ask=127.53, last_trade_price=112.62,
                stop_price=111.74, target_price=115.98, peak_price=113.26,
                is_extended=True,
                anchor={"entry_ts": "2026-11-27T15:40:37+00:00", "entry_spot": 113.15},
                now_dt=datetime(2026, 11, 27, 23, 59, 0, tzinfo=timezone.utc),
            )
            # Clamped to last_trade_price (112.62), NOT bogus 105.75 (-6.5% / z=-5.01)!
            self.assertGreater(ev_ext["path_z_score"], -1.5)
            persist_held_equity_evaluation(
                db_p, symbol="CHD", quantity=2.0, entry_cost=113.15,
                bid=83.98, ask=127.53, eval_result=ev_ext, is_extended=True,
            )
            with closing(sqlite3.connect(db_p)) as conn:
                mae_v = conn.execute("SELECT mae_pct FROM equity_sim_anchors WHERE symbol='CHD'").fetchone()[0]
                traj_cnt = conn.execute("SELECT COUNT(*) FROM equity_sim_trajectories WHERE symbol='CHD'").fetchone()[0]
            self.assertEqual(mae_v, 0.0)
            self.assertEqual(traj_cnt, 0)

    def test_06_glance_options_alpha_summary_exposes_winning_side_and_ci_fields(self) -> None:
        import json
        from glance.campaign_telemetry_server import _load_abtp_and_discovery_telemetry

        cfg = json.loads((Path(__file__).resolve().parents[1] / "trading_control" / "config.json").read_text(encoding="utf-8"))
        payload = _load_abtp_and_discovery_telemetry(cfg)
        self.assertIsInstance(payload, dict)
        self.assertIn("regime_posterior", payload)
        self.assertIn("behavioral_tilt", payload)
        self.assertIn("option_ev_debiasing", payload)
        self.assertIn("pre_closure_guard", payload)
        ci_live = payload.get("ci_foundation_live") or {}
        self.assertIn("best_rank_ic", ci_live)
        self.assertIn("best_rank_weight", ci_live)
        self.assertIn("best_platt_brier_skill", ci_live)
        self.assertIn("active_rank_horizons", ci_live)


if __name__ == "__main__":
    unittest.main()
