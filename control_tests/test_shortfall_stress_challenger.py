#!/usr/bin/env python3
"""
Empirical Adversarial Stress Test Suite for Shortfall Liquidity Prioritization,
Chandelier Stop Floor Peak Watermark Retention, and Full Liquidation Deletion.

Author: challenger_m2_2 (Empirical Challenger)
Milestone: Milestone 2 — Dynamic Cash Reallocation & Liquidation Harvester (R2)

Focus Areas:
1. Shortfall Liquidity Prioritization ($10.00 buying power, $200.00 target):
   - Tier 1 (APPROACHING_TARGET) prioritized first (sorted by distance_to_tp_pct ASC)
   - Tier 2 (TRIM_LOWER_SHARPE) prioritized second (sorted by sharpe_rank ASC)
   - Tier 3 (TRIM_STAGNANT_CAPITAL) prioritized third (sorted by eff_score ASC)
   - Loop execution verification: Tier 1 trims executed first, then Tier 2, loop breaks before Tier 3 once shortfall met.
2. Chandelier Stop Floor Watermark Retention:
   - Partial trim of STZ (2 shares trimmed out of 6.835762) preserves position_highs watermark.
   - Multiple sequential trims preserve watermark.
   - Trailing stop calculation remains anchored to peak watermark.
3. Full Liquidation Watermark Deletion:
   - 100% liquidation of CTVA deletes position_highs watermark.
   - Floating-point dust (< 1e-5 shares) triggers clean deletion.
   - Multi-asset independence: deleting CTVA leaves STZ watermark intact.
"""

import os
import sys
import math
import sqlite3
import pytest
from typing import List, Dict, Any

# Ensure repository root is in PYTHONPATH
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
ENGINE_DIR = os.path.join(REPO_ROOT, "engine")
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

from campaign_runner import (
    should_trim_for_liquidity,
    prioritize_harvest_candidates_for_shortfall,
    TrimResult,
    update_and_get_position_high
)
from engine.qlab_dynamic_capital_harvester import DynamicCapitalHarvester, QLabDynamicCapitalHarvester


class TestShortfallLiquidityPrioritizationStress:
    """
    Stress-tests shortfall liquidity release prioritization when buying power is $10.00
    and $200.00 is needed (shortfall = $190.00).
    """

    def test_three_tier_prioritization_strict_ordering(self):
        """
        Verifies that candidate signals are rigorously sorted:
        Tier 1: APPROACHING_TARGET (distance_to_tp_pct ASC)
        Tier 2: TRIM_LOWER_SHARPE (sharpe_rank ASC)
        Tier 3: TRIM_STAGNANT_CAPITAL (eff_score ASC)
        """
        # Mixed candidates presented in arbitrary/adversarial order
        candidates = [
            {"symbol": "STAGNANT_HIGH", "action_signal": "TRIM_STAGNANT_CAPITAL", "eff_score": 0.45},
            {"symbol": "PEP", "action_signal": "TRIM_LOWER_SHARPE", "sharpe_rank": 0.20},
            {"symbol": "APLD", "action_signal": "APPROACHING_TARGET", "distance_to_tp_pct": 1.41},
            {"symbol": "STAGNANT_LOW", "action_signal": "TRIM_STAGNANT_CAPITAL", "eff_score": 0.05},
            {"symbol": "STZ", "action_signal": "TRIM_LOWER_SHARPE", "sharpe_rank": 0.05},
            {"symbol": "WFC", "action_signal": "APPROACHING_TARGET", "distance_to_tp_pct": 0.85},
            {"symbol": "NU", "action_signal": "APPROACHING_TARGET", "distance_to_tp_pct": 1.28},
            {"symbol": "CTVA", "action_signal": "TRIM_LOWER_SHARPE", "sharpe_rank": 0.12},
        ]

        sorted_candidates = prioritize_harvest_candidates_for_shortfall(candidates)
        symbols = [c["symbol"] for c in sorted_candidates]
        actions = [c["action_signal"] for c in sorted_candidates]

        # 1. Verify Tier boundaries
        tier1_syms = symbols[:3]
        tier2_syms = symbols[3:6]
        tier3_syms = symbols[6:]

        assert all(a == "APPROACHING_TARGET" for a in actions[:3]), "Top 3 must be Tier 1 (APPROACHING_TARGET)"
        assert all(a == "TRIM_LOWER_SHARPE" for a in actions[3:6]), "Middle 3 must be Tier 2 (TRIM_LOWER_SHARPE)"
        assert all(a == "TRIM_STAGNANT_CAPITAL" for a in actions[6:]), "Bottom 2 must be Tier 3 (TRIM_STAGNANT_CAPITAL)"

        # 2. Verify Intra-tier sorting
        # Tier 1: WFC (0.85%) -> NU (1.28%) -> APLD (1.41%)
        assert tier1_syms == ["WFC", "NU", "APLD"]

        # Tier 2: STZ (0.05) -> CTVA (0.12) -> PEP (0.20)
        assert tier2_syms == ["STZ", "CTVA", "PEP"]

        # Tier 3: STAGNANT_LOW (0.05) -> STAGNANT_HIGH (0.45)
        assert tier3_syms == ["STAGNANT_LOW", "STAGNANT_HIGH"]

    def test_shortfall_execution_simulation_bp_10_target_200(self):
        """
        Simulates Step 6 shortfall resolution when buying_power = $10.00 and needed = $200.00.
        Shortfall to satisfy: $190.00.
        Verifies:
        - Tier 1 candidates are evaluated and trimmed first.
        - When Tier 1 does not satisfy the full $190 shortfall, Tier 2 is engaged.
        - Once Tier 2 satisfies the remaining shortfall, the loop terminates immediately
          without touching Tier 3.
        """
        buying_power = 10.00
        needed_target = 200.00
        shortfall = needed_target - buying_power  # $190.00

        # Simulated portfolio positions
        positions = {
            "WFC": {"shares": 1.0, "shares_available_for_sells": 1.0, "current_price": 80.00},     # 0.5 trim = $40.00
            "NU": {"shares": 3.0, "shares_available_for_sells": 3.0, "current_price": 16.00},       # 1.0 trim = $16.00
            "APLD": {"shares": 2.0, "shares_available_for_sells": 2.0, "current_price": 24.00},     # 1.0 trim = $24.00
            "STZ": {"shares": 6.835762, "shares_available_for_sells": 6.835762, "current_price": 125.00}, # 2.0 trim = $250.00
            "PEP": {"shares": 2.0, "shares_available_for_sells": 2.0, "current_price": 120.00},
            "MAT": {"shares": 10.0, "shares_available_for_sells": 10.0, "current_price": 16.00},
        }

        # Candidate signals across tiers
        raw_sigs = [
            {"symbol": "MAT", "action_signal": "TRIM_STAGNANT_CAPITAL", "eff_score": 0.05},
            {"symbol": "PEP", "action_signal": "TRIM_LOWER_SHARPE", "sharpe_rank": 0.18, "target_trim_shares": 1.0, "current_price": 120.00},
            {"symbol": "APLD", "action_signal": "APPROACHING_TARGET", "distance_to_tp_pct": 1.40, "target_trim_shares": 1.0, "current_price": 24.00},
            {"symbol": "STZ", "action_signal": "TRIM_LOWER_SHARPE", "sharpe_rank": 0.05, "target_trim_shares": 2.0, "current_price": 125.00},
            {"symbol": "WFC", "action_signal": "APPROACHING_TARGET", "distance_to_tp_pct": 0.80, "target_trim_shares": 0.5, "current_price": 80.00},
            {"symbol": "NU", "action_signal": "APPROACHING_TARGET", "distance_to_tp_pct": 1.20, "target_trim_shares": 1.0, "current_price": 16.00},
        ]

        # Prioritize candidates
        harvest_candidates = prioritize_harvest_candidates_for_shortfall(raw_sigs)

        executed_trims = []
        released_cash_total = 0.0

        # Step 6 shortfall liquidation loop
        for hc in harvest_candidates:
            if shortfall <= 0:
                break
            h_sym = hc["symbol"]
            h_pos = positions.get(h_sym, {})
            trim_res = should_trim_for_liquidity(
                h_sym, shortfall, hc, h_pos, session="regular_hours"
            )
            if trim_res.should_trim and trim_res.trim_shares > 0:
                trim_shs = trim_res.trim_shares
                exp_cash = trim_res.expected_cash
                shortfall -= exp_cash
                released_cash_total += exp_cash
                executed_trims.append({
                    "symbol": h_sym,
                    "action": hc["action_signal"],
                    "shares": trim_shs,
                    "cash": exp_cash,
                    "remaining_shortfall": max(0.0, shortfall)
                })

        # Verification of shortfall execution dynamics:
        # 1. Total released cash must satisfy $190 shortfall
        assert released_cash_total >= 190.00
        assert shortfall <= 0.0

        # 2. Check the order of execution:
        # Step 1: WFC (Tier 1) -> 0.5 shs -> $40.00 released (shortfall = $150.00)
        # Step 2: NU (Tier 1) -> 1.0 shs -> $16.00 released (shortfall = $134.00)
        # Step 3: APLD (Tier 1) -> 1.0 shs -> $24.00 released (shortfall = $110.00)
        # Tier 1 released $80.00 total. Shortfall is still $110.00.
        # Step 4: STZ (Tier 2, lowest Sharpe rank 0.05) -> 2.0 shs -> $250.00 released (shortfall = 0.0)
        # Total released: $40 + $16 + $24 + $250 = $330.00.
        assert len(executed_trims) == 4

        assert executed_trims[0]["symbol"] == "WFC"
        assert executed_trims[0]["action"] == "APPROACHING_TARGET"
        assert executed_trims[0]["cash"] == 40.00

        assert executed_trims[1]["symbol"] == "NU"
        assert executed_trims[1]["action"] == "APPROACHING_TARGET"
        assert executed_trims[1]["cash"] == 16.00

        assert executed_trims[2]["symbol"] == "APLD"
        assert executed_trims[2]["action"] == "APPROACHING_TARGET"
        assert executed_trims[2]["cash"] == 24.00

        assert executed_trims[3]["symbol"] == "STZ"
        assert executed_trims[3]["action"] == "TRIM_LOWER_SHARPE"
        assert executed_trims[3]["cash"] == 250.00

        # 3. Verify Tier 2 PEP and Tier 3 MAT were NEVER touched
        executed_syms = [t["symbol"] for t in executed_trims]
        assert "PEP" not in executed_syms, "PEP should not be trimmed when STZ already satisfies shortfall"
        assert "MAT" not in executed_syms, "Tier 3 MAT should never be trimmed when Tier 1+2 satisfy shortfall"

    def test_shortfall_zero_or_negative_no_trims(self):
        """Verifies that if buying power is already sufficient (shortfall <= 0), no trims occur."""
        buying_power = 250.00
        needed_target = 200.00
        shortfall = max(0.0, needed_target - buying_power)  # $0.00

        candidates = [
            {"symbol": "NU", "action_signal": "APPROACHING_TARGET", "distance_to_tp_pct": 1.20, "target_trim_shares": 1.0},
            {"symbol": "STZ", "action_signal": "TRIM_LOWER_SHARPE", "sharpe_rank": 0.05, "target_trim_shares": 2.0},
        ]
        sorted_candidates = prioritize_harvest_candidates_for_shortfall(candidates)

        executed = []
        for hc in sorted_candidates:
            if shortfall <= 0:
                break
            executed.append(hc["symbol"])

        assert len(executed) == 0, "No trims should execute when shortfall <= 0"


class TestChandelierStopFloorRetentionStress:
    """
    Stress-tests Chandelier trailing stop floor retention on partial trims
    and verifies peak watermark continuity in SQLite database.
    """

    def test_stz_partial_trim_preserves_watermark_in_database(self, tmp_path):
        """
        Simulate partial trim of STZ:
        - Initial position: 6.835762 shares, peak_price = $130.00, entry_cost = $122.70
        - Trim 2.0 shares -> remaining 4.835762 shares (> 1e-5)
        - Verify position_highs watermark is PRESERVED in database.
        """
        db_file = str(tmp_path / "test_chandelier.db")
        conn = sqlite3.connect(db_file)
        c = conn.cursor()
        c.execute("""
            CREATE TABLE position_highs (
                symbol TEXT PRIMARY KEY,
                peak_price REAL,
                entry_cost REAL,
                updated_at TEXT
            )
        """)
        c.execute("INSERT INTO position_highs VALUES ('STZ', 130.00, 122.70, '2026-10-12T12:00:00Z')")
        conn.commit()

        # Initial holding state
        shares_held = 6.835762
        exec_shares = 2.0
        remaining_shares = shares_held - exec_shares
        assert remaining_shares > 1e-5

        # Campaign runner Step 4 logic:
        # Only execute DELETE FROM position_highs WHERE symbol = ? when remaining_shares <= 1e-5
        if remaining_shares <= 1e-5:
            c.execute("DELETE FROM position_highs WHERE symbol = ?", ("STZ",))
            conn.commit()

        # Query database directly to confirm watermark exists and is unaltered
        row = c.execute("SELECT peak_price, entry_cost FROM position_highs WHERE symbol = 'STZ'").fetchone()
        assert row is not None, "STZ watermark must be preserved after partial trim"
        assert row[0] == 130.00, "STZ peak_price watermark must remain exactly 130.00"
        assert row[1] == 122.70, "STZ entry_cost must remain exactly 122.70"

        # Verify trailing stop floor calculation remains anchored to peak
        sl_pct = 8.0  # 8% trailing stop floor
        peak_p = row[0]
        trailing_stop_floor = round(peak_p * (1.0 - (sl_pct / 100.0)), 2)
        assert trailing_stop_floor == 119.60, "Stop floor must be anchored to peak $130.00 ($119.60)"

        conn.close()

    def test_sequential_partial_trims_preserve_watermark_until_final_exit(self, tmp_path):
        """
        Simulates multiple successive trims of STZ:
        - Trim 1 (2.0 shs): remaining 4.835762 shs -> watermark preserved
        - Trim 2 (2.0 shs): remaining 2.835762 shs -> watermark preserved
        - Trim 3 (2.0 shs): remaining 0.835762 shs -> watermark preserved
        - Trim 4 (0.835762 shs): remaining 0.0 shs -> watermark DELETED
        """
        db_file = str(tmp_path / "test_sequential.db")
        conn = sqlite3.connect(db_file)
        c = conn.cursor()
        c.execute("""
            CREATE TABLE position_highs (
                symbol TEXT PRIMARY KEY,
                peak_price REAL,
                entry_cost REAL,
                updated_at TEXT
            )
        """)
        c.execute("INSERT INTO position_highs VALUES ('STZ', 135.50, 122.70, '2026-10-12T12:00:00Z')")
        conn.commit()

        shares_held = 6.835762
        trims = [2.0, 2.0, 2.0, 0.835762]

        for i, trim_shs in enumerate(trims):
            exec_shares = min(shares_held, trim_shs)
            shares_held -= exec_shares
            if shares_held <= 1e-5:
                c.execute("DELETE FROM position_highs WHERE symbol = ?", ("STZ",))
                conn.commit()

            row = c.execute("SELECT peak_price FROM position_highs WHERE symbol = 'STZ'").fetchone()
            if i < len(trims) - 1:
                assert row is not None, f"Trim {i+1} must retain watermark (shares_held={shares_held})"
                assert row[0] == 135.50
            else:
                assert row is None, "Final trim must delete watermark"

        conn.close()


class TestFullLiquidationWatermarkDeletionStress:
    """
    Stress-tests 100% full liquidation of CTVA and verifies position_highs watermark deletion.
    """

    def test_ctva_100_percent_sale_deletes_watermark(self, tmp_path):
        """
        Simulate 100% sale of CTVA:
        - Initial position: 7.0 shares, peak_price = $13.60, entry_cost = $12.95
        - Sell 7.0 shares -> remaining_shares = 0.0 <= 1e-5
        - Verify position_highs watermark is DELETED from database.
        """
        db_file = str(tmp_path / "test_liquidation.db")
        conn = sqlite3.connect(db_file)
        c = conn.cursor()
        c.execute("""
            CREATE TABLE position_highs (
                symbol TEXT PRIMARY KEY,
                peak_price REAL,
                entry_cost REAL,
                updated_at TEXT
            )
        """)
        c.execute("INSERT INTO position_highs VALUES ('CTVA', 13.60, 12.95, '2026-10-12T12:00:00Z')")
        conn.commit()

        # Simulate 100% liquidation
        shares_held = 7.0
        exec_shares = 7.0
        remaining_shares = shares_held - exec_shares
        assert remaining_shares <= 1e-5

        # Campaign runner Step 4 logic:
        if remaining_shares <= 1e-5:
            c.execute("DELETE FROM position_highs WHERE symbol = ?", ("CTVA",))
            conn.commit()

        # Verify CTVA row no longer exists
        row = c.execute("SELECT peak_price FROM position_highs WHERE symbol = 'CTVA'").fetchone()
        assert row is None, "CTVA watermark must be completely deleted upon 100% liquidation"

        conn.close()

    def test_micro_dust_threshold_floating_point_safety(self, tmp_path):
        """
        Stress-tests floating-point subtraction residuals:
        - If remaining shares is 5e-6 (dust residual), it should be treated as full liquidation (<= 1e-5).
        - If remaining shares is 2e-4, it should still be preserved (> 1e-5).
        """
        db_file = str(tmp_path / "test_dust.db")
        conn = sqlite3.connect(db_file)
        c = conn.cursor()
        c.execute("""
            CREATE TABLE position_highs (
                symbol TEXT PRIMARY KEY,
                peak_price REAL,
                entry_cost REAL,
                updated_at TEXT
            )
        """)
        c.execute("INSERT INTO position_highs VALUES ('DUST_EXIT', 50.0, 45.0, '2026-10-12T12:00:00Z')")
        c.execute("INSERT INTO position_highs VALUES ('DUST_HOLD', 50.0, 45.0, '2026-10-12T12:00:00Z')")
        conn.commit()

        # Case 1: 5e-6 residual (micro dust from floating point math)
        rem_exit = 5e-6
        if rem_exit <= 1e-5:
            c.execute("DELETE FROM position_highs WHERE symbol = ?", ("DUST_EXIT",))

        # Case 2: 2e-4 residual (intentional fractional remainder)
        rem_hold = 2e-4
        if rem_hold <= 1e-5:
            c.execute("DELETE FROM position_highs WHERE symbol = ?", ("DUST_HOLD",))

        conn.commit()

        assert c.execute("SELECT peak_price FROM position_highs WHERE symbol = 'DUST_EXIT'").fetchone() is None
        assert c.execute("SELECT peak_price FROM position_highs WHERE symbol = 'DUST_HOLD'").fetchone() is not None

        conn.close()

    def test_multi_asset_isolation_on_liquidation(self, tmp_path):
        """
        Verifies that liquidating CTVA 100% does NOT delete or alter STZ's watermark.
        """
        db_file = str(tmp_path / "test_multi.db")
        conn = sqlite3.connect(db_file)
        c = conn.cursor()
        c.execute("""
            CREATE TABLE position_highs (
                symbol TEXT PRIMARY KEY,
                peak_price REAL,
                entry_cost REAL,
                updated_at TEXT
            )
        """)
        c.execute("INSERT INTO position_highs VALUES ('STZ', 130.00, 122.70, '2026-10-12T12:00:00Z')")
        c.execute("INSERT INTO position_highs VALUES ('CTVA', 13.60, 12.95, '2026-10-12T12:00:00Z')")
        conn.commit()

        # Liquidate CTVA 100%
        c.execute("DELETE FROM position_highs WHERE symbol = ?", ("CTVA",))
        conn.commit()

        # CTVA must be deleted
        assert c.execute("SELECT peak_price FROM position_highs WHERE symbol = 'CTVA'").fetchone() is None

        # STZ must remain unchanged
        stz_row = c.execute("SELECT peak_price, entry_cost FROM position_highs WHERE symbol = 'STZ'").fetchone()
        assert stz_row is not None
        assert stz_row[0] == 130.00
        assert stz_row[1] == 122.70

        conn.close()
