"""
Adversarial Empirical Verification Suite for Milestone 3.
Author: challenger_m3_1 (Empirical Challenger)
Target: Level2OptionsCampaignBridge candidate selection, ranking, and Quarter-Kelly sizing.

Verification Tasks:
1. Candidate Selection Boundary Inputs:
   - 0-7 DTE catalyst calls and puts on high-beta names (APLD, OKLO, DJT, SOFI, IONQ).
   - Delta boundaries: Calls in [0.25, 0.45] (test 0.249, 0.25, 0.45, 0.451).
   - Delta boundaries: Puts in [-0.45, -0.25] (test -0.451, -0.45, -0.25, -0.249).
   - Tenor boundaries: DTE in [0, 7] (test -1, 0, 7, 8).
   - Sentiment threshold: |s| >= 0.30 (test 0.29, 0.30, -0.29, -0.30).
   - Conflicting sentiment vs OFI (bullish s with negative/zero OFI, bearish s with positive/zero OFI).
   - 14-45 DTE trend calls on top Kelly stocks (LW, CRWD, DIS, WFC).
   - Delta corridor: Calls in [0.65, 0.85] (test 0.649, 0.65, 0.85, 0.851) across all Kelly stocks.
   - Tenor corridor: DTE in [14, 45] (test 13, 14, 45, 46) across all Kelly stocks.
   - Negative and zero Kelly fraction (f* <= 0 rejected) across all Kelly stocks.
   - Deterministic 5-tier tie-breaking (Rank Score -> POP -> Spread Frac -> OI -> Expiration).
   - End-to-end scan_and_rank_opportunities multi-horizon candidate pool evaluation.
2. Quarter-Kelly Sizing & Clamp:
   - Extreme edge ($400 -> $250 clamp).
   - Small edge ($60 -> $100 clamp).
   - Zero/negative edge ($0.00 reject).
   - Cash reserve buffer (5% of equity withheld).
   - Single contract cost exceeding $250.00 max clamp rejection.
"""

import os
import sys
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

ENGINE_DIR = os.path.join(REPO_ROOT, "engine")
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

from engine.options_campaign_bridge import (
    Level2OptionsCampaignBridge,
    compute_multi_modal_rank_score
)


class TestChallengerCandidateSelection(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "challenger_test.db")
        self.bridge = Level2OptionsCampaignBridge(db_path=self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_high_beta_catalyst_delta_boundaries_calls(self):
        """
        Verify exact delta boundary for catalyst calls [0.25, 0.45].
        Boundary tests: 0.249 (reject), 0.250 (accept), 0.450 (accept), 0.451 (reject).
        Tested across all high-beta names: APLD, OKLO, DJT, SOFI, IONQ.
        """
        high_beta = ["APLD", "OKLO", "DJT", "SOFI", "IONQ"]
        for sym in high_beta:
            catalysts = [{"symbol": sym, "sentiment": 0.50}]
            ofi_data = {sym: 0.30}

            contracts = [
                {"contract_id": f"{sym}-c-low-reject", "symbol": sym, "option_type": "call", "delta": 0.249, "dte": 3, "ask": 1.0, "bid": 0.9, "mark": 0.95},
                {"contract_id": f"{sym}-c-min-accept", "symbol": sym, "option_type": "call", "delta": 0.250, "dte": 3, "ask": 1.0, "bid": 0.9, "mark": 0.95},
                {"contract_id": f"{sym}-c-max-accept", "symbol": sym, "option_type": "call", "delta": 0.450, "dte": 3, "ask": 1.0, "bid": 0.9, "mark": 0.95},
                {"contract_id": f"{sym}-c-high-reject", "symbol": sym, "option_type": "call", "delta": 0.451, "dte": 3, "ask": 1.0, "bid": 0.9, "mark": 0.95},
            ]

            cands = self.bridge.filter_short_dated_catalyst_candidates(contracts, catalysts, ofi_data)
            cand_ids = [c["contract_id"] for c in cands]
            self.assertIn(f"{sym}-c-min-accept", cand_ids, f"Delta 0.250 must be accepted for {sym}")
            self.assertIn(f"{sym}-c-max-accept", cand_ids, f"Delta 0.450 must be accepted for {sym}")
            self.assertNotIn(f"{sym}-c-low-reject", cand_ids, f"Delta 0.249 must be rejected for {sym}")
            self.assertNotIn(f"{sym}-c-high-reject", cand_ids, f"Delta 0.451 must be rejected for {sym}")
            self.assertEqual(len(cands), 2, f"Exactly 2 candidates should be accepted for {sym}")

    def test_high_beta_catalyst_delta_boundaries_puts(self):
        """
        Verify exact delta boundary for catalyst puts [-0.45, -0.25].
        Boundary tests: -0.451 (reject), -0.450 (accept), -0.250 (accept), -0.249 (reject).
        Tested across all high-beta names: APLD, OKLO, DJT, SOFI, IONQ.
        """
        high_beta = ["APLD", "OKLO", "DJT", "SOFI", "IONQ"]
        for sym in high_beta:
            catalysts = [{"symbol": sym, "sentiment": -0.50}]
            ofi_data = {sym: -0.30}

            contracts = [
                {"contract_id": f"{sym}-p-deep-reject", "symbol": sym, "option_type": "put", "delta": -0.451, "dte": 3, "ask": 1.0, "bid": 0.9, "mark": 0.95},
                {"contract_id": f"{sym}-p-min-accept", "symbol": sym, "option_type": "put", "delta": -0.450, "dte": 3, "ask": 1.0, "bid": 0.9, "mark": 0.95},
                {"contract_id": f"{sym}-p-max-accept", "symbol": sym, "option_type": "put", "delta": -0.250, "dte": 3, "ask": 1.0, "bid": 0.9, "mark": 0.95},
                {"contract_id": f"{sym}-p-shallow-reject", "symbol": sym, "option_type": "put", "delta": -0.249, "dte": 3, "ask": 1.0, "bid": 0.9, "mark": 0.95},
            ]

            cands = self.bridge.filter_short_dated_catalyst_candidates(contracts, catalysts, ofi_data)
            cand_ids = [c["contract_id"] for c in cands]
            self.assertIn(f"{sym}-p-min-accept", cand_ids, f"Delta -0.450 must be accepted for {sym}")
            self.assertIn(f"{sym}-p-max-accept", cand_ids, f"Delta -0.250 must be accepted for {sym}")
            self.assertNotIn(f"{sym}-p-deep-reject", cand_ids, f"Delta -0.451 must be rejected for {sym}")
            self.assertNotIn(f"{sym}-p-shallow-reject", cand_ids, f"Delta -0.249 must be rejected for {sym}")
            self.assertEqual(len(cands), 2, f"Exactly 2 candidates should be accepted for {sym}")

    def test_catalyst_tenor_boundaries(self):
        """
        Verify exact catalyst tenor boundary [0, 7] DTE.
        Boundary tests: -1 (reject), 0 (accept), 7 (accept), 8 (reject).
        """
        catalysts = [{"symbol": "APLD", "sentiment": 0.50}]
        ofi_data = {"APLD": 0.30}
        contracts = [
            {"contract_id": "c-neg-dte", "symbol": "APLD", "option_type": "call", "delta": 0.35, "dte": -1, "ask": 1.0, "bid": 0.9, "mark": 0.95},
            {"contract_id": "c-0-dte", "symbol": "APLD", "option_type": "call", "delta": 0.35, "dte": 0, "ask": 1.0, "bid": 0.9, "mark": 0.95},
            {"contract_id": "c-7-dte", "symbol": "APLD", "option_type": "call", "delta": 0.35, "dte": 7, "ask": 1.0, "bid": 0.9, "mark": 0.95},
            {"contract_id": "c-8-dte", "symbol": "APLD", "option_type": "call", "delta": 0.35, "dte": 8, "ask": 1.0, "bid": 0.9, "mark": 0.95},
        ]
        cands = self.bridge.filter_short_dated_catalyst_candidates(contracts, catalysts, ofi_data)
        cand_ids = [c["contract_id"] for c in cands]
        self.assertIn("c-0-dte", cand_ids)
        self.assertIn("c-7-dte", cand_ids)
        self.assertNotIn("c-neg-dte", cand_ids)
        self.assertNotIn("c-8-dte", cand_ids)
        self.assertEqual(len(cands), 2)

    def test_sentiment_threshold_boundary(self):
        """
        Verify sentiment threshold |s| >= 0.30.
        s = 0.29 -> rejected.
        s = 0.30 -> accepted.
        s = -0.29 -> rejected.
        s = -0.30 -> accepted.
        """
        # Test s = 0.29
        cats = [{"symbol": "APLD", "sentiment": 0.29}]
        ofi = {"APLD": 0.50}
        contracts = [{"contract_id": "c1", "symbol": "APLD", "option_type": "call", "delta": 0.35, "dte": 2, "ask": 1.0, "bid": 0.9, "mark": 0.95}]
        self.assertEqual(len(self.bridge.filter_short_dated_catalyst_candidates(contracts, cats, ofi)), 0)

        # Test s = 0.30
        cats = [{"symbol": "APLD", "sentiment": 0.30}]
        self.assertEqual(len(self.bridge.filter_short_dated_catalyst_candidates(contracts, cats, ofi)), 1)

        # Test s = -0.29
        cats = [{"symbol": "OKLO", "sentiment": -0.29}]
        ofi = {"OKLO": -0.50}
        put_contracts = [{"contract_id": "p1", "symbol": "OKLO", "option_type": "put", "delta": -0.35, "dte": 2, "ask": 1.0, "bid": 0.9, "mark": 0.95}]
        self.assertEqual(len(self.bridge.filter_short_dated_catalyst_candidates(put_contracts, cats, ofi)), 0)

        # Test s = -0.30
        cats = [{"symbol": "OKLO", "sentiment": -0.30}]
        self.assertEqual(len(self.bridge.filter_short_dated_catalyst_candidates(put_contracts, cats, ofi)), 1)

    def test_conflicting_sentiment_and_ofi_rejection(self):
        """
        Verify strict rejection when sentiment and OFI conflict or when OFI is flat (0.0):
        1. s = +0.50, OFI = -0.20 (divergent) -> rejected.
        2. s = +0.50, OFI = 0.0 (no OFI confirmation) -> rejected.
        3. s = -0.50, OFI = +0.20 (divergent) -> rejected.
        4. s = -0.50, OFI = 0.0 (no OFI confirmation) -> rejected.
        Tested across all high-beta names: APLD, OKLO, DJT, SOFI, IONQ.
        """
        for sym in ["APLD", "OKLO", "DJT", "SOFI", "IONQ"]:
            contracts_call = [{"contract_id": f"{sym}-call", "symbol": sym, "option_type": "call", "delta": 0.35, "dte": 3, "ask": 1.0, "bid": 0.9, "mark": 0.95}]
            contracts_put = [{"contract_id": f"{sym}-put", "symbol": sym, "option_type": "put", "delta": -0.35, "dte": 3, "ask": 1.0, "bid": 0.9, "mark": 0.95}]

            # Divergent call
            cats = [{"symbol": sym, "sentiment": 0.50}]
            ofi = {sym: -0.20}
            self.assertEqual(len(self.bridge.filter_short_dated_catalyst_candidates(contracts_call, cats, ofi)), 0, f"Divergent call must be rejected for {sym}")

            # Flat OFI call
            ofi = {sym: 0.0}
            self.assertEqual(len(self.bridge.filter_short_dated_catalyst_candidates(contracts_call, cats, ofi)), 0, f"Flat OFI call must be rejected for {sym}")

            # Divergent put
            cats = [{"symbol": sym, "sentiment": -0.50}]
            ofi = {sym: 0.20}
            self.assertEqual(len(self.bridge.filter_short_dated_catalyst_candidates(contracts_put, cats, ofi)), 0, f"Divergent put must be rejected for {sym}")

            # Flat OFI put
            ofi = {sym: 0.0}
            self.assertEqual(len(self.bridge.filter_short_dated_catalyst_candidates(contracts_put, cats, ofi)), 0, f"Flat OFI put must be rejected for {sym}")

    def test_trend_call_delta_corridor_all_kelly_stocks(self):
        """
        Verify exact delta boundary for trend calls [0.65, 0.85] across all Kelly stocks: LW, CRWD, DIS, WFC.
        Boundary tests: 0.649 (reject), 0.650 (accept), 0.850 (accept), 0.851 (reject).
        """
        kelly_stocks = ["LW", "CRWD", "DIS", "WFC"]
        for sym in kelly_stocks:
            kellys = [{"symbol": sym, "kelly_fraction": 0.30}]
            contracts = [
                {"contract_id": f"{sym}-low-reject", "symbol": sym, "option_type": "call", "delta": 0.649, "dte": 20, "ask": 5.0, "bid": 4.8, "mark": 4.9},
                {"contract_id": f"{sym}-min-accept", "symbol": sym, "option_type": "call", "delta": 0.650, "dte": 20, "ask": 5.0, "bid": 4.8, "mark": 4.9},
                {"contract_id": f"{sym}-max-accept", "symbol": sym, "option_type": "call", "delta": 0.850, "dte": 20, "ask": 5.0, "bid": 4.8, "mark": 4.9},
                {"contract_id": f"{sym}-high-reject", "symbol": sym, "option_type": "call", "delta": 0.851, "dte": 20, "ask": 5.0, "bid": 4.8, "mark": 4.9},
            ]
            cands = self.bridge.filter_medium_dated_trend_candidates(contracts, kellys)
            cand_ids = [c["contract_id"] for c in cands]
            self.assertIn(f"{sym}-min-accept", cand_ids, f"Delta 0.650 must be accepted for {sym}")
            self.assertIn(f"{sym}-max-accept", cand_ids, f"Delta 0.850 must be accepted for {sym}")
            self.assertNotIn(f"{sym}-low-reject", cand_ids, f"Delta 0.649 must be rejected for {sym}")
            self.assertNotIn(f"{sym}-high-reject", cand_ids, f"Delta 0.851 must be rejected for {sym}")
            self.assertEqual(len(cands), 2, f"Exactly 2 candidates should be accepted for {sym}")

    def test_trend_call_tenor_corridor_all_kelly_stocks(self):
        """
        Verify exact tenor corridor [14, 45] DTE across all Kelly stocks: LW, CRWD, DIS, WFC.
        Boundary tests: 13 (reject), 14 (accept), 45 (accept), 46 (reject).
        """
        kelly_stocks = ["LW", "CRWD", "DIS", "WFC"]
        for sym in kelly_stocks:
            kellys = [{"symbol": sym, "kelly_fraction": 0.25}]
            contracts = [
                {"contract_id": f"{sym}-13-reject", "symbol": sym, "option_type": "call", "delta": 0.75, "dte": 13, "ask": 3.0, "bid": 2.9, "mark": 2.95},
                {"contract_id": f"{sym}-14-accept", "symbol": sym, "option_type": "call", "delta": 0.75, "dte": 14, "ask": 3.0, "bid": 2.9, "mark": 2.95},
                {"contract_id": f"{sym}-45-accept", "symbol": sym, "option_type": "call", "delta": 0.75, "dte": 45, "ask": 3.0, "bid": 2.9, "mark": 2.95},
                {"contract_id": f"{sym}-46-reject", "symbol": sym, "option_type": "call", "delta": 0.75, "dte": 46, "ask": 3.0, "bid": 2.9, "mark": 2.95},
            ]
            cands = self.bridge.filter_medium_dated_trend_candidates(contracts, kellys)
            cand_ids = [c["contract_id"] for c in cands]
            self.assertIn(f"{sym}-14-accept", cand_ids, f"DTE 14 must be accepted for {sym}")
            self.assertIn(f"{sym}-45-accept", cand_ids, f"DTE 45 must be accepted for {sym}")
            self.assertNotIn(f"{sym}-13-reject", cand_ids, f"DTE 13 must be rejected for {sym}")
            self.assertNotIn(f"{sym}-46-reject", cand_ids, f"DTE 46 must be rejected for {sym}")
            self.assertEqual(len(cands), 2, f"Exactly 2 candidates should be accepted for {sym}")

    def test_trend_call_negative_and_zero_kelly_all_stocks(self):
        """
        Verify Kelly fraction boundary (f* > 0 required) across all Kelly stocks: LW, CRWD, DIS, WFC.
        f* = 0.00 -> rejected.
        f* = -0.05 -> rejected.
        f* = 0.01 -> accepted.
        """
        for sym in ["LW", "CRWD", "DIS", "WFC"]:
            contract = [{"contract_id": f"{sym}-call", "symbol": sym, "option_type": "call", "delta": 0.75, "dte": 20, "ask": 2.0, "bid": 1.9, "mark": 1.95}]

            # f* = 0.0
            cands = self.bridge.filter_medium_dated_trend_candidates(contract, [{"symbol": sym, "kelly_fraction": 0.0}])
            self.assertEqual(len(cands), 0, f"Kelly fraction 0.0 must be rejected for {sym}")

            # f* = -0.05
            cands = self.bridge.filter_medium_dated_trend_candidates(contract, [{"symbol": sym, "kelly_fraction": -0.05}])
            self.assertEqual(len(cands), 0, f"Kelly fraction -0.05 must be rejected for {sym}")

            # f* = 0.01
            cands = self.bridge.filter_medium_dated_trend_candidates(contract, [{"symbol": sym, "kelly_fraction": 0.01}])
            self.assertEqual(len(cands), 1, f"Kelly fraction 0.01 must be accepted for {sym}")

    def test_deterministic_5_tier_tie_breaking(self):
        """
        Empirically verify 5-tier deterministic sorting:
        Tier 1: Rank Score (descending)
        Tier 2: POP (descending)
        Tier 3: Relative Spread Fraction (ask - bid) / mark (ascending)
        Tier 4: Open Interest (descending)
        Tier 5: Earliest Expiration Date (ascending)
        """
        # Case A: Tier 1 dominance (Higher rank score wins regardless of worse POP, spread, OI, exp)
        cand_a1 = {
            "symbol": "A1", "rank_score": 25.0, "pop": 0.50, "ask": 2.0, "bid": 1.0, "mark": 1.5,
            "open_interest": 100, "expiration_date": "2026-11-20"
        }
        cand_a2 = {
            "symbol": "A2", "rank_score": 20.0, "pop": 0.99, "ask": 1.01, "bid": 1.00, "mark": 1.005,
            "open_interest": 50000, "expiration_date": "2026-10-16"
        }
        sorted_a = self.bridge.sort_candidates_deterministic([cand_a2, cand_a1])
        self.assertEqual(sorted_a[0]["symbol"], "A1")

        # Case B: Tier 2 tie-break (Same rank score, higher POP wins)
        cand_b1 = {
            "symbol": "B1", "rank_score": 20.0, "pop": 0.75, "ask": 2.0, "bid": 1.0, "mark": 1.5,
            "open_interest": 100, "expiration_date": "2026-11-20"
        }
        cand_b2 = {
            "symbol": "B2", "rank_score": 20.0, "pop": 0.65, "ask": 1.05, "bid": 1.00, "mark": 1.025,
            "open_interest": 50000, "expiration_date": "2026-10-16"
        }
        sorted_b = self.bridge.sort_candidates_deterministic([cand_b2, cand_b1])
        self.assertEqual(sorted_b[0]["symbol"], "B1")

        # Case C: Tier 3 tie-break (Same rank score & POP, lower spread fraction wins)
        cand_c1 = {
            "symbol": "C1_tight", "rank_score": 20.0, "pop": 0.70, "ask": 1.05, "bid": 0.95, "mark": 1.00, # spread = 0.10
            "open_interest": 100, "expiration_date": "2026-11-20"
        }
        cand_c2 = {
            "symbol": "C2_wide", "rank_score": 20.0, "pop": 0.70, "ask": 1.20, "bid": 0.80, "mark": 1.00, # spread = 0.40
            "open_interest": 50000, "expiration_date": "2026-10-16"
        }
        sorted_c = self.bridge.sort_candidates_deterministic([cand_c2, cand_c1])
        self.assertEqual(sorted_c[0]["symbol"], "C1_tight")

        # Case D: Tier 4 tie-break (Same score, POP, spread; higher open interest wins)
        cand_d1 = {
            "symbol": "D1_high_oi", "rank_score": 20.0, "pop": 0.70, "ask": 1.05, "bid": 0.95, "mark": 1.00,
            "open_interest": 10000, "expiration_date": "2026-11-20"
        }
        cand_d2 = {
            "symbol": "D2_low_oi", "rank_score": 20.0, "pop": 0.70, "ask": 1.05, "bid": 0.95, "mark": 1.00,
            "open_interest": 500, "expiration_date": "2026-10-16"
        }
        sorted_d = self.bridge.sort_candidates_deterministic([cand_d2, cand_d1])
        self.assertEqual(sorted_d[0]["symbol"], "D1_high_oi")

        # Case E: Tier 5 tie-break (Same score, POP, spread, OI; earlier expiration date wins)
        cand_e1 = {
            "symbol": "E1_early", "rank_score": 20.0, "pop": 0.70, "ask": 1.05, "bid": 0.95, "mark": 1.00,
            "open_interest": 1000, "expiration_date": "2026-10-16"
        }
        cand_e2 = {
            "symbol": "E2_late", "rank_score": 20.0, "pop": 0.70, "ask": 1.05, "bid": 0.95, "mark": 1.00,
            "open_interest": 1000, "expiration_date": "2026-10-23"
        }
        sorted_e = self.bridge.sort_candidates_deterministic([cand_e2, cand_e1])
        self.assertEqual(sorted_e[0]["symbol"], "E1_early")

    def test_scan_and_rank_opportunities_multi_horizon(self):
        """
        Verify scan_and_rank_opportunities correctly unites 0-7 DTE catalyst and 14-45 DTE trend calls,
        ranks them deterministically, and respects top_n cutoff.
        """
        catalysts = [{"symbol": "APLD", "sentiment": 0.60}]
        ofi_data = {"APLD": 0.35}
        kellys = [{"symbol": "CRWD", "kelly_fraction": 0.40}]

        market_data = [
            # Candidate 1: APLD catalyst call (Rank score computed dynamically)
            {"contract_id": "apld-call", "symbol": "APLD", "option_type": "call", "delta": 0.35, "dte": 4, "ask": 1.50, "bid": 1.40, "mark": 1.45, "expected_value": 30.0, "pop": 0.70, "iv_rank": 0.60, "open_interest": 5000, "expiration_date": "2026-10-16"},
            # Candidate 2: CRWD trend call
            {"contract_id": "crwd-call", "symbol": "CRWD", "option_type": "call", "delta": 0.75, "dte": 28, "ask": 8.00, "bid": 7.80, "mark": 7.90, "expected_value": 50.0, "pop": 0.75, "iv_rank": 0.40, "open_interest": 8000, "expiration_date": "2026-11-20"},
            # Candidate 3: Invalid candidate (outside corridors)
            {"contract_id": "invalid-opt", "symbol": "APLD", "option_type": "put", "delta": -0.10, "dte": 4, "ask": 0.50, "bid": 0.40, "mark": 0.45}
        ]

        top_candidates = self.bridge.scan_and_rank_opportunities(
            catalyst_candidates=catalysts,
            kelly_stocks=kellys,
            ofi_data=ofi_data,
            market_data=market_data,
            top_n=2
        )
        self.assertEqual(len(top_candidates), 2)
        top_ids = [c["contract_id"] for c in top_candidates]
        self.assertIn("apld-call", top_ids)
        self.assertIn("crwd-call", top_ids)
        self.assertNotIn("invalid-opt", top_ids)


class TestChallengerQuarterKellySizing(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "challenger_kelly.db")
        self.bridge = Level2OptionsCampaignBridge(db_path=self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_extreme_edge_400_clamped_to_250(self):
        """
        Verify extreme edge scenario: target dollar budget = $400.00 is strictly clamped to $250.00 max.
        Formula setup:
        p = 0.80, b = 2.0 -> edge = 0.80*2 - 0.20 = 1.40.
        f* = 0.25 * (1.40 / 2.0) = 0.175.
        With spendable cash = $2,285.714:
        target dollar budget = 0.175 * 2285.714 = $400.00.
        Clamped budget = min(250.0, 400.0) = $250.00.
        Contract ask = $1.20 ($120.00/contract):
        qty = int(250.0 // 120.0) = 2.
        total_debit = 2 * 120.00 = $240.00 <= $250.00.
        """
        candidate = {
            "pop": 0.80,
            "max_profit": 200.0,
            "max_loss": 100.0,
            "ask": 1.20
        }
        # Available cash = 2500, equity = 2000 (reserve = 100). Spendable = 2400.
        # target_dollar_budget = 0.175 * 2400 = 420.0 > 400.
        approved, qty, total_debit, reason = self.bridge.compute_quarter_kelly_allocation(
            candidate=candidate,
            available_cash=2500.0,
            equity=2000.0
        )
        self.assertTrue(approved, f"Should be approved: {reason}")
        self.assertLessEqual(total_debit, 250.0, f"Debit {total_debit} exceeds $250 clamp")
        self.assertEqual(qty, 2)
        self.assertEqual(total_debit, 240.0)

    def test_small_edge_60_clamped_to_100(self):
        """
        Verify small edge scenario: target dollar budget = $60.00 is strictly clamped to $100.00 min.
        Formula setup:
        p = 0.60, b = 1.0 -> edge = 0.60*1 - 0.40 = 0.20.
        f* = 0.25 * (0.20 / 1.0) = 0.05.
        With spendable cash = $1,200.00:
        target dollar budget = 0.05 * 1200 = $60.00 (< $100.00).
        Clamped budget = max(100.0, min(250.0, 60.0)) = $100.00.
        Contract ask = $0.95 ($95.00/contract):
        qty = max(1, int(100.0 // 95.0)) = 1.
        total_debit = $95.00.
        """
        candidate = {
            "pop": 0.60,
            "max_profit": 100.0,
            "max_loss": 100.0,
            "ask": 0.95
        }
        # Spendable cash = 1260 - 5% of 1200 ($60) = 1200.
        approved, qty, total_debit, reason = self.bridge.compute_quarter_kelly_allocation(
            candidate=candidate,
            available_cash=1260.0,
            equity=1200.0
        )
        self.assertTrue(approved, f"Should be approved: {reason}")
        self.assertLessEqual(total_debit, 250.0)
        self.assertEqual(qty, 1)
        self.assertEqual(total_debit, 95.0)

    def test_zero_and_negative_edge_strictly_rejected(self):
        """
        Verify zero edge (p = 0.50, b = 1.0 -> edge = 0.0) and negative edge (p = 0.40, b = 1.0 -> edge = -0.20):
        Must be strictly rejected with qty = 0, debit = 0.0.
        """
        # Zero edge
        cand_zero = {
            "pop": 0.50,
            "max_profit": 100.0,
            "max_loss": 100.0,
            "ask": 1.00
        }
        approved, qty, debit, reason = self.bridge.compute_quarter_kelly_allocation(
            candidate=cand_zero,
            available_cash=1000.0,
            equity=1000.0
        )
        self.assertFalse(approved)
        self.assertEqual(qty, 0)
        self.assertEqual(debit, 0.0)
        self.assertIn("edge <= 0", reason.lower())

        # Negative edge
        cand_neg = {
            "pop": 0.40,
            "max_profit": 100.0,
            "max_loss": 100.0,
            "ask": 1.00
        }
        approved, qty, debit, reason = self.bridge.compute_quarter_kelly_allocation(
            candidate=cand_neg,
            available_cash=1000.0,
            equity=1000.0
        )
        self.assertFalse(approved)
        self.assertEqual(qty, 0)
        self.assertEqual(debit, 0.0)
        self.assertIn("edge <= 0", reason.lower())

    def test_cash_reserve_buffer_boundary(self):
        """
        Verify 5% cash reserve buffer:
        Spendable cash = max(0, available_cash - cash_reserved - equity * 0.05).
        If equity = $2000, 5% reserve = $100.
        Case 1: available_cash = $199 -> spendable = $99 (< $100 minimum threshold) -> rejected.
        Case 2: available_cash = $200 -> spendable = $100 (= $100 minimum threshold).
                With contract cost = $100 -> approved.
        """
        candidate = {
            "pop": 0.80,
            "max_profit": 200.0,
            "max_loss": 100.0,
            "ask": 1.00 # $100 cost
        }
        # Case 1: $199 cash, $2000 equity (reserve = $100, spendable = $99 < $100)
        approved, qty, debit, reason = self.bridge.compute_quarter_kelly_allocation(
            candidate=candidate,
            available_cash=199.0,
            equity=2000.0
        )
        self.assertFalse(approved, "Should be rejected because spendable cash is $99 < $100")
        self.assertEqual(qty, 0)
        self.assertEqual(debit, 0.0)
        self.assertIn("reserve", reason.lower())

        # Case 2: $200 cash, $2000 equity (reserve = $100, spendable = $100 >= $100)
        approved, qty, debit, reason = self.bridge.compute_quarter_kelly_allocation(
            candidate=candidate,
            available_cash=200.0,
            equity=2000.0
        )
        self.assertTrue(approved, f"Should be approved with spendable cash $100: {reason}")
        self.assertEqual(qty, 1)
        self.assertEqual(debit, 100.0)

    def test_single_contract_cost_exceeding_250_clamp_rejected(self):
        """
        Verify that if single contract cost exceeds the $250.00 upper clamp,
        the trade is rejected even if available cash is plentiful.
        """
        candidate = {
            "pop": 0.85,
            "max_profit": 500.0,
            "max_loss": 200.0,
            "ask": 2.55 # $255.00/contract > $250.00 clamp
        }
        approved, qty, debit, reason = self.bridge.compute_quarter_kelly_allocation(
            candidate=candidate,
            available_cash=5000.0,
            equity=5000.0
        )
        self.assertFalse(approved)
        self.assertEqual(qty, 0)
        self.assertEqual(debit, 0.0)
        self.assertIn("exceeds max $250.00 debit clamp", reason)


if __name__ == "__main__":
    unittest.main()
