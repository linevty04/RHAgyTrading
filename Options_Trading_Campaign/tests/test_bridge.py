#!/usr/bin/env python3
"""
Unit Test Suite for RobinhoodOptionsBridge (Milestone 1).
Tests data contracts, Black-Scholes Greeks, Level 2 OFI,
quote chunking, paper trading, and seamless failover.

Compatible with Python unittest and pytest.
"""

import os
import sys
import json
import time
import uuid
import unittest
import threading
import shutil
from datetime import datetime, timezone
from unittest.mock import patch, MagicMock

# Add campaign directory to path
CAMPAIGN_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if CAMPAIGN_ROOT not in sys.path:
    sys.path.insert(0, CAMPAIGN_ROOT)

from rh_options_bridge import (
    RobinhoodOptionsBridge,
    OptionChain,
    OptionContract,
    OptionQuote,
    OrderBookSnapshot,
    OptionOrderPayload,
    OrderLeg,
    BridgeError,
    BridgeConnectionError,
    BridgeAuthenticationError,
    BridgeOrderValidationError,
    AnalyticalGreeksCalculator,
    OptionDataCache
)

class TestRobinhoodOptionsBridge(unittest.TestCase):
    """Authoritative test suite for RobinhoodOptionsBridge data contracts and protocols."""

    def setUp(self):
        # Use sim mode for fast, deterministic unit test execution
        self.bridge = RobinhoodOptionsBridge(mode="sim")

    def tearDown(self):
        self.bridge.close()

    # -----------------------------------------------------------------------
    # Test Case 1: Chain fetching for target underlyings
    # -----------------------------------------------------------------------
    def test_chain_fetching_target_underlyings(self):
        """Verifies that get_chains returns valid OptionChain instances for SOFI, F, PLTR, CLOV, MARA."""
        target_tickers = ["SOFI", "F", "PLTR", "CLOV", "MARA"]

        for ticker in target_tickers:
            chain = self.bridge.get_chains(ticker)
            self.assertIsInstance(chain, OptionChain, f"Expected OptionChain for {ticker}")
            self.assertEqual(chain.symbol, ticker)
            self.assertTrue(len(chain.chain_id) > 0, "Chain ID must not be empty")
            self.assertIsInstance(chain.expiration_dates, list)
            self.assertGreater(len(chain.expiration_dates), 0, f"No expirations for {ticker}")
            
            # Check expiration dates format YYYY-MM-DD and sorted order
            for exp in chain.expiration_dates:
                # Validates date string parseable
                dt = datetime.strptime(exp, "%Y-%m-%d")
                self.assertIsNotNone(dt)
            self.assertEqual(chain.expiration_dates, sorted(chain.expiration_dates))

            self.assertEqual(chain.trade_value_multiplier, 100.0)
            self.assertTrue(chain.can_open_position)
            self.assertEqual(chain.min_tick_below_cutoff, 0.01)
            self.assertEqual(chain.min_tick_above_cutoff, 0.05)
            self.assertEqual(chain.cutoff_price, 3.00)

            # Test dict compatibility
            chain_dict = chain.to_dict()
            self.assertIn("chain_id", chain_dict)
            self.assertEqual(chain["symbol"], ticker)
            self.assertEqual(chain.get("trade_value_multiplier"), 100.0)

    # -----------------------------------------------------------------------
    # Test Case 2: Contract resolution and Tactical Wheel corridor filtering
    # -----------------------------------------------------------------------
    def test_contract_id_resolution_and_strike_filtering(self):
        """Verifies contract filtering for SOFI and Tactical Wheel strike corridor ($5-$12)."""
        chain = self.bridge.get_chains("SOFI")
        first_exp = chain.expiration_dates[0]

        # 1. Fetch contracts for expiration with strike corridor $5.00 - $12.00
        contracts = self.bridge.get_instruments(
            symbol="SOFI",
            expiration_date=first_exp,
            min_strike=5.0,
            max_strike=12.0
        )
        self.assertGreater(len(contracts), 0, "Should return contracts in $5-$12 range")

        for c in contracts:
            self.assertIsInstance(c, OptionContract)
            self.assertEqual(c.symbol, "SOFI")
            self.assertEqual(c.expiration_date, first_exp)
            self.assertGreaterEqual(c.strike_price, 5.0)
            self.assertLessEqual(c.strike_price, 12.0)
            self.assertEqual(c.tradability, "tradable")
            self.assertEqual(c.state, "active")
            self.assertTrue(c.is_wheel_eligible(5.0, 12.0))
            self.assertGreaterEqual(c.days_to_expiration(), 0)

        # 2. Test option_type filtering
        puts_only = self.bridge.get_instruments(
            symbol="SOFI",
            expiration_date=first_exp,
            option_type="put",
            min_strike=5.0,
            max_strike=12.0
        )
        self.assertGreater(len(puts_only), 0)
        for p in puts_only:
            self.assertEqual(p.option_type, "put")

        calls_only = self.bridge.get_instruments(
            symbol="SOFI",
            expiration_date=first_exp,
            option_type="call",
            min_strike=5.0,
            max_strike=12.0
        )
        self.assertGreater(len(calls_only), 0)
        for c in calls_only:
            self.assertEqual(c.option_type, "call")

        # 3. Test out-of-bounds strike returns empty list without error
        out_of_bounds = self.bridge.get_instruments(
            symbol="SOFI",
            min_strike=100.0,
            max_strike=150.0
        )
        self.assertEqual(out_of_bounds, [])

        # 4. Test dict compatibility
        contract_dict = contracts[0].to_dict()
        self.assertIn("contract_id", contract_dict)
        self.assertEqual(contracts[0]["symbol"], "SOFI")

    # -----------------------------------------------------------------------
    # Test Case 3: Quote parsing and full Greeks presence
    # -----------------------------------------------------------------------
    def test_quote_parsing_and_full_greeks_presence(self):
        """Verifies quotes contain realistic prices and all 5 Black-Scholes Greeks."""
        chain = self.bridge.get_chains("SOFI")
        contracts = self.bridge.get_instruments(symbol="SOFI", expiration_date=chain.expiration_dates[0])
        self.assertGreater(len(contracts), 0)

        contract_ids = [c.contract_id for c in contracts[:6]]
        quotes = self.bridge.get_quotes(contract_ids)
        self.assertEqual(len(quotes), len(contract_ids))

        for quote in quotes:
            self.assertIsInstance(quote, OptionQuote)
            self.assertGreater(quote.bid, 0.0, "Bid price should be positive")
            self.assertGreaterEqual(quote.ask, quote.bid, "Ask must be >= Bid")
            self.assertAlmostEqual(quote.mark, round((quote.bid + quote.ask) / 2.0, 2), delta=0.02)
            self.assertGreater(quote.spread, 0.0, "Spread should be > 0")
            self.assertGreater(quote.spread_bps, 0.0)
            self.assertGreater(quote.implied_volatility, 0.0, "IV must be positive")
            self.assertGreater(quote.open_interest, 0)
            self.assertGreater(quote.volume, 0)

            # Greeks domain bounds
            self.assertTrue(quote.has_valid_greeks(), "Greeks must satisfy mathematical domain bounds")
            self.assertGreaterEqual(quote.gamma, 0.0, "Gamma must be non-negative")
            self.assertLessEqual(quote.theta, 0.0, "Theta must be non-positive for long options")
            self.assertGreaterEqual(quote.vega, 0.0, "Vega must be non-negative")
            self.assertIsInstance(quote.rho, float)

            # Find matching contract to test Delta sign
            matched = next((c for c in contracts if c.contract_id == quote.contract_id), None)
            if matched:
                if matched.option_type == "call":
                    self.assertGreaterEqual(quote.delta, 0.0, "Call delta should be >= 0")
                    self.assertLessEqual(quote.delta, 1.0, "Call delta should be <= 1.0")
                else:
                    self.assertLessEqual(quote.delta, 0.0, "Put delta should be <= 0")
                    self.assertGreaterEqual(quote.delta, -1.0, "Put delta should be >= -1.0")

            # Liquidity check
            self.assertTrue(isinstance(quote.is_liquid(), bool))

            # Dict compatibility
            q_dict = quote.to_dict()
            self.assertIn("contract_id", q_dict)
            self.assertEqual(quote["contract_id"], quote.contract_id)

    # -----------------------------------------------------------------------
    # Test Case 4: Seamless fallback when MCP unavailable or unauthorized (401)
    # -----------------------------------------------------------------------
    def test_seamless_fallback_when_mcp_unavailable_or_revoked(self):
        """Verifies auto mode catches MCP 401/offline without crashing, while live mode raises error."""
        # Test 1: In auto mode with non-existent MCP server or 401 error,
        # bridge must seamlessly fallback to sim mode without uncaught exceptions
        with patch.object(RobinhoodOptionsBridge, "_probe_mcp_server", side_effect=BridgeAuthenticationError("HTTP 401 Unauthorized")):
            auto_bridge = RobinhoodOptionsBridge(mode="auto")
            self.assertEqual(auto_bridge.active_mode, "sim")
            self.assertFalse(auto_bridge.is_live)

            # Querying chains and quotes succeeds via synthetic simulation
            chain = auto_bridge.get_chains("SOFI")
            self.assertEqual(chain.symbol, "SOFI")
            quotes = auto_bridge.get_quotes(["mock-contract-1", "mock-contract-2"])
            self.assertEqual(len(quotes), 2)
            auto_bridge.close()

        # Test 2: In strict live mode with 401 error, bridge raises BridgeAuthenticationError
        with patch.object(RobinhoodOptionsBridge, "_probe_mcp_server", side_effect=BridgeAuthenticationError("HTTP 401 Unauthorized")):
            with self.assertRaises(BridgeAuthenticationError):
                RobinhoodOptionsBridge(mode="live")

        # Test 3: In strict live mode with connection error, bridge raises BridgeConnectionError
        with patch.object(RobinhoodOptionsBridge, "_probe_mcp_server", side_effect=BridgeConnectionError("Connection refused")):
            with self.assertRaises(BridgeConnectionError):
                RobinhoodOptionsBridge(mode="live")

    # -----------------------------------------------------------------------
    # Test Case 5: Level 2 Order Book & Order Flow Imbalance (OFI) Calculation
    # -----------------------------------------------------------------------
    def test_level_2_order_book_and_ofi_calculation(self):
        """Verifies Level 2 order book snapshot and both static and dynamic OFI metrics."""
        book = self.bridge.get_order_book("SOFI")
        self.assertIsInstance(book, OrderBookSnapshot)
        self.assertEqual(book.symbol, "SOFI")
        self.assertEqual(len(book.bids), 5)
        self.assertEqual(len(book.asks), 5)
        self.assertGreater(book.best_bid, 0.0)
        self.assertGreater(book.best_ask, book.best_bid)
        self.assertEqual(book.spread, round(book.best_ask - book.best_bid, 2))

        # 1. Static OFI bounds and behavior
        static_ofi = book.static_ofi()
        self.assertGreaterEqual(static_ofi, -1.0)
        self.assertLessEqual(static_ofi, 1.0)

        # Create bid-heavy synthetic snapshot
        bid_heavy = OrderBookSnapshot(
            symbol="SOFI",
            timestamp=datetime.now(timezone.utc).isoformat(),
            bids=((9.50, 10000.0), (9.49, 8000.0)),
            asks=((9.55, 1000.0), (9.56, 1000.0))
        )
        self.assertGreater(bid_heavy.static_ofi(), 0.5, "Bid-heavy book should yield positive OFI")

        # Create ask-heavy synthetic snapshot
        ask_heavy = OrderBookSnapshot(
            symbol="SOFI",
            timestamp=datetime.now(timezone.utc).isoformat(),
            bids=((9.50, 1000.0), (9.49, 1000.0)),
            asks=((9.55, 10000.0), (9.56, 8000.0))
        )
        self.assertLess(ask_heavy.static_ofi(), -0.5, "Ask-heavy book should yield negative OFI")

        # 2. Dynamic OFI calculation (Cont-Kukanov-Stoikov 2014)
        snap1 = OrderBookSnapshot(
            symbol="SOFI",
            timestamp="2026-10-07T14:30:00Z",
            bids=((9.50, 2000.0), (9.49, 1500.0)),
            asks=((9.55, 2000.0), (9.56, 1500.0))
        )
        # Price increases on bid (bullish flow)
        snap2 = OrderBookSnapshot(
            symbol="SOFI",
            timestamp="2026-10-07T14:30:01Z",
            bids=((9.51, 2500.0), (9.50, 2000.0)),
            asks=((9.55, 1800.0), (9.56, 1500.0))
        )
        dyn_ofi = snap2.compute_dynamic_ofi(snap1)
        self.assertGreater(dyn_ofi, 0.0, "Upward bid price step should produce positive dynamic OFI")
        self.assertLessEqual(dyn_ofi, 1.0)

        # Dict compatibility
        book_dict = book.to_dict()
        self.assertIn("symbol", book_dict)
        self.assertEqual(book["symbol"], "SOFI")

    # -----------------------------------------------------------------------
    # Test Case 6: Batching and quote chunking exceeding 20 instruments
    # -----------------------------------------------------------------------
    def test_quote_chunking_exceeding_20_instruments(self):
        """Verifies that requesting > 20 instruments automatically chunks requests into batches of <= 20."""
        # Generate 45 UUIDs
        mock_ids = [f"mock-uuid-{i}" for i in range(45)]

        # Spy on internal _query_quotes_chunk method
        with patch.object(self.bridge, "_query_quotes_chunk", wraps=self.bridge._query_quotes_chunk) as spy_chunk:
            quotes = self.bridge.get_quotes(mock_ids)
            self.assertEqual(len(quotes), 45)
            # 45 items should result in 3 chunks: 20, 20, 5
            self.assertEqual(spy_chunk.call_count, 3)
            self.assertEqual(len(spy_chunk.call_args_list[0][0][0]), 20)
            self.assertEqual(len(spy_chunk.call_args_list[1][0][0]), 20)
            self.assertEqual(len(spy_chunk.call_args_list[2][0][0]), 5)

    # -----------------------------------------------------------------------
    # Test Case 7: Order payload validation and serialization
    # -----------------------------------------------------------------------
    def test_order_payload_validation_and_serialization(self):
        """Verifies OptionOrderPayload serialization for single-leg and multi-leg orders."""
        # 1. Single-leg Cash-Secured Put payload
        csp_leg = OrderLeg(
            option_id="opt-csp-123",
            side="sell",
            position_effect="open",
            ratio_quantity=1
        )
        csp_payload = OptionOrderPayload(
            account_number="YOUR_RH_ACCOUNT_ID",
            legs=[csp_leg],
            quantity=1,
            price=0.45,
            type="limit",
            direction="credit"  # Direction provided, but should be omitted in single-leg payload
        )
        serialized_csp = csp_payload.to_rh_payload()
        self.assertNotIn("direction", serialized_csp, "Direction must be omitted for single-leg orders")
        self.assertEqual(serialized_csp["quantity"], "1")
        self.assertEqual(serialized_csp["price"], "0.45")
        self.assertEqual(serialized_csp["legs"][0]["side"], "sell")
        self.assertEqual(serialized_csp["legs"][0]["position_effect"], "open")
        self.assertTrue(len(serialized_csp["ref_id"]) > 0)

        # 2. Multi-leg Vertical Bull Put Spread
        leg_short = OrderLeg(option_id="opt-short-put", side="sell", position_effect="open", ratio_quantity=1)
        leg_long = OrderLeg(option_id="opt-long-put", side="buy", position_effect="open", ratio_quantity=1)
        spread_payload = OptionOrderPayload(
            account_number="YOUR_RH_ACCOUNT_ID",
            legs=[leg_short, leg_long],
            quantity=2,
            price=0.25,
            type="limit",
            direction="credit"
        )
        serialized_spread = spread_payload.to_rh_payload()
        self.assertEqual(serialized_spread["direction"], "credit", "Direction must be present for multi-leg")
        self.assertEqual(len(serialized_spread["legs"]), 2)
        self.assertEqual(serialized_spread["quantity"], "2")

        # 3. Invalid order validations
        # Multi-leg missing direction
        invalid_spread = OptionOrderPayload(
            account_number="YOUR_RH_ACCOUNT_ID",
            legs=[leg_short, leg_long],
            quantity=1,
            price=0.25,
            direction=None
        )
        with self.assertRaises(ValueError):
            invalid_spread.to_rh_payload()

        # Zero quantity
        with self.assertRaises(ValueError):
            OptionOrderPayload(account_number="YOUR_RH_ACCOUNT_ID", legs=[csp_leg], quantity=0, price=0.50).validate()

        # Negative price
        with self.assertRaises(ValueError):
            OptionOrderPayload(account_number="YOUR_RH_ACCOUNT_ID", legs=[csp_leg], quantity=1, price=-0.10).validate()

    # -----------------------------------------------------------------------
    # Test Case 8: Paper order review, execution, and collateral management
    # -----------------------------------------------------------------------
    def test_paper_order_review_and_placement(self):
        """Verifies review_order collateral calculations and place_order portfolio impact."""
        self.bridge.reset_paper_account(initial_cash=1000.0)

        # Create Cash-Secured Put on SOFI ($9.00 strike)
        # Required collateral = 100 * $9.00 = $900.00
        chain = self.bridge.get_chains("SOFI")
        puts = self.bridge.get_instruments(
            symbol="SOFI",
            expiration_date=chain.expiration_dates[0],
            option_type="put",
            min_strike=9.0,
            max_strike=9.0
        )
        self.assertGreater(len(puts), 0)
        target_put = puts[0]

        leg = OrderLeg(option_id=target_put.contract_id, side="sell", position_effect="open", ratio_quantity=1)
        payload = OptionOrderPayload(
            account_number="YOUR_RH_ACCOUNT_ID",
            legs=[leg],
            quantity=1,
            price=0.40,
            chain_symbol="SOFI"
        )

        # 1. Review Order
        review = self.bridge.review_order(payload)
        self.assertTrue(review["allowed"])
        self.assertTrue(review["can_place"])
        self.assertEqual(review["collateral_required"], 900.00)
        self.assertEqual(review["estimated_premium"], 40.00)

        # 2. Place Order
        order_res = self.bridge.place_order(payload)
        self.assertEqual(order_res["state"], "filled")
        self.assertEqual(order_res["collateral_locked"], 900.00)
        self.assertEqual(order_res["net_cash_flow"], 40.00)

        # 3. Check Portfolio
        portfolio = self.bridge.get_portfolio()
        # Initial cash $1000 - $900 locked + $40 premium = $140 cash, $900 collateral
        self.assertEqual(portfolio["collateral_locked"], 900.00)
        self.assertEqual(portfolio["cash"], 140.00)
        self.assertEqual(portfolio["total_value"], 1040.00)

        # 4. Check Positions
        positions = self.bridge.get_positions()
        self.assertEqual(len(positions), 1)
        self.assertEqual(positions[0]["option_id"], target_put.contract_id)
        self.assertEqual(positions[0]["quantity"], 1)

        # 5. Placing another order exceeding remaining cash fails
        too_big_payload = OptionOrderPayload(
            account_number="YOUR_RH_ACCOUNT_ID",
            legs=[leg],
            quantity=1,
            price=0.40,
            chain_symbol="SOFI"
        )
        with self.assertRaises(BridgeOrderValidationError):
            self.bridge.place_order(too_big_payload)

    # -----------------------------------------------------------------------
    # Test Case 9: Local data caching, TTL, and atomic writes
    # -----------------------------------------------------------------------
    def test_data_caching_and_atomic_writes(self):
        """Verifies cache write, read, expiry, and atomic replacement inside data_cache/."""
        cache = self.bridge.cache
        test_key = "test_record_123"

        # 1. Set cache record
        test_data = {"symbol": "SOFI", "test_field": 42}
        cache.set("chains", test_key, test_data, ttl_seconds=60, symbol="SOFI")

        # 2. Get cache record
        cached = cache.get("chains", test_key)
        self.assertIsNotNone(cached)
        self.assertEqual(cached["test_field"], 42)

        # 3. Check file exists on disk inside data_cache/chains/
        cache_file = os.path.join(cache.cache_dir, "chains", f"{test_key}.json")
        self.assertTrue(os.path.exists(cache_file))

        # 4. Check envelope format
        with open(cache_file, "r", encoding="utf-8") as f:
            envelope = json.load(f)
        self.assertIn("cached_at", envelope)
        self.assertIn("expires_at", envelope)
        self.assertEqual(envelope["ttl_seconds"], 60)
        self.assertEqual(envelope["data"]["test_field"], 42)

        # 5. Test expired record
        cache.set("chains", "expired_key", test_data, ttl_seconds=-10)
        self.assertIsNone(cache.get("chains", "expired_key"))

        # 6. Test source-filtering to prevent cross-mode cache contamination
        cache.set("chains", "mode_test_key", test_data, ttl_seconds=60, source="sim")
        # Querying with mismatched source returns None (quarantine enforced)
        self.assertIsNone(cache.get("chains", "mode_test_key", source="live"))
        # Querying with matching source returns data
        matched = cache.get("chains", "mode_test_key", source="sim")
        self.assertIsNotNone(matched)
        self.assertEqual(matched["test_field"], 42)
        # Querying without source filter returns data (backward compatibility)
        self.assertIsNotNone(cache.get("chains", "mode_test_key"))

        # 7. Test get_chains partitioned cache key in simulation mode
        sim_chain = self.bridge.get_chains("SOFI")
        sim_cache_file = os.path.join(cache.cache_dir, "chains", "sim_SOFI_chains.json")
        self.assertTrue(os.path.exists(sim_cache_file), "Simulation chains must cache under sim_ namespace")

    # -----------------------------------------------------------------------
    # Test Case 10: Parent directory isolation verification
    # -----------------------------------------------------------------------
    def test_parent_directory_isolation(self):
        """Verifies all paths and bridge operations are strictly confined within Options_Trading_Campaign."""
        self.assertTrue(os.path.abspath(self.bridge.cache_dir).startswith(CAMPAIGN_ROOT))
        self.assertTrue(os.path.abspath(self.bridge.feed.cache.cache_dir).startswith(CAMPAIGN_ROOT))

        # Check logs directory
        log_dir = os.path.dirname(self.bridge.cache_dir)
        self.assertTrue(os.path.exists(os.path.join(CAMPAIGN_ROOT, "logs")))
        self.assertTrue(os.path.exists(os.path.join(CAMPAIGN_ROOT, "data_cache")))

    # -----------------------------------------------------------------------
    # Test Case 11: Unmocked auto-mode and live-mode probe execution
    # -----------------------------------------------------------------------
    def test_unmocked_auto_and_live_probe_execution_no_nameerror(self):
        """
        Verifies unmocked RobinhoodOptionsBridge executes _probe_mcp_server
        without NameError (verifying import subprocess and import threading),
        and safely manages file descriptors without leakage.
        """
        # 1. Unmocked auto mode initialization
        auto_bridge = RobinhoodOptionsBridge(mode="auto")
        try:
            self.assertIn(auto_bridge.active_mode, ("sim", "live"))
            self.assertIn(auto_bridge.is_live, (True, False))
            chain = auto_bridge.get_chains("SOFI")
            self.assertEqual(chain.symbol, "SOFI")
            self.assertGreater(len(chain.expiration_dates), 0)
        finally:
            auto_bridge.close()

        # 2. Unmocked direct invocation of _probe_mcp_server on sim bridge
        bridge = RobinhoodOptionsBridge(mode="sim")
        try:
            try:
                bridge._probe_mcp_server()
                self.assertTrue(bridge.is_live)
            except BridgeAuthenticationError as auth_err:
                self.assertIn("401", str(auth_err))
            except BridgeConnectionError:
                pass
            except NameError as name_err:
                self.fail(f"_probe_mcp_server raised NameError (missing import): {name_err}")
            except Exception as other_err:
                self.fail(f"_probe_mcp_server raised unexpected error: {type(other_err).__name__}: {other_err}")
        finally:
            bridge.close()

    # -----------------------------------------------------------------------
    # Test Case 12: Positional symbol resolution in get_instruments
    # -----------------------------------------------------------------------
    def test_positional_symbol_resolution_in_get_instruments(self):
        """
        Verifies that passing a ticker symbol positionally (get_instruments('SOFI'))
        detects ticker symbol vs UUID, resolves chain_id, and returns all contracts.
        """
        # 1. Positional symbol call
        contracts_pos = self.bridge.get_instruments("SOFI")
        self.assertGreater(len(contracts_pos), 0, "get_instruments('SOFI') must return contracts")
        self.assertEqual(len(contracts_pos), 170)

        # 2. Named symbol call matches positional call
        contracts_named = self.bridge.get_instruments(symbol="SOFI")
        self.assertEqual(len(contracts_pos), len(contracts_named))

        # 3. Explicit chain_id UUID call matches
        chain = self.bridge.get_chains("SOFI")
        contracts_chain = self.bridge.get_instruments(chain_id=chain.chain_id)
        self.assertEqual(len(contracts_pos), len(contracts_chain))

        # 4. Positional symbol call with filtering kwargs
        contracts_filtered = self.bridge.get_instruments("SOFI", min_strike=5.0, max_strike=10.0)
        self.assertGreater(len(contracts_filtered), 0)
        self.assertTrue(all(5.0 <= c.strike_price <= 10.0 for c in contracts_filtered))
        self.assertTrue(all(c.symbol == "SOFI" for c in contracts_filtered))

    # -----------------------------------------------------------------------
    # Test Case 13: Dict subscripting and key access on OrderLeg and OptionOrderPayload
    # -----------------------------------------------------------------------
    def test_dict_subscripting_and_mutation(self):
        """Verifies __getitem__, __setitem__, __contains__, and get() on OrderLeg and OptionOrderPayload."""
        leg = OrderLeg(option_id="opt-123", side="buy", position_effect="open", ratio_quantity=1)
        self.assertEqual(leg["option_id"], "opt-123")
        self.assertEqual(leg["instrument_id"], "opt-123")
        self.assertEqual(leg["side"], "buy")
        self.assertEqual(leg["position_effect"], "open")
        self.assertEqual(leg["ratio_quantity"], 1)
        self.assertIn("option_id", leg)
        self.assertIn("instrument_id", leg)
        self.assertIn("side", leg)
        self.assertNotIn("non_existent", leg)
        self.assertEqual(leg.get("side"), "buy")
        self.assertEqual(leg.get("non_existent", "default"), "default")
        self.assertIsNone(leg.get("non_existent"))

        # Mutation via dict subscripting
        leg["side"] = "sell"
        self.assertEqual(leg.side, "sell")
        self.assertEqual(leg["side"], "sell")

        leg["ratio_quantity"] = 3
        self.assertEqual(leg.ratio_quantity, 3)
        self.assertEqual(leg["ratio_quantity"], 3)

        with self.assertRaises(KeyError):
            _ = leg["unknown_key"]

        with self.assertRaises(KeyError):
            leg["unknown_key"] = 42

        # OptionOrderPayload subscripting
        payload = OptionOrderPayload(account_number="YOUR_RH_ACCOUNT_ID", legs=[leg], quantity=1, price=0.45)
        self.assertEqual(payload["account_number"], "YOUR_RH_ACCOUNT_ID")
        self.assertEqual(payload["quantity"], 1)
        self.assertEqual(payload["price"], 0.45)
        self.assertEqual(payload["legs"], [leg])
        self.assertIn("account_number", payload)
        self.assertIn("price", payload)
        self.assertNotIn("unknown_key", payload)
        self.assertEqual(payload.get("price"), 0.45)
        self.assertEqual(payload.get("unknown_key", "fallback"), "fallback")

        # Mutation via dict subscripting
        payload["price"] = 0.65
        self.assertEqual(payload.price, 0.65)
        self.assertEqual(payload["price"], 0.65)

        payload["quantity"] = 5
        self.assertEqual(payload.quantity, 5)
        self.assertEqual(payload["quantity"], 5)

        p_dict = payload.to_dict()
        self.assertEqual(p_dict["account_number"], "YOUR_RH_ACCOUNT_ID")
        self.assertEqual(p_dict["price"], 0.65)
        self.assertEqual(p_dict["quantity"], 5)

        with self.assertRaises(KeyError):
            _ = payload["unknown_key"]

        with self.assertRaises(KeyError):
            payload["unknown_key"] = 123

    # -----------------------------------------------------------------------
    # Test Case 14: Rejection of invalid leg ratios, sides, and directions (negative collateral defense)
    # -----------------------------------------------------------------------
    def test_rejection_of_invalid_parameters_and_negative_collateral_shield(self):
        """Verifies strict validation rules and prevention of negative collateral exploit."""
        # Empty option_id
        with self.assertRaises(BridgeOrderValidationError):
            OrderLeg("", "buy", "open", 1)
        with self.assertRaises(BridgeOrderValidationError):
            OrderLeg("   ", "buy", "open", 1)

        # Invalid side
        with self.assertRaises(BridgeOrderValidationError):
            OrderLeg("opt-1", "hold", "open", 1)
        with self.assertRaises(BridgeOrderValidationError):
            OrderLeg("opt-1", "neutral", "open", 1)

        # Invalid position effect
        with self.assertRaises(BridgeOrderValidationError):
            OrderLeg("opt-1", "buy", "liquidate", 1)
        with self.assertRaises(BridgeOrderValidationError):
            OrderLeg("opt-1", "buy", "exercise", 1)

        # Invalid ratio_quantity (<= 0 or non-int or bool)
        with self.assertRaises(BridgeOrderValidationError):
            OrderLeg("opt-1", "buy", "open", 0)
        with self.assertRaises(BridgeOrderValidationError):
            OrderLeg("opt-1", "buy", "open", -1)
        with self.assertRaises(BridgeOrderValidationError):
            OrderLeg("opt-1", "buy", "open", -5)
        with self.assertRaises(BridgeOrderValidationError):
            OrderLeg("opt-1", "buy", "open", True)

        # Rejection during mutation
        leg = OrderLeg("opt-1", "buy", "open", 1)
        with self.assertRaises(BridgeOrderValidationError):
            leg["ratio_quantity"] = 0
        with self.assertRaises(BridgeOrderValidationError):
            leg["ratio_quantity"] = -2
        with self.assertRaises(BridgeOrderValidationError):
            leg["side"] = "invalid_side"
        with self.assertRaises(BridgeOrderValidationError):
            leg["position_effect"] = "invalid_effect"

        # Multi-leg direction validation
        leg1 = OrderLeg("opt-1", "sell", "open", 1)
        leg2 = OrderLeg("opt-2", "buy", "open", 1)

        # Multi-leg missing direction
        payload_no_dir = OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg1, leg2], 1, 0.50, direction=None)
        with self.assertRaises(BridgeOrderValidationError):
            payload_no_dir.validate()

        # Multi-leg invalid direction
        payload_bad_dir = OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg1, leg2], 1, 0.50, direction="invalid")
        with self.assertRaises(BridgeOrderValidationError):
            payload_bad_dir.validate()

        # Multi-leg non-limit type
        payload_bad_type = OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg1, leg2], 1, 0.50, type="market", direction="credit")
        with self.assertRaises(BridgeOrderValidationError):
            payload_bad_type.validate()

        # Valid multi-leg credit/debit
        payload_valid_credit = OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg1, leg2], 1, 0.50, direction="credit")
        payload_valid_credit.validate()
        self.assertEqual(payload_valid_credit["direction"], "credit")

        payload_valid_debit = OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg1, leg2], 1, 0.50, direction="debit")
        payload_valid_debit.validate()
        self.assertEqual(payload_valid_debit["direction"], "debit")

        # Negative collateral exploit attempt via bridge.place_order with raw dict
        self.bridge.reset_paper_account(initial_cash=1000.0)
        with self.assertRaises(BridgeOrderValidationError):
            self.bridge.place_order({
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "legs": [{"option_id": "opt-1", "side": "sell", "position_effect": "open", "ratio_quantity": -1}],
                "quantity": 1,
                "price": 0.50
            })

        # Verify portfolio collateral and cash was not manipulated
        portfolio = self.bridge.get_portfolio()
        self.assertEqual(portfolio["cash"], 1000.0)
        self.assertEqual(portfolio["collateral_locked"], 0.0)

        # Case-insensitivity normalization & collateral lock bypass defense
        leg_upper = OrderLeg("opt-1", "SELL", "OPEN", 1)
        self.assertEqual(leg_upper.side, "sell")
        self.assertEqual(leg_upper.position_effect, "open")

        payload_upper = OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg1, leg2], 1, 0.50, direction="CREDIT")
        payload_upper.validate()
        self.assertEqual(payload_upper.direction, "credit")

        coerced = self.bridge._coerce_payload({
            "legs": [{"option_id": "opt-1", "side": "SELL", "position_effect": "OPEN"}],
            "direction": "CREDIT"
        })
        self.assertEqual(coerced.direction, "credit")
        self.assertEqual(coerced.legs[0].side, "sell")
        self.assertEqual(coerced.legs[0].position_effect, "open")

        # Uppercase order execution strictly locks full collateral ($900.0 on $9.0 put)
        c_put = self.bridge.get_instruments(symbol="SOFI", option_type="put", min_strike=9.0, max_strike=9.0)[0]
        self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [OrderLeg(c_put.contract_id, "SELL", "OPEN", 1)], 1, 0.40, chain_symbol="SOFI"))
        p_lock = self.bridge.get_portfolio()
        self.assertEqual(p_lock["collateral_locked"], 900.0, "Uppercase SELL/OPEN must strictly lock 100% collateral")
        self.assertEqual(p_lock["cash"], 140.0)

    # -----------------------------------------------------------------------
    # Test Case 15: Position closing, position netting, and collateral release in PaperBroker
    # -----------------------------------------------------------------------
    def test_paper_broker_position_closing_and_collateral_release(self):
        """Verifies full and partial position netting and collateral release on position_effect == 'close'."""
        self.bridge.reset_paper_account(initial_cash=1000.0)
        c = self.bridge.get_instruments(symbol="SOFI", option_type="put", min_strike=9.0, max_strike=9.0)[0]

        # 1. Open CSP ($9.00 strike, 1 contract at $0.40 credit)
        leg_open = OrderLeg(c.contract_id, "sell", "open", 1)
        open_res = self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_open], 1, 0.40, chain_symbol="SOFI"))
        self.assertEqual(open_res["state"], "filled")

        p1 = self.bridge.get_portfolio()
        pos1 = self.bridge.get_positions()
        self.assertEqual(p1["collateral_locked"], 900.00)
        self.assertEqual(p1["cash"], 140.00)
        self.assertEqual(len(pos1), 1)
        self.assertEqual(pos1[0]["quantity"], 1)

        # 2. Buy to close 1 CSP at $0.20 debit (Harvest 50% profit)
        leg_close = OrderLeg(c.contract_id, "buy", "close", 1)
        close_res = self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_close], 1, 0.20, chain_symbol="SOFI"))
        self.assertEqual(close_res["state"], "filled")

        p2 = self.bridge.get_portfolio()
        pos2 = self.bridge.get_positions()
        # Initial cash $1000 + $40 credit - $20 debit = $1020 cash, $0 locked collateral
        self.assertEqual(p2["collateral_locked"], 0.00)
        self.assertEqual(p2["cash"], 1020.00)
        self.assertEqual(p2["total_value"], 1020.00)
        self.assertEqual(len(pos2), 0)

        # 3. Partial closing test
        self.bridge.reset_paper_account(initial_cash=2000.0)
        self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_open], 2, 0.40, chain_symbol="SOFI"))
        p_partial_open = self.bridge.get_portfolio()
        self.assertEqual(p_partial_open["collateral_locked"], 1800.00)
        self.assertEqual(p_partial_open["cash"], 280.00)

        # Close 1 of 2 contracts
        self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_close], 1, 0.20, chain_symbol="SOFI"))
        p_partial_close = self.bridge.get_portfolio()
        pos_partial = self.bridge.get_positions()
        self.assertEqual(p_partial_close["collateral_locked"], 900.00)
        self.assertEqual(p_partial_close["cash"], 1160.00)
        self.assertEqual(len(pos_partial), 1)
        self.assertEqual(pos_partial[0]["quantity"], 1)

        # 4. Reject closing non-existent position
        self.bridge.reset_paper_account(initial_cash=1000.0)
        with self.assertRaises(BridgeOrderValidationError):
            self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_close], 1, 0.20, chain_symbol="SOFI"))

        # 5. Reject wrong-side closing (e.g. attempting 'sell to close' on a short put)
        self.bridge.reset_paper_account(initial_cash=1000.0)
        self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_open], 1, 0.40, chain_symbol="SOFI"))
        leg_wrong_close = OrderLeg(c.contract_id, "sell", "close", 1)
        with self.assertRaises(BridgeOrderValidationError) as cm:
            self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_wrong_close], 1, 0.20, chain_symbol="SOFI"))
        self.assertIn("no matching opposing buy position", str(cm.exception))
        # Verify position is intact and collateral was not stranded
        p_wrong = self.bridge.get_portfolio()
        pos_wrong = self.bridge.get_positions()
        self.assertEqual(len(pos_wrong), 1)
        self.assertEqual(p_wrong["collateral_locked"], 900.0)

        # 6. Verify uppercase 'BUY' and 'CLOSE' cleanly releases collateral and closes position
        leg_upper_close = OrderLeg(c.contract_id, "BUY", "CLOSE", 1)
        close_upper_res = self.bridge.place_order(OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_upper_close], 1, 0.20, chain_symbol="SOFI"))
        self.assertEqual(close_upper_res["state"], "filled")
        p_upper = self.bridge.get_portfolio()
        pos_upper = self.bridge.get_positions()
        self.assertEqual(p_upper["collateral_locked"], 0.0)
        self.assertEqual(p_upper["cash"], 1020.0)
        self.assertEqual(len(pos_upper), 0)

    # -----------------------------------------------------------------------
    # Test Case 16: Thread-safe cache concurrency and Windows retry backoff
    # -----------------------------------------------------------------------
    def test_option_data_cache_concurrency_and_retry(self):
        """Verifies multi-threaded concurrency safety and Windows NTFS lock retry handling."""
        cache_dir = os.path.join(CAMPAIGN_ROOT, "data_cache", "test_unit_concurrency")
        cache = OptionDataCache(cache_dir=cache_dir)
        errors = []

        # 1. Multi-threaded simultaneous reads and writes
        def worker(w_id):
            try:
                for i in range(20):
                    k = f"key_{w_id % 3}"
                    cache.set("chains", k, {"thread": w_id, "iter": i}, ttl_seconds=60)
                    val = cache.get("chains", k)
                    if val is not None:
                        self.assertIn("thread", val)
            except Exception as ex:
                errors.append(ex)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(errors), 0, f"Concurrent cache thread errors: {errors}")

        # 2. Windows retry backoff verification on transient lock contention
        orig_replace = os.replace
        call_count = [0]

        def mock_replace(src, dst):
            call_count[0] += 1
            if call_count[0] < 3:
                raise PermissionError("[WinError 5] Access is denied")
            return orig_replace(src, dst)

        with patch("os.replace", side_effect=mock_replace):
            cache.set("chains", "retry_test_key", {"status": "success"})
            self.assertEqual(call_count[0], 3)
            val = cache.get("chains", "retry_test_key")
            self.assertIsNotNone(val)
            self.assertEqual(val["status"], "success")

        # Cleanup test directory
        if os.path.exists(cache_dir):
            shutil.rmtree(cache_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
