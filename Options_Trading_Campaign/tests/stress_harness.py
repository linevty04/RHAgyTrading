#!/usr/bin/env python3
"""
Empirical Adversarial Stress Test Harness for RobinhoodOptionsBridge (Milestone 1).
Authored by challenger_m1_iter2_2 to rigorously probe:
1. Unmocked Live and Auto Probe Execution & File Descriptor / Process Safety
2. High-Concurrency Multi-Threaded Cache Reads and Writes (10-20 threads) on Windows NTFS
3. Positional Symbol Resolution across all target underlyings (SOFI, F, PLTR, CLOV, MARA)
4. Exploit Defense, Dataclass Dict Subscripting, and PaperBroker Collateral Netting
"""

import os
import sys
import time
import json
import uuid
import shutil
import threading
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

# Ensure campaign root is in sys.path
CAMPAIGN_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if CAMPAIGN_ROOT not in sys.path:
    sys.path.insert(0, CAMPAIGN_ROOT)

from rh_options_bridge import (
    RobinhoodOptionsBridge,
    OptionChain,
    OptionContract,
    OptionQuote,
    OrderLeg,
    OptionOrderPayload,
    OptionDataCache,
    BridgeError,
    BridgeConnectionError,
    BridgeAuthenticationError,
    BridgeOrderValidationError,
    LOG_FILE_PATH
)


class EmpiricalChallengerStressTests(unittest.TestCase):
    """Rigorous empirical stress test suite."""

    # =========================================================================
    # 1. UNMOCKED PROBE EXECUTION & PROCESS / FD SAFETY
    # =========================================================================

    def test_01_unmocked_auto_mode_no_nameerror(self):
        """Verify unmocked auto-mode instantiation: subprocess imports resolve, no NameError."""
        print("\n[STRESS 1A] Testing unmocked auto-mode initialization...")
        bridge = RobinhoodOptionsBridge(mode="auto")
        try:
            self.assertIn(bridge.active_mode, ("sim", "live"))
            self.assertIsInstance(bridge.is_live, bool)
            chain = bridge.get_chains("SOFI")
            self.assertEqual(chain.symbol, "SOFI")
            self.assertGreater(len(chain.expiration_dates), 0)
            print(f"  -> Auto mode successfully initialized: active_mode={bridge.active_mode}, is_live={bridge.is_live}")
        finally:
            bridge.close()

    def test_02_unmocked_direct_probe_invocation(self):
        """Directly invoke _probe_mcp_server unmocked on a sim bridge: verify subprocess resolution & exception types."""
        print("\n[STRESS 1B] Testing unmocked _probe_mcp_server execution...")
        bridge = RobinhoodOptionsBridge(mode="sim")
        try:
            try:
                bridge._probe_mcp_server()
                print("  -> Probe succeeded with live server connection!")
                self.assertTrue(bridge.is_live)
            except BridgeAuthenticationError as auth_err:
                print(f"  -> Probe cleanly raised BridgeAuthenticationError as expected: {auth_err}")
                self.assertIn("401", str(auth_err))
            except BridgeConnectionError as conn_err:
                print(f"  -> Probe cleanly raised BridgeConnectionError as expected: {conn_err}")
            except NameError as name_err:
                self.fail(f"CRITICAL REGRESSION: _probe_mcp_server raised NameError: {name_err}")
            except Exception as other_err:
                self.fail(f"CRITICAL REGRESSION: unexpected exception type: {type(other_err).__name__}: {other_err}")
        finally:
            bridge.close()

    def test_03_unmocked_live_mode_behavior(self):
        """Verify unmocked live mode instantiation: raises proper domain error or connects, no NameError or crash."""
        print("\n[STRESS 1C] Testing unmocked live-mode initialization...")
        try:
            live_bridge = RobinhoodOptionsBridge(mode="live")
            print("  -> Live mode connected successfully.")
            self.assertTrue(live_bridge.is_live)
            live_bridge.close()
        except BridgeAuthenticationError as auth_err:
            print(f"  -> Live mode caught expected authentication barrier: {auth_err}")
            self.assertTrue(True)
        except BridgeConnectionError as conn_err:
            print(f"  -> Live mode caught connection error: {conn_err}")
            self.assertTrue(True)
        except NameError as name_err:
            self.fail(f"CRITICAL REGRESSION: Live mode failed with NameError: {name_err}")
        except Exception as unhandled:
            self.fail(f"CRITICAL REGRESSION: Unhandled exception on live mode: {type(unhandled).__name__}: {unhandled}")

    # =========================================================================
    # 2. HIGH-CONCURRENCY MULTI-THREADED CACHE STRESS (10+ THREADS)
    # =========================================================================

    def test_04_high_concurrency_multi_key_cache_reads_writes(self):
        """Stress test with 16 concurrent threads reading and writing across 4 shared keys for 50 iterations each."""
        print("\n[STRESS 2A] Testing 16 concurrent threads on 4 shared cache keys (800 ops)...")
        stress_cache_dir = os.path.join(CAMPAIGN_ROOT, "data_cache", "challenger_stress_multi_key")
        cache = OptionDataCache(cache_dir=stress_cache_dir)
        errors = []
        thread_count = 16
        iterations_per_thread = 50

        def worker(tid: int):
            try:
                for i in range(iterations_per_thread):
                    key = f"chain_key_{tid % 4}"
                    payload = {
                        "thread_id": tid,
                        "iteration": i,
                        "timestamp": time.time(),
                        "payload": [f"item_{x}" for x in range(10)]
                    }
                    cache.set("chains", key, payload, ttl_seconds=300)
                    retrieved = cache.get("chains", key)
                    if retrieved is not None:
                        if not isinstance(retrieved, dict) or "thread_id" not in retrieved:
                            raise ValueError(f"Corrupted cache read: {retrieved}")
            except Exception as exc:
                errors.append((tid, exc))

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(thread_count)]
        start_t = time.time()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        elapsed = time.time() - start_t

        print(f"  -> 16 threads completed 800 read/write operations in {elapsed:.3f}s with {len(errors)} errors.")
        self.assertEqual(len(errors), 0, f"Concurrent multi-key cache errors detected: {errors}")

        # Cleanup
        if os.path.exists(stress_cache_dir):
            shutil.rmtree(stress_cache_dir, ignore_errors=True)

    def test_05_high_concurrency_single_hot_key_contention(self):
        """Stress test 20 concurrent threads hammering ONE SINGLE shared cache key (600 ops) simultaneously."""
        print("\n[STRESS 2B] Testing 20 concurrent threads hammering ONE SINGLE cache key (600 ops)...")
        stress_cache_dir = os.path.join(CAMPAIGN_ROOT, "data_cache", "challenger_stress_hot_key")
        cache = OptionDataCache(cache_dir=stress_cache_dir)
        errors = []
        thread_count = 20
        iterations_per_thread = 30
        hot_key = "hot_contention_chain"

        def worker(tid: int):
            try:
                for i in range(iterations_per_thread):
                    payload = {
                        "writer_tid": tid,
                        "seq": i,
                        "matrix": [[1, 2, 3], [4, 5, 6]]
                    }
                    cache.set("chains", hot_key, payload, ttl_seconds=600)
                    data = cache.get("chains", hot_key)
                    if data is not None:
                        if not isinstance(data, dict) or "writer_tid" not in data:
                            raise ValueError(f"Corrupt read on hot key: {data}")
            except Exception as exc:
                errors.append((tid, exc))

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(thread_count)]
        start_t = time.time()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        elapsed = time.time() - start_t

        print(f"  -> 20 threads completed 600 single-key ops in {elapsed:.3f}s with {len(errors)} errors.")
        self.assertEqual(len(errors), 0, f"Hot key contention errors: {errors}")

        # Verify final key content is valid
        final_val = cache.get("chains", hot_key)
        self.assertIsNotNone(final_val)
        self.assertIn("writer_tid", final_val)
        self.assertEqual(final_val["matrix"], [[1, 2, 3], [4, 5, 6]])

        # Cleanup
        if os.path.exists(stress_cache_dir):
            shutil.rmtree(stress_cache_dir, ignore_errors=True)

    def test_06_simulated_winerror_5_retry_and_orphan_cleanup(self):
        """Verify Windows [WinError 5] exponential backoff retries and temporary file cleanup."""
        print("\n[STRESS 2C] Testing simulated WinError 5 retry backoff and temp file cleanup...")
        stress_cache_dir = os.path.join(CAMPAIGN_ROOT, "data_cache", "challenger_stress_winerror")
        cache = OptionDataCache(cache_dir=stress_cache_dir)

        # 1. Simulate 4 transient failures then success on 5th try
        orig_replace = os.replace
        attempts = [0]

        def flaky_replace(src, dst):
            attempts[0] += 1
            if attempts[0] <= 4:
                raise PermissionError("[WinError 5] Access is denied")
            return orig_replace(src, dst)

        with patch("os.replace", side_effect=flaky_replace):
            cache.set("quotes", "test_retry_key", {"price": 10.50})
            self.assertEqual(attempts[0], 5)
            val = cache.get("quotes", "test_retry_key")
            self.assertIsNotNone(val)
            self.assertEqual(val["price"], 10.50)

        # 2. Simulate complete failure (exceeding max 5 retries): verify error raised and orphan .tmp cleaned up
        def always_fail_replace(src, dst):
            raise PermissionError("[WinError 5] Access is denied")

        with patch("os.replace", side_effect=always_fail_replace):
            # OptionDataCache catches and logs error, does not crash caller
            cache.set("quotes", "fatal_retry_key", {"price": 99.99})

        # Verify no orphan .tmp files left in quotes directory
        quotes_dir = os.path.join(stress_cache_dir, "quotes")
        tmp_files = [f for f in os.listdir(quotes_dir) if f.endswith(".tmp")]
        self.assertEqual(len(tmp_files), 0, f"Found orphan temp files: {tmp_files}")

        # Cleanup
        if os.path.exists(stress_cache_dir):
            shutil.rmtree(stress_cache_dir, ignore_errors=True)

    # =========================================================================
    # 3. POSITIONAL SYMBOL RESOLUTION (SOFI, F, PLTR, CLOV, MARA)
    # =========================================================================

    def test_07_positional_symbol_resolution_all_target_underlyings(self):
        """Verify positional symbol resolution for SOFI, F, PLTR, CLOV, MARA in get_instruments."""
        print("\n[STRESS 3A] Testing positional symbol resolution for all 5 target underlyings...")
        bridge = RobinhoodOptionsBridge(mode="sim")
        try:
            target_tickers = ["SOFI", "F", "PLTR", "CLOV", "MARA"]

            for ticker in target_tickers:
                # 1. Positional symbol resolution
                contracts_pos = bridge.get_instruments(ticker)
                self.assertIsInstance(contracts_pos, list)
                self.assertGreater(len(contracts_pos), 0, f"Empty contracts for positional {ticker}")

                # 2. Named symbol resolution
                contracts_named = bridge.get_instruments(symbol=ticker)
                self.assertEqual(len(contracts_pos), len(contracts_named), f"Mismatch for {ticker}: pos vs named")

                # 3. Explicit chain_id UUID resolution
                chain = bridge.get_chains(ticker)
                contracts_uuid = bridge.get_instruments(chain_id=chain.chain_id)
                self.assertEqual(len(contracts_pos), len(contracts_uuid), f"Mismatch for {ticker}: pos vs uuid")

                # 4. Check contract properties
                for c in contracts_pos:
                    self.assertEqual(c.symbol, ticker)
                    self.assertEqual(c.chain_id, chain.chain_id)
                    self.assertIn(c.option_type, ("call", "put"))
                    self.assertGreater(c.strike_price, 0.0)

                print(f"  -> {ticker}: Successfully resolved {len(contracts_pos)} contracts across pos/named/uuid.")
        finally:
            bridge.close()

    def test_08_symbol_resolution_edge_cases(self):
        """Verify lowercase, whitespace, and filter combinations with positional symbol."""
        print("\n[STRESS 3B] Testing symbol case, whitespace, and filter combinations...")
        bridge = RobinhoodOptionsBridge(mode="sim")
        try:
            # Lowercase and whitespace
            c_sofi_lower = bridge.get_instruments("  sofi  ")
            self.assertEqual(len(c_sofi_lower), 170)

            c_pltr_lower = bridge.get_instruments("pltr")
            self.assertGreater(len(c_pltr_lower), 0)

            # Positional symbol with strike filter
            c_mara_filtered = bridge.get_instruments("MARA", min_strike=15.0, max_strike=20.0, option_type="put")
            self.assertGreater(len(c_mara_filtered), 0)
            self.assertTrue(all(15.0 <= c.strike_price <= 20.0 for c in c_mara_filtered))
            self.assertTrue(all(c.option_type == "put" for c in c_mara_filtered))
            self.assertTrue(all(c.symbol == "MARA" for c in c_mara_filtered))
            print("  -> Case-insensitivity, whitespace trimming, and strike filters verified successfully.")
        finally:
            bridge.close()

    # =========================================================================
    # 4. EXPLOIT DEFENSE & PAPERBROKER COLLATERAL NETTING STRESS
    # =========================================================================

    def test_09_exploit_defense_and_dataclass_dict_subscripting(self):
        """Stress test OrderLeg and OptionOrderPayload dict interface, mutation, and exploit barriers."""
        print("\n[STRESS 4A] Testing negative collateral exploit barriers & dict subscripting...")
        # 1. Invalid leg values must raise BridgeOrderValidationError
        invalid_cases = [
            {"option_id": "opt1", "side": "buy", "position_effect": "open", "ratio_quantity": 0},
            {"option_id": "opt1", "side": "buy", "position_effect": "open", "ratio_quantity": -1},
            {"option_id": "opt1", "side": "buy", "position_effect": "open", "ratio_quantity": -99},
            {"option_id": "opt1", "side": "buy", "position_effect": "open", "ratio_quantity": 1.5},
            {"option_id": "opt1", "side": "buy", "position_effect": "open", "ratio_quantity": True},
            {"option_id": "opt1", "side": "sell", "position_effect": "illegal_effect", "ratio_quantity": 1},
            {"option_id": "opt1", "side": "illegal_side", "position_effect": "open", "ratio_quantity": 1},
            {"option_id": "", "side": "buy", "position_effect": "open", "ratio_quantity": 1},
        ]
        for idx, case in enumerate(invalid_cases):
            with self.assertRaises(BridgeOrderValidationError, msg=f"Case {idx} did not raise: {case}"):
                OrderLeg(**case)

        # 2. Dict subscript mutation attacks
        leg = OrderLeg("opt-valid", "buy", "open", 1)
        self.assertEqual(leg["instrument_id"], "opt-valid")
        self.assertEqual(leg["option_id"], "opt-valid")
        self.assertEqual(leg["side"], "buy")
        self.assertEqual(leg.get("position_effect"), "open")

        with self.assertRaises(BridgeOrderValidationError):
            leg["ratio_quantity"] = -1
        with self.assertRaises(BridgeOrderValidationError):
            leg["side"] = "malicious_side"
        with self.assertRaises(BridgeOrderValidationError):
            leg["position_effect"] = "corrupt_effect"

        # 3. Raw dictionary injection via bridge.place_order
        bridge = RobinhoodOptionsBridge(mode="sim")
        try:
            bridge.reset_paper_account(initial_cash=1000.0)
            exploit_payload = {
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "legs": [{"option_id": "opt-test", "side": "sell", "position_effect": "open", "ratio_quantity": -5}],
                "quantity": 1,
                "price": 0.50
            }
            with self.assertRaises(BridgeOrderValidationError):
                bridge.place_order(exploit_payload)

            p = bridge.get_portfolio()
            self.assertEqual(p["cash"], 1000.0)
            self.assertEqual(p["collateral_locked"], 0.0)
            print("  -> Exploit injection and dict subscript mutation rejected reliably.")
        finally:
            bridge.close()

    def test_10_paperbroker_position_netting_and_overclose_defense(self):
        """Stress test PaperBroker position closing, collateral release, and over-close rejection."""
        print("\n[STRESS 4B] Testing PaperBroker position closing, collateral release, and over-closing...")
        bridge = RobinhoodOptionsBridge(mode="sim")
        try:
            bridge.reset_paper_account(initial_cash=1000.0)
            c = bridge.get_instruments(symbol="SOFI", option_type="put", min_strike=9.0, max_strike=9.0)[0]

            # 1. Reject closing when no position exists
            leg_close = OrderLeg(c.contract_id, "buy", "close", 1)
            payload_close = OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_close], 1, 0.20, chain_symbol="SOFI")
            with self.assertRaises(BridgeOrderValidationError):
                bridge.place_order(payload_close)

            # 2. Open 2 short puts ($9.00 strike, $0.40 credit each = $80 credit, $1800 collateral locked)
            bridge.reset_paper_account(initial_cash=2000.0)
            leg_open = OrderLeg(c.contract_id, "sell", "open", 1)
            payload_open = OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_open], 2, 0.40, chain_symbol="SOFI")
            res_open = bridge.place_order(payload_open)
            self.assertEqual(res_open["state"], "filled")

            p_after_open = bridge.get_portfolio()
            self.assertEqual(p_after_open["collateral_locked"], 1800.0)
            self.assertEqual(p_after_open["cash"], 280.0)  # 2000 - 1800 locked + 80 premium

            # 3. Attempt over-closing (try to close 3 contracts when holding only 2)
            payload_overclose = OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_close], 3, 0.20, chain_symbol="SOFI")
            with self.assertRaises(BridgeOrderValidationError):
                bridge.place_order(payload_overclose)

            # 4. Close 1 contract (partial close): verify $900 collateral unlocked
            payload_close_1 = OptionOrderPayload("YOUR_RH_ACCOUNT_ID", [leg_close], 1, 0.20, chain_symbol="SOFI")
            res_close_1 = bridge.place_order(payload_close_1)
            self.assertEqual(res_close_1["state"], "filled")

            p_after_close_1 = bridge.get_portfolio()
            # Collateral drops by 900 -> 900 remaining
            self.assertEqual(p_after_close_1["collateral_locked"], 900.0)
            # Cash increases by 900 collateral release - 20 debit = +880 -> 280 + 880 = 1160
            self.assertEqual(p_after_close_1["cash"], 1160.0)

            # 5. Close remaining 1 contract: verify complete collateral unlock and 0 positions
            res_close_2 = bridge.place_order(payload_close_1)
            self.assertEqual(res_close_2["state"], "filled")

            p_final = bridge.get_portfolio()
            self.assertEqual(p_final["collateral_locked"], 0.0)
            # Cash: 1160 + 900 - 20 = 2040 (2000 initial + 80 received - 40 paid = +40 net profit)
            self.assertEqual(p_final["cash"], 2040.0)
            self.assertEqual(len(bridge.get_positions()), 0)
            print("  -> Collateral unlocking, cash reconciliation, and over-close defenses verified successfully.")
        finally:
            bridge.close()

    # =========================================================================
    # 5. EMPIRICAL BUG REPRODUCTION: CROSS-MODE CACHE CONTAMINATION
    # =========================================================================

    def test_11_empirical_bug_reproduction_cross_mode_cache_contamination(self):
        """
        EMPIRICAL BUG REPRODUCTION:
        Demonstrates that running in sim mode (or unit tests) contaminates the shared
        cache with synthetic chain UUIDs. When live mode subsequently runs, get_chains()
        blindly loads the synthetic chain, and get_instruments() passes the synthetic UUID
        to Robinhood's live API alongside chain_symbol.
        Result: Robinhood live API returns 0 contracts instead of real market contracts!
        """
        print("\n[STRESS 5A] EMPIRICALLY REPRODUCING CROSS-MODE CACHE CONTAMINATION BUG...")
        # Step 1: Sim mode caches synthetic chain
        sim_bridge = RobinhoodOptionsBridge(mode="sim")
        try:
            sim_chain = sim_bridge.get_chains("SOFI")
            sim_contracts = sim_bridge.get_instruments("SOFI")
            self.assertEqual(len(sim_contracts), 170)
            print(f"  [Step 1] Sim mode cached chain_id: {sim_chain.chain_id} (contracts: {len(sim_contracts)})")
        finally:
            sim_bridge.close()

        # Step 2: Live mode connects to real Robinhood MCP server
        live_bridge = RobinhoodOptionsBridge(mode="live")
        try:
            live_chain = live_bridge.get_chains("SOFI")
            print(f"  [Step 2] Live mode get_chains returned chain_id: {live_chain.chain_id}")

            # Bug Check A: Did live mode read the sim cache?
            read_sim_cache = (live_chain.chain_id == sim_chain.chain_id)
            print(f"  [Step 2] Live mode read synthetic sim cache? {read_sim_cache}")

            # Step 3: Fetch instruments in live mode
            live_instruments = live_bridge.get_instruments("SOFI")
            print(f"  [Step 3] live_bridge.get_instruments('SOFI') returned: {len(live_instruments)} contracts")

            # Check what Robinhood live API actually returns when queried cleanly by symbol alone
            clean_res = live_bridge._send_raw_jsonrpc({
                "jsonrpc": "2.0",
                "id": 8888,
                "method": "tools/call",
                "params": {"name": "get_option_instruments", "arguments": {"chain_symbol": "SOFI", "state": "active"}}
            })
            clean_data = live_bridge._extract_result_data(clean_res["result"])
            clean_count = len(clean_data.get("instruments", []))
            print(f"  [Step 3] Direct unpolluted query by chain_symbol alone returns: {clean_count} contracts")

            # EMPIRICAL ASSERTION: Live mode MUST return live instruments (> 0) matching market reality.
            # On current implementation, this assertion FAILS with 0 != 100 because of synthetic UUID injection.
            self.assertGreater(
                len(live_instruments), 0,
                f"CRITICAL BUG: live_bridge.get_instruments('SOFI') returned 0 contracts due to synthetic chain_id "
                f"'{sim_chain.chain_id}' injected from sim cache! Direct query returned {clean_count} contracts."
            )
        finally:
            live_bridge.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

