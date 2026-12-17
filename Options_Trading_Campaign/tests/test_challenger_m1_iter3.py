#!/usr/bin/env python3
"""
Empirical Challenger Test Suite for Milestone 1 Iteration 3
Specifically testing:
1. Bidirectional Cross-Mode Isolation:
   - Sim -> Live -> Sim transitions across target underlyings (SOFI, F, PLTR, CLOV, MARA)
   - Cross-mode foreign chain_id injection (passing sim UUID to live mode, live UUID to sim mode)
2. Cache Partitioning:
   - On-disk file verification with sim_ and live_ prefixes
   - Source tag envelope verification
3. High-Concurrency Stress & Thread-Safety:
   - 32 threads, simultaneous readers and writers, hot-key contention, atomic replace integrity
   - Orphaned temp file detection
"""

import os
import sys
import time
import json
import uuid
import shutil
import threading
import unittest

CAMPAIGN_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if CAMPAIGN_ROOT not in sys.path:
    sys.path.insert(0, CAMPAIGN_ROOT)

from rh_options_bridge import (
    RobinhoodOptionsBridge,
    OptionDataCache,
    OptionChain,
    OptionContract,
    NAMESPACE_OPTIONS
)

TARGET_SYMBOLS = ["SOFI", "F", "PLTR", "CLOV", "MARA"]

class ChallengerIter3CrossModeTests(unittest.TestCase):

    def setUp(self):
        self.cache_dir = os.path.join(CAMPAIGN_ROOT, "data_cache")

    def test_01_sim_then_live_isolation_all_symbols(self):
        """Verify that sim mode followed by live mode NEVER causes live get_instruments to return 0."""
        print("\n[CHALLENGER 1] Testing Sim -> Live isolation across target symbols...")
        # Step 1: Initialize Sim Bridge and populate sim cache
        sim_bridge = RobinhoodOptionsBridge(mode="sim")
        sim_chains = {}
        sim_counts = {}
        try:
            for sym in TARGET_SYMBOLS:
                chain = sim_bridge.get_chains(sym)
                contracts = sim_bridge.get_instruments(sym)
                self.assertGreater(len(contracts), 0, f"Sim mode returned 0 contracts for {sym}")
                sim_chains[sym] = chain.chain_id
                sim_counts[sym] = len(contracts)
                print(f"  Sim {sym}: chain_id={chain.chain_id[:8]}... contracts={len(contracts)}")
        finally:
            sim_bridge.close()

        # Step 2: Initialize Live Bridge and verify live get_instruments returns contracts
        live_bridge = RobinhoodOptionsBridge(mode="live")
        try:
            for sym in TARGET_SYMBOLS:
                live_chain = live_bridge.get_chains(sym)
                live_contracts = live_bridge.get_instruments(sym)
                # Live mode must return contracts (>0)
                self.assertGreater(
                    len(live_contracts), 0,
                    f"CRITICAL: Live get_instruments returned 0 contracts for {sym} after sim mode cached!"
                )
                # Verify that live chain id is NOT the synthetic UUID
                synth_uuid = str(uuid.uuid5(NAMESPACE_OPTIONS, f"CHAIN:{sym}"))
                self.assertNotEqual(
                    live_chain.chain_id, synth_uuid,
                    f"CRITICAL: Live chain for {sym} received synthetic UUID {synth_uuid}"
                )
                print(f"  Live {sym}: chain_id={live_chain.chain_id[:8]}... contracts={len(live_contracts)} (synthetic check: PASS)")
        finally:
            live_bridge.close()

    def test_02_live_then_sim_isolation_all_symbols(self):
        """Verify that live mode followed by sim mode NEVER causes sim get_instruments to return 0."""
        print("\n[CHALLENGER 2] Testing Live -> Sim isolation across target symbols...")
        # Step 1: Initialize Live Bridge and query
        live_bridge = RobinhoodOptionsBridge(mode="live")
        live_chains = {}
        try:
            for sym in TARGET_SYMBOLS:
                chain = live_bridge.get_chains(sym)
                contracts = live_bridge.get_instruments(sym)
                self.assertGreater(len(contracts), 0, f"Live returned 0 contracts for {sym}")
                live_chains[sym] = chain.chain_id
        finally:
            live_bridge.close()

        # Step 2: Initialize Sim Bridge and verify sim get_instruments returns contracts
        sim_bridge = RobinhoodOptionsBridge(mode="sim")
        try:
            for sym in TARGET_SYMBOLS:
                sim_chain = sim_bridge.get_chains(sym)
                sim_contracts = sim_bridge.get_instruments(sym)
                self.assertGreater(
                    len(sim_contracts), 0,
                    f"CRITICAL: Sim get_instruments returned 0 contracts for {sym} after live mode cached!"
                )
                # Verify sim chain is synthetic
                synth_uuid = str(uuid.uuid5(NAMESPACE_OPTIONS, f"CHAIN:{sym}"))
                self.assertEqual(
                    sim_chain.chain_id, synth_uuid,
                    f"CRITICAL: Sim chain for {sym} did not have expected synthetic UUID {synth_uuid}"
                )
                print(f"  Sim {sym}: chain_id={sim_chain.chain_id[:8]}... contracts={len(sim_contracts)} (expected synth: PASS)")
        finally:
            sim_bridge.close()

    def test_03_foreign_uuid_injection_defense(self):
        """Directly pass synthetic UUID to live get_instruments and live UUID to sim get_instruments."""
        print("\n[CHALLENGER 3] Testing foreign UUID cross-injection defense...")
        live_bridge = RobinhoodOptionsBridge(mode="live")
        sim_bridge = RobinhoodOptionsBridge(mode="sim")
        try:
            for sym in ["SOFI", "PLTR"]:
                synth_uuid = str(uuid.uuid5(NAMESPACE_OPTIONS, f"CHAIN:{sym}"))
                # Passing synthetic UUID positionally to live bridge:
                # Should detect synthetic UUID and query cleanly or safely handle without returning 0 contracts
                live_res = live_bridge.get_instruments(chain_id=synth_uuid, symbol=sym)
                self.assertGreater(
                    len(live_res), 0,
                    f"CRITICAL: Live get_instruments returned 0 when synthetic UUID passed for {sym}"
                )

                # Passing live UUID to sim bridge:
                live_chain = live_bridge.get_chains(sym)
                sim_res = sim_bridge.get_instruments(chain_id=live_chain.chain_id, symbol=sym)
                self.assertGreater(
                    len(sim_res), 0,
                    f"CRITICAL: Sim get_instruments returned 0 when live UUID passed for {sym}"
                )
                print(f"  Cross-injection for {sym}: Live with synth UUID -> {len(live_res)} contracts; Sim with live UUID -> {len(sim_res)} contracts.")
        finally:
            live_bridge.close()
            sim_bridge.close()

    def test_04_on_disk_cache_partition_inspection(self):
        """Empirically inspect on-disk json files inside data_cache/chains/ for partitioning and integrity."""
        print("\n[CHALLENGER 4] Inspecting on-disk cache files in data_cache/chains/...")
        chains_dir = os.path.join(self.cache_dir, "chains")
        self.assertTrue(os.path.isdir(chains_dir), f"Directory {chains_dir} does not exist")

        files = os.listdir(chains_dir)
        print(f"  Found {len(files)} files in {chains_dir}")

        for sym in TARGET_SYMBOLS:
            sim_file = f"sim_{sym}_chains.json"
            live_file = f"live_{sym}_chains.json"

            # Check sim file
            self.assertIn(sim_file, files, f"Missing {sim_file}")
            sim_path = os.path.join(chains_dir, sim_file)
            with open(sim_path, "r", encoding="utf-8") as f:
                sim_data = json.load(f)
            self.assertEqual(sim_data.get("source"), "sim", f"{sim_file} source is not 'sim'")
            self.assertEqual(sim_data.get("symbol"), sym, f"{sim_file} symbol mismatch")
            synth_uuid = str(uuid.uuid5(NAMESPACE_OPTIONS, f"CHAIN:{sym}"))
            self.assertEqual(sim_data["data"]["chain_id"], synth_uuid, f"{sim_file} chain_id mismatch")

            # Check live file
            self.assertIn(live_file, files, f"Missing {live_file}")
            live_path = os.path.join(chains_dir, live_file)
            with open(live_path, "r", encoding="utf-8") as f:
                live_data = json.load(f)
            self.assertEqual(live_data.get("source"), "live", f"{live_file} source is not 'live'")
            self.assertEqual(live_data.get("symbol"), sym, f"{live_file} symbol mismatch")
            # Live chain_id should be distinct from synth_uuid
            self.assertNotEqual(live_data["data"]["chain_id"], synth_uuid, f"{live_file} chain_id is synthetic!")
            print(f"  Verified partition for {sym}: sim file (synth={synth_uuid[:8]}) & live file (live={live_data['data']['chain_id'][:8]})")

    def test_05_high_concurrency_32_threads_stress(self):
        """Stress test 32 concurrent threads aggressively reading/writing/updating the cache."""
        print("\n[CHALLENGER 5] Testing 32 concurrent threads on cache...")
        stress_dir = os.path.join(self.cache_dir, "challenger_concurrency_32")
        cache = OptionDataCache(cache_dir=stress_dir)
        errors = []
        thread_count = 32
        ops_per_thread = 50

        def runner(tid: int):
            try:
                for i in range(ops_per_thread):
                    key = f"partition_key_{tid % 8}"
                    # Alternating mode sources
                    src = "sim" if (tid % 2 == 0) else "live"
                    payload = {
                        "writer_tid": tid,
                        "op_idx": i,
                        "timestamp": time.time(),
                        "arr": list(range(20))
                    }
                    cache.set("chains", key, payload, ttl_seconds=600, source=src)
                    
                    # Read with source check
                    read_back = cache.get("chains", key, source=src)
                    if read_back is not None:
                        if not isinstance(read_back, dict) or "writer_tid" not in read_back:
                            raise ValueError(f"Corrupt readback: {read_back}")
                    
                    # Read with intentional wrong source
                    wrong_src = "live" if src == "sim" else "sim"
                    # May or may not return None depending on if another thread overwrote it with wrong_src
                    _ = cache.get("chains", key, source=wrong_src)
            except Exception as e:
                errors.append((tid, e))

        threads = [threading.Thread(target=runner, args=(t,)) for t in range(thread_count)]
        t0 = time.time()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        dur = time.time() - t0

        print(f"  32 threads performed {thread_count * ops_per_thread} operations in {dur:.3f}s with {len(errors)} errors.")
        self.assertEqual(len(errors), 0, f"Concurrency errors encountered: {errors}")

        # Check for orphan .tmp files
        for cat in ["chains", "instruments", "quotes", "fixtures"]:
            cat_dir = os.path.join(stress_dir, cat)
            if os.path.exists(cat_dir):
                tmp_files = [f for f in os.listdir(cat_dir) if f.endswith(".tmp")]
                self.assertEqual(len(tmp_files), 0, f"Found orphan .tmp files in {cat}: {tmp_files}")

        # Cleanup
        shutil.rmtree(stress_dir, ignore_errors=True)
        print("  Concurrency test cleanly completed without data corruption or orphan files.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
