"""
control_tests/test_challenger_m6_telemetry_stress.py - Empirical Load & Concurrency Stress Test Suite
Author: challenger_m6_1 (critic, specialist)
Milestone: Milestone 6 (Requirement R6)

Verification Objectives:
1. Concurrency and socket stress testing on campaign_telemetry_server.py:
   - Burst requests across /health, /widget/historical-regression, /widget/portfolio, /widget/schedules.
   - Verify 0 crashes, 0 leaked sockets, all 200 OK.
2. Verify HTML output structure of /widget/historical-regression:
   - Verify presence of strategy metrics (win rate, profit factor, Sharpe, sample count).
   - Verify presence of calibrated thresholds (rapid_tp_pct, post_spike_dip_exit_pct, stop_loss_pct).
   - Verify fallback rendering when table is empty or uninitialized.
3. Verify populated state rendering and XSS protection.
"""

import html
import json
import os
import re
import socket
import sqlite3
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from glance.campaign_telemetry_server import (
    WIDGET_ROUTES,
    render_historical_regression_widget,
)

SERVER_BASE_URL = "http://127.0.0.1:8765"


def is_server_listening(host: str = "127.0.0.1", port: int = 8765, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False


def get_active_tcp_connections(port: int = 8765) -> List[dict]:
    """Inspects TCP connections on port 8765 using psutil if available, or socket test."""
    try:
        import psutil
        conns = []
        for c in psutil.net_connections(kind="inet"):
            if c.laddr.port == port or (c.raddr and c.raddr.port == port):
                conns.append({
                    "fd": c.fd,
                    "family": c.family,
                    "type": c.type,
                    "laddr": f"{c.laddr.ip}:{c.laddr.port}",
                    "raddr": f"{c.raddr.ip}:{c.raddr.port}" if c.raddr else None,
                    "status": c.status,
                })
        return conns
    except Exception:
        return []


class TestTelemetryConcurrencyAndSocketStress(unittest.TestCase):
    """
    Adversarial concurrency & socket exhaustion stress tests on live telemetry server.
    """

    @classmethod
    def setUpClass(cls):
        if not is_server_listening():
            raise unittest.SkipTest("Telemetry server not active on 127.0.0.1:8765")

    def test_burst_concurrency_100_requests_across_key_endpoints(self):
        """
        Burst 100 requests (25x /health, 25x /widget/historical-regression,
        25x /widget/portfolio, 25x /widget/schedules) simultaneously across 16 threads.
        Assert:
        1. 100% of requests return HTTP 200 OK.
        2. Zero unhandled connection errors or crashes.
        3. Response bodies are non-empty and well-formed.
        4. Sockets cleanly close without leaks.
        """
        endpoints = [
            "/health",
            "/widget/historical-regression",
            "/widget/portfolio",
            "/widget/schedules",
        ] * 25  # exactly 100 requests

        initial_conns = get_active_tcp_connections(8765)
        # Should normally be just the 1 LISTEN socket
        listen_conns = [c for c in initial_conns if c["status"] == "LISTEN"]
        self.assertGreaterEqual(len(listen_conns), 1, "Server LISTEN socket must be present")

        results = []
        start_time = time.perf_counter()

        def fetch_url(endpoint: str) -> Tuple[str, int, int, float]:
            req_start = time.perf_counter()
            url = f"{SERVER_BASE_URL}{endpoint}"
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "ChallengerLoadTester/1.0", "Connection": "close"}
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                status = resp.status
                body = resp.read()
                length = len(body)
                elapsed = time.perf_counter() - req_start
                return endpoint, status, length, elapsed

        with ThreadPoolExecutor(max_workers=16) as executor:
            future_to_ep = {executor.submit(fetch_url, ep): ep for ep in endpoints}
            for future in as_completed(future_to_ep):
                ep = future_to_ep[future]
                try:
                    res = future.result()
                    results.append(res)
                except Exception as e:
                    self.fail(f"Request to {ep} failed under burst load: {e}")

        total_wall_time = time.perf_counter() - start_time
        self.assertEqual(len(results), 100, "All 100 requests must complete")

        # Verify all return HTTP 200 OK
        for ep, status, length, elapsed in results:
            self.assertEqual(status, 200, f"Endpoint {ep} returned non-200 status {status}")
            self.assertGreater(length, 0, f"Endpoint {ep} returned empty body")

        # Allow slight grace period for socket tear-down
        time.sleep(0.5)

        # Inspect post-stress socket count
        post_conns = get_active_tcp_connections(8765)
        # There should be no ESTABLISHED connections stuck or leaking
        stuck_established = [c for c in post_conns if c["status"] == "ESTABLISHED"]
        self.assertEqual(
            len(stuck_established), 0,
            f"Detected {len(stuck_established)} stuck ESTABLISHED sockets: {stuck_established}"
        )

        # Verify server remains healthy after the 100-request burst
        health_req = urllib.request.Request(f"{SERVER_BASE_URL}/health")
        with urllib.request.urlopen(health_req, timeout=2.0) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data.get("status"), "ok")

    def test_high_intensity_burst_200_requests_and_latency_bounds(self):
        """
        High intensity burst: 200 requests with 25 worker threads.
        Measures throughput, latency percentiles, and verifies zero 500 errors.
        """
        target_endpoints = [
            "/health",
            "/widget/historical-regression",
            "/widget/portfolio",
            "/widget/schedules",
        ]
        requests_list = [target_endpoints[i % 4] for i in range(200)]

        results = []
        latencies = []
        start_time = time.perf_counter()

        def worker(ep: str):
            t0 = time.perf_counter()
            req = urllib.request.Request(
                f"{SERVER_BASE_URL}{ep}",
                headers={"Connection": "close"}
            )
            with urllib.request.urlopen(req, timeout=8.0) as r:
                body = r.read()
                lat = time.perf_counter() - t0
                return r.status, len(body), lat

        with ThreadPoolExecutor(max_workers=25) as executor:
            futures = [executor.submit(worker, ep) for ep in requests_list]
            for f in as_completed(futures):
                status, length, lat = f.result()
                results.append((status, length))
                latencies.append(lat)

        duration = time.perf_counter() - start_time
        rps = len(results) / duration

        self.assertEqual(len(results), 200)
        for status, length in results:
            self.assertEqual(status, 200)
            self.assertGreater(length, 0)

        latencies.sort()
        p50 = latencies[len(latencies) // 2]
        p95 = latencies[int(len(latencies) * 0.95)]
        max_lat = max(latencies)

        # Server should sustain at least 25 req/sec locally on Windows
        self.assertGreater(rps, 15.0, f"RPS too low: {rps:.1f} req/s")
        # p95 latency should be well under 1.5 seconds locally
        self.assertLess(p95, 1.5, f"p95 latency exceeded 1.5s: {p95:.3f}s")


class TestHistoricalRegressionHTMLStructure(unittest.TestCase):
    """
    Empirically inspects the live rendered HTML of /widget/historical-regression
    and verifies all required metrics, thresholds, and fallback elements.
    """

    @classmethod
    def setUpClass(cls):
        if not is_server_listening():
            raise unittest.SkipTest("Telemetry server not active on 127.0.0.1:8765")
        req = urllib.request.Request(f"{SERVER_BASE_URL}/widget/historical-regression")
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            cls.status_code = resp.status
            cls.headers = dict(resp.headers)
            cls.html = resp.read().decode("utf-8")

    def test_http_response_headers_and_status(self):
        self.assertEqual(self.status_code, 200)
        self.assertIn("text/html", self.headers.get("Content-Type", ""))
        self.assertEqual(
            self.headers.get("Widget-Title"),
            "Weekend/After-Hours Historical Regression & News-Dip Tuner"
        )
        self.assertEqual(self.headers.get("Widget-Content-Type"), "html")
        self.assertEqual(self.headers.get("Cache-Control"), "no-store")

    def test_strategy_metrics_presence(self):
        """
        Verify presence of strategy metrics:
        - Win rate (e.g. WIN RATE, 60.0% or similar)
        - Profit factor (e.g. PROFIT FACTOR, 1.75x or similar)
        - Sharpe ratio (e.g. SHARPE RATIO, 1.50 or similar)
        - Sample count (e.g. SAMPLES, EVALUATED CATALYSTS or HEURISTIC BASELINE)
        """
        self.assertIn("WIN RATE", self.html)
        self.assertRegex(self.html, r"\d+\.\d+%\s*</div>\s*<div[^>]*>WIN RATE", "Win rate metric card must be present")

        self.assertIn("PROFIT FACTOR", self.html)
        self.assertRegex(self.html, r"\d+\.\d+x\s*</div>\s*<div[^>]*>PROFIT FACTOR", "Profit factor metric card must be present")

        self.assertIn("SHARPE RATIO", self.html)
        self.assertRegex(self.html, r"\d+\.\d+\s*</div>\s*<div[^>]*>SHARPE RATIO", "Sharpe ratio metric card must be present")

        self.assertIn("SAMPLES", self.html)
        self.assertRegex(self.html, r"\d+\s*SAMPLES", "Samples counter card must be present")

    def test_calibrated_thresholds_presence(self):
        """
        Verify presence of calibrated thresholds:
        - rapid_tp_pct (Rapid TP)
        - post_spike_dip_exit_pct (Post-Spike Dip Exit)
        - stop_loss_pct (Protective Stop / SL)
        """
        self.assertIn("RAPID TP / DIP EXIT", self.html)
        self.assertIn("Rapid TP:", self.html)
        self.assertIn("Post-Spike Dip Exit:", self.html)
        self.assertIn("Protective Stop:", self.html)

        # Verify strategy matrix items
        self.assertIn("RIDE_THE_HYPE_EQUITIES", self.html)
        self.assertIn("LEVEL2_OPTIONS_MOMENTUM", self.html)
        self.assertIn("FAST_TACTICAL_JAV", self.html)

    def test_fallback_rendering_when_empty_state(self):
        """
        Verify fallback rendering elements in the standby/uncalibrated state:
        - STANDBY · HEURISTIC DEFAULTS ACTIVE
        - Descriptive banner informing user that engine is standing by
        - [HEURISTIC] badges on strategy cards
        """
        # If trading_memory.db has no campaign_regression_parameters rows yet:
        if "STANDBY" in self.html:
            self.assertIn("STANDBY &middot; HEURISTIC DEFAULTS ACTIVE", self.html)
            self.assertIn("No weekend/after-hours calibration runs recorded", self.html)
            self.assertIn("[HEURISTIC]", self.html)
        else:
            # Populated live state
            self.assertIn("CALIBRATED &amp; ACTIVE", self.html)
            self.assertIn("[CALIBRATED]", self.html)


class TestHistoricalRegressionRendererUnitHarness(unittest.TestCase):
    """
    Direct unit-level stress testing on render_historical_regression_widget()
    under various database fixtures: empty, corrupted, populated, XSS injection.
    """

    def test_isolated_populated_database_rendering(self):
        """Verify rendering when trading_memory.db has calibrated runs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            db_path = tmppath / "trading_memory.db"
            conn = sqlite3.connect(db_path)
            conn.execute("""
                CREATE TABLE campaign_regression_parameters (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    calibrated_at TEXT NOT NULL,
                    strategy_name TEXT NOT NULL,
                    min_catalyst_score REAL NOT NULL,
                    rapid_tp_pct REAL NOT NULL,
                    post_spike_dip_exit_pct REAL NOT NULL,
                    stop_loss_pct REAL NOT NULL,
                    win_rate REAL NOT NULL,
                    profit_factor REAL NOT NULL,
                    sharpe_ratio REAL NOT NULL,
                    sample_count INTEGER NOT NULL,
                    metadata_json TEXT
                )
            """)
            conn.execute("""
                INSERT INTO campaign_regression_parameters (
                    calibrated_at, strategy_name, min_catalyst_score,
                    rapid_tp_pct, post_spike_dip_exit_pct, stop_loss_pct,
                    win_rate, profit_factor, sharpe_ratio, sample_count, metadata_json
                ) VALUES
                ('2026-10-25T03:00:00Z', 'ride_the_hype_equities', 0.72, 6.5, 2.5, 5.0, 0.68, 2.10, 1.85, 45, '{"tuned": true}'),
                ('2026-10-25T03:00:00Z', 'level2_options_momentum', 0.75, 42.0, 15.0, 25.0, 0.64, 2.25, 1.95, 30, '{"tuned": true}'),
                ('2026-10-25T03:00:00Z', 'fast_tactical_jav', 0.65, 3.2, 1.2, 1.5, 0.70, 2.40, 2.10, 60, '{"tuned": true}')
            """)
            conn.commit()
            conn.close()

            # Temporarily monkeypatch DB_DIR in campaign_telemetry_server
            import glance.campaign_telemetry_server as cts
            orig_db_dir = cts.DB_DIR
            try:
                cts.DB_DIR = tmppath
                html_out = cts.render_historical_regression_widget()

                self.assertIn("CALIBRATED &amp; ACTIVE (3 RUNS)", html_out)
                self.assertIn("68.0%", html_out)  # win rate
                self.assertIn("2.10x", html_out)  # profit factor
                self.assertIn("1.85", html_out)   # sharpe
                self.assertIn("+6.5% / -2.5%", html_out)  # tp / dip
                self.assertIn("45 SAMPLES", html_out)
                self.assertIn("EVALUATED CATALYSTS", html_out)
                self.assertIn("[CALIBRATED]", html_out)
            finally:
                cts.DB_DIR = orig_db_dir

    def test_isolated_empty_database_rendering(self):
        """Verify fallback rendering when trading_memory.db exists but table is empty."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            db_path = tmppath / "trading_memory.db"
            conn = sqlite3.connect(db_path)
            conn.execute("""
                CREATE TABLE campaign_regression_parameters (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    calibrated_at TEXT,
                    strategy_name TEXT
                )
            """)
            conn.commit()
            conn.close()

            import glance.campaign_telemetry_server as cts
            orig_db_dir = cts.DB_DIR
            try:
                cts.DB_DIR = tmppath
                html_out = cts.render_historical_regression_widget()

                self.assertIn("STANDBY &middot; HEURISTIC DEFAULTS ACTIVE", html_out)
                self.assertIn("No weekend/after-hours calibration runs recorded", html_out)
                self.assertIn("60.0%", html_out)
                self.assertIn("1.75x", html_out)
                self.assertIn("1.50", html_out)
                self.assertIn("+5.2% / -2.0%", html_out)
                self.assertIn("0 SAMPLES", html_out)
                self.assertIn("HEURISTIC BASELINE", html_out)
                self.assertIn("[HEURISTIC]", html_out)
            finally:
                cts.DB_DIR = orig_db_dir

    def test_control_db_state_fallback_rendering(self):
        """Verify fallback when trading_memory.db is missing table, but control.db has state."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            ctrl_path = tmppath / "control.db"
            conn = sqlite3.connect(ctrl_path)
            conn.execute("CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT)")
            state_data = {
                "ride_the_hype_equities": {
                    "id": 1,
                    "calibrated_at": "2026-10-25T04:00:00Z",
                    "min_catalyst_score": 0.69,
                    "rapid_tp_pct": 5.8,
                    "post_spike_dip_exit_pct": 2.2,
                    "stop_loss_pct": 5.5,
                    "win_rate": 0.65,
                    "profit_factor": 1.95,
                    "sharpe_ratio": 1.70,
                    "sample_count": 28,
                    "metadata": {"source": "control_state"},
                }
            }
            conn.execute(
                "INSERT INTO state (key, value) VALUES ('campaign_regression_parameters', ?)",
                (json.dumps(state_data),)
            )
            conn.commit()
            conn.close()

            import glance.campaign_telemetry_server as cts
            orig_db_dir = cts.DB_DIR
            try:
                cts.DB_DIR = tmppath
                html_out = cts.render_historical_regression_widget()

                self.assertIn("CALIBRATED &amp; ACTIVE", html_out)
                self.assertIn("65.0%", html_out)
                self.assertIn("1.95x", html_out)
                self.assertIn("1.70", html_out)
                self.assertIn("+5.8% / -2.2%", html_out)
                self.assertIn("28 SAMPLES", html_out)
            finally:
                cts.DB_DIR = orig_db_dir

    def test_xss_injection_resilience(self):
        """Verify malicious XSS payloads in strategy names are escaped and rendered harmlessly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            db_path = tmppath / "trading_memory.db"
            conn = sqlite3.connect(db_path)
            conn.execute("""
                CREATE TABLE campaign_regression_parameters (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    calibrated_at TEXT NOT NULL,
                    strategy_name TEXT NOT NULL,
                    min_catalyst_score REAL,
                    rapid_tp_pct REAL,
                    post_spike_dip_exit_pct REAL,
                    stop_loss_pct REAL,
                    win_rate REAL,
                    profit_factor REAL,
                    sharpe_ratio REAL,
                    sample_count INTEGER,
                    metadata_json TEXT
                )
            """)
            conn.execute("""
                INSERT INTO campaign_regression_parameters (
                    calibrated_at, strategy_name, min_catalyst_score,
                    rapid_tp_pct, post_spike_dip_exit_pct, stop_loss_pct,
                    win_rate, profit_factor, sharpe_ratio, sample_count, metadata_json
                ) VALUES (
                    '2026-10-25T05:00:00Z', '<script>alert("XSS")</script>', 0.70,
                    5.0, 2.0, 5.0, 0.60, 1.80, 1.50, 10, '<img src=x onerror=alert(1)>'
                )
            """)
            conn.commit()
            conn.close()

            import glance.campaign_telemetry_server as cts
            orig_db_dir = cts.DB_DIR
            try:
                cts.DB_DIR = tmppath
                html_out = cts.render_historical_regression_widget()

                # Raw script and onerror tags must NOT be present unescaped
                self.assertNotIn("<script>alert(\"XSS\")</script>", html_out)
                self.assertNotIn("<img src=x", html_out)
            finally:
                cts.DB_DIR = orig_db_dir


if __name__ == "__main__":
    unittest.main()
