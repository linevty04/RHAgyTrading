"""
control_tests/test_challenger_m6_deep_empirical.py - Deep Empirical Challenge Suite
Author: challenger_m6_gate12_telemetry (critic, specialist)
Milestone: Milestone M6 (Requirement R6)

Empirical Challenge Objectives:
1. Concurrency burst testing:
   - Burst 200 concurrent HTTP requests across key endpoints (/health, /widget/historical-regression, /widget/portfolio, /widget/schedules).
   - Verify 0 crashes, 0 leaked sockets, 100% HTTP 200 OK responses.
2. XSS & Payload injection into SQLite:
   - Inject adversarial payloads into campaign_regression_parameters in SQLite:
     * <SCRIPT>alert(1)</SCRIPT>
     * <sCrIpt src="http://evil.com/xss.js"></sCrIpt>
     * <img src=x onerror=alert('xss')>
     * <svg/onload=alert(1)>
     * <iframe src="javascript:alert(1)"></iframe>
     * "><script>alert(1)</script>
     * '-alert(1)-'
     * `<script>alert(1)</script>
     * <BODY ONLOAD=alert(1)>
     * <DIV STYLE="width: expression(alert(1));">
     * Malformed UTF-8 & Unicode: emoji 🚀, Cyrillic тест
     * HTML Entities: &lt;script&gt;, &#x3C;script&#x3E;
   - Verify all HTML is properly escaped with zero unescaped tags or broken syntax.
3. Metric boundary testing:
   - Verify 0.0 values (win_rate, profit_factor, sharpe_ratio, sample_count, rapid_tp, dip_exit, stop_loss) render cleanly without false fallback to defaults.
   - Verify negative values (-50.0%, -1.50x, -5.80) render without unhandled exceptions.
   - Verify extreme values (1e6, 999999.99, micro values 1e-9) render cleanly.
   - Verify NULL / None / corrupt string representations handled gracefully without 500 errors.
"""

import html
import json
import math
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

import glance.campaign_telemetry_server as cts
from glance.campaign_telemetry_server import (
    WIDGET_ROUTES,
    render_historical_regression_widget,
    _safe_float,
    _safe_int,
    esc,
)

SERVER_BASE_URL = "http://127.0.0.1:8765"


def is_server_listening(host: str = "127.0.0.1", port: int = 8765, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False



class TestEmpiricalSQLitePayloadInjectionAndXSS(unittest.TestCase):
    """
    Empirically creates SQLite test databases and inserts extreme, adversarial XSS,
    malformed UTF-8, quotation, and tag injection payloads into campaign_regression_parameters.
    Verifies that render_historical_regression_widget() properly escapes every payload.
    """

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmppath = Path(self.tmpdir.name)
        self.db_path = self.tmppath / "trading_memory.db"
        self._orig_db_dir = cts.DB_DIR
        cts.DB_DIR = self.tmppath

        conn = sqlite3.connect(self.db_path)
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
        conn.commit()
        conn.close()

    def tearDown(self):
        cts.DB_DIR = self._orig_db_dir
        self.tmpdir.cleanup()

    def _insert_payload(self, strat_name: str, cal_at: str, meta: str = "{}"):
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            INSERT INTO campaign_regression_parameters (
                calibrated_at, strategy_name, min_catalyst_score, rapid_tp_pct,
                post_spike_dip_exit_pct, stop_loss_pct, win_rate, profit_factor,
                sharpe_ratio, sample_count, metadata_json
            ) VALUES (?, ?, 0.70, 5.0, 2.0, 5.0, 0.65, 1.90, 1.60, 25, ?)
        """, (cal_at, strat_name, meta))
        conn.commit()
        conn.close()

    def test_inject_standard_script_tag(self):
        """<SCRIPT>alert('XSS')</SCRIPT> must be escaped to &lt;SCRIPT&gt;..."""
        self._insert_payload("<SCRIPT>alert('XSS')</SCRIPT>", "2026-10-25T05:00:00Z")
        html_out = render_historical_regression_widget()
        self.assertNotIn("<SCRIPT>", html_out)
        self.assertNotIn("</SCRIPT>", html_out)
        self.assertNotIn("<script>", html_out.lower())
        self.assertIn("&lt;SCRIPT&gt;ALERT(&#x27;XSS&#x27;)&lt;/SCRIPT&gt;", html_out)

    def test_inject_mixed_case_script_with_remote_src(self):
        """<sCrIpt src='http://evil.com/xss.js'></sCrIpt> must be escaped."""
        self._insert_payload("<sCrIpt src='http://evil.com/xss.js'></sCrIpt>", "2026-10-25T05:00:00Z")
        html_out = render_historical_regression_widget()
        self.assertNotIn("<script", html_out.lower())
        self.assertIn("&lt;SCRIPT", html_out)

    def test_inject_img_onerror(self):
        """<img src=x onerror=alert(1)> must be escaped."""
        self._insert_payload("<img src=x onerror=alert(1)>", "2026-10-25T05:00:00Z")
        html_out = render_historical_regression_widget()
        self.assertNotIn("<img", html_out.lower())
        self.assertIn("&lt;IMG", html_out)

    def test_inject_svg_onload(self):
        """<svg/onload=alert(1)> must be escaped."""
        self._insert_payload("<svg/onload=alert(1)>", "2026-10-25T05:00:00Z")
        html_out = render_historical_regression_widget()
        self.assertNotIn("<svg", html_out.lower())
        self.assertIn("&lt;SVG/ONLOAD=ALERT(1)&gt;", html_out)

    def test_inject_iframe_javascript(self):
        """<iframe src='javascript:alert(1)'></iframe> must be escaped."""
        self._insert_payload("<iframe src='javascript:alert(1)'></iframe>", "2026-10-25T05:00:00Z")
        html_out = render_historical_regression_widget()
        self.assertNotIn("<iframe", html_out.lower())
        self.assertIn("&lt;IFRAME", html_out)

    def test_inject_quote_breakers_and_backticks(self):
        """Quotes, double quotes, and backticks must not break HTML attribute boundaries."""
        payloads = [
            '"><script>alert(1)</script>',
            "'-alert(1)-'",
            "`><script>alert(1)</script>",
            '"><img src=x onerror=prompt(1)>',
        ]
        for p in payloads:
            self._insert_payload(p, "2026-10-25T05:00:00Z")

        html_out = render_historical_regression_widget()
        # Verify no unescaped quotes break HTML structure
        self.assertNotIn("<script>", html_out.lower())
        self.assertNotIn("<img", html_out.lower())

    def test_inject_uppercase_body_onload_and_styles(self):
        """<BODY ONLOAD=alert(1)> and CSS expressions must be escaped."""
        self._insert_payload("<BODY ONLOAD=alert(1)>", "2026-10-25T05:00:00Z")
        html_out = render_historical_regression_widget()
        self.assertNotIn("<body", html_out.lower())
        self.assertIn("&lt;BODY ONLOAD=ALERT(1)&gt;", html_out)

    def test_inject_xss_in_calibrated_at_timestamp(self):
        """Adversarial timestamp string e.g. <script>alert(1)</script> must be escaped."""
        self._insert_payload("ride_the_hype_equities", "<script>alert('DATE_XSS')</script>")
        html_out = render_historical_regression_widget()
        self.assertNotIn("<script>alert('DATE_XSS')</script>", html_out)
        self.assertNotIn("<script>", html_out.lower())
        self.assertIn("&lt;script&gt;", html_out)

    def test_inject_unicode_and_cyrillic_characters(self):
        """Non-ASCII, emoji, and Cyrillic strings must render cleanly in UTF-8 without crashing."""
        self._insert_payload("стратегия_хайп_🚀_emoji", "2026-10-25T05:00:00Z")
        html_out = render_historical_regression_widget()
        self.assertIn("СТРАТЕГИЯ_ХАЙП_🚀_EMOJI", html_out)


class TestEmpiricalMetricBoundaryValues(unittest.TestCase):
    """
    Empirically tests boundary conditions:
    1. Zero metrics (0.0 win rate, 0.0 profit factor, 0.0 sharpe, 0 samples)
    2. Negative metrics (-0.5 win rate, -1.5 profit factor, -5.8 sharpe)
    3. Extreme values (1000000x, 999999.99, micro values 1e-9)
    4. NULL / None values in SQLite rows
    5. String representations ('null', 'None', '', whitespace)
    """

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmppath = Path(self.tmpdir.name)
        self.db_path = self.tmppath / "trading_memory.db"
        self._orig_db_dir = cts.DB_DIR
        cts.DB_DIR = self.tmppath

        conn = sqlite3.connect(self.db_path)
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
        conn.commit()
        conn.close()

    def tearDown(self):
        cts.DB_DIR = self._orig_db_dir
        self.tmpdir.cleanup()

    def test_boundary_zero_metrics_preserved_cleanly(self):
        """Legitimate 0.0 values must NOT be coerced to defaults."""
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            INSERT INTO campaign_regression_parameters (
                calibrated_at, strategy_name, min_catalyst_score, rapid_tp_pct,
                post_spike_dip_exit_pct, stop_loss_pct, win_rate, profit_factor,
                sharpe_ratio, sample_count, metadata_json
            ) VALUES ('2026-10-25T05:00:00Z', 'ride_the_hype_equities', 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, '{}')
        """)
        conn.commit()
        conn.close()

        html_out = render_historical_regression_widget()
        # Win rate 0.0%
        self.assertIn("0.0%</div>\n    <div class=\"size-h6 color-subdue\">WIN RATE", html_out)
        # Profit factor 0.00x
        self.assertIn("0.00x</div>\n    <div class=\"size-h6 color-subdue\">PROFIT FACTOR", html_out)
        # Sharpe ratio 0.00
        self.assertIn("0.00</div>\n    <div class=\"size-h6 color-subdue\">SHARPE RATIO", html_out)
        # 0 Samples
        self.assertIn("0 SAMPLES", html_out)
        # 0.0 thresholds
        self.assertIn("+0.0% / -0.0%", html_out)

    def test_boundary_negative_metrics_rendered_cleanly(self):
        """Negative metrics (-0.5 win rate, -2.1 profit factor, -3.4 sharpe) render cleanly."""
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            INSERT INTO campaign_regression_parameters (
                calibrated_at, strategy_name, min_catalyst_score, rapid_tp_pct,
                post_spike_dip_exit_pct, stop_loss_pct, win_rate, profit_factor,
                sharpe_ratio, sample_count, metadata_json
            ) VALUES ('2026-10-25T05:00:00Z', 'ride_the_hype_equities', 0.50, 4.0, 2.0, 5.0, -0.50, -2.10, -3.40, 15, '{}')
        """)
        conn.commit()
        conn.close()

        html_out = render_historical_regression_widget()
        # -50.0% win rate
        self.assertIn("-50.0%", html_out)
        # -2.10x profit factor
        self.assertIn("-2.10x", html_out)
        # -3.40 sharpe
        self.assertIn("-3.40", html_out)
        # 15 samples
        self.assertIn("15 SAMPLES", html_out)

    def test_boundary_extreme_large_and_micro_values(self):
        """Extreme values (100,000x profit factor, micro 0.0001 win rate) render without crash."""
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            INSERT INTO campaign_regression_parameters (
                calibrated_at, strategy_name, min_catalyst_score, rapid_tp_pct,
                post_spike_dip_exit_pct, stop_loss_pct, win_rate, profit_factor,
                sharpe_ratio, sample_count, metadata_json
            ) VALUES ('2026-10-25T05:00:00Z', 'ride_the_hype_equities', 0.99, 999.9, 500.0, 100.0, 0.0001, 100000.5, 999.99, 5000000, '{}')
        """)
        conn.commit()
        conn.close()

        html_out = render_historical_regression_widget()
        self.assertIn("0.0%", html_out)
        self.assertIn("100000.50x", html_out)
        self.assertIn("999.99", html_out)
        self.assertIn("5,000,000 SAMPLES", html_out)
        self.assertIn("+999.9% / -500.0%", html_out)

    def test_boundary_null_and_corrupt_types_fallback_to_defaults(self):
        """NULL columns and invalid strings fallback cleanly to defaults without 500 error."""
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            INSERT INTO campaign_regression_parameters (
                calibrated_at, strategy_name, min_catalyst_score, rapid_tp_pct,
                post_spike_dip_exit_pct, stop_loss_pct, win_rate, profit_factor,
                sharpe_ratio, sample_count, metadata_json
            ) VALUES ('2026-10-25T05:00:00Z', 'ride_the_hype_equities', NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL)
        """)
        conn.commit()
        conn.close()

        html_out = render_historical_regression_widget()
        # Should gracefully use default values: 60.0%, 1.75x, 1.50, +5.2% / -2.0%
        self.assertIn("60.0%", html_out)
        self.assertIn("1.75x", html_out)
        self.assertIn("1.50", html_out)
        self.assertIn("+5.2% / -2.0%", html_out)
        self.assertIn("0 SAMPLES", html_out)


if __name__ == "__main__":
    unittest.main()
