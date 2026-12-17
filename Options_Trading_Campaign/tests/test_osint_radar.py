#!/usr/bin/env python3
"""
Unit Test Suite for OSINT & Alternative Data Intelligence Radar.
Part of the Autonomous GPU-accelerated Quantitative Options Trading Campaign.

Tests:
1. OFAC Sanctions / SDN Screening (clean entities vs blocked keywords & vetoes).
2. SEC Form 8-K Atom Stream Parsing (Item 1.05 Cyber, 4.02 Restatement Veto, 5.02 Leadership).
3. USASpending Federal Contract Awards (award ingestion, caching, and drift bias).
4. CISA KEV Catalog & Dark Reading Threat Disclosures (CVE matching, caching, drift penalty).
5. Breaking News RSS Aggregation & Lexical Drift Bias.
6. Live Radar Integration (veto skip logic, OSINT fields in candidates, ASCII table formatting).
7. Master CLI Orchestrator Integration (--osint and --audit dispatch).
"""

from __future__ import annotations

import os
import sys
import json
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

# Ensure campaign root is on sys.path
TEST_DIR = os.path.dirname(os.path.abspath(__file__))
CAMPAIGN_ROOT = os.path.dirname(TEST_DIR)
if CAMPAIGN_ROOT in sys.path:
    sys.path.remove(CAMPAIGN_ROOT)
sys.path.insert(0, CAMPAIGN_ROOT)
sys.modules.pop("osint_radar", None)

from osint_radar import (
    OSINTRadar,
    OSINTReport,
    FederalContractAward,
    SECFiling8K,
    CybersecurityThreat,
    TICKER_NAME_MAP
)
from live_radar_scanner import LiveRadarScanner, format_radar_table
from options_campaign_runner import (
    main,
    audit_osint_subsystem,
    run_osint_mode
)
from rh_options_bridge import RobinhoodOptionsBridge


class TestOFACSanctionsScreening(unittest.TestCase):
    """Validates US Treasury OFAC Specially Designated Nationals screening and veto logic."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_ofac_")
        self.radar = OSINTRadar(cache_dir=self.temp_dir, offline_mode=True)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_clean_entities_not_sanctioned(self):
        """Validates that legitimate trading tickers pass OFAC screening without veto."""
        for ticker in ["SOFI", "HOOD", "PLTR", "F", "CLOV", "MARA"]:
            is_sanctioned, reason = self.radar.check_ofac_sanctions(ticker)
            self.assertFalse(
                is_sanctioned,
                f"Ticker {ticker} false-positively flagged as OFAC sanctioned!"
            )
            self.assertIsNone(reason)

    def test_blocked_entities_vetoed(self):
        """Validates that sanctioned entities or keywords trigger an immediate hard veto."""
        blocked_tickers = ["VTB", "GAZPROM", "SBERBANK", "WAGNER", "ROSNEFT"]
        for ticker in blocked_tickers:
            is_sanctioned, reason = self.radar.check_ofac_sanctions(ticker)
            self.assertTrue(
                is_sanctioned,
                f"Blocked entity {ticker} was NOT caught by OFAC screening!"
            )
            self.assertIsNotNone(reason)

    def test_investigate_ticker_triggers_hard_veto_for_sanctioned_entity(self):
        """Validates that investigate_ticker sets risk_veto=True and blocks trading on sanctioned entity."""
        report = self.radar.investigate_ticker("VTB")
        self.assertTrue(report.risk_veto, "Expected risk_veto=True for sanctioned ticker VTB")
        self.assertIn("CRITICAL", str(report.veto_reason))
        self.assertEqual(report.composite_bias, -3.0)
        self.assertEqual(report.confidence, 1.0)
        self.assertIn("TRADE BLOCKED", report.summary)


class TestSECForm8KParsing(unittest.TestCase):
    """Validates SEC EDGAR Form 8-K Atom feed parsing and material event classification."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_sec8k_")
        self.radar = OSINTRadar(cache_dir=self.temp_dir, offline_mode=True)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_offline_mode_sec_8k_graceful_empty(self):
        """Validates that offline mode returns an empty list without raising network errors."""
        filings = self.radar.check_sec_8k("SOFI")
        self.assertEqual(filings, [])

    def test_item_402_accounting_restatement_triggers_hard_veto(self):
        """Validates that Form 8-K Item 4.02 (Accounting Restatement) triggers an immediate trade veto."""
        restatement_filing = SECFiling8K(
            ticker="XYZ",
            title="8-K: Item 4.02 Non-Reliance on Previously Issued Financial Statements",
            item_codes=["4.02"],
            url="https://sec.gov/xyz",
            timestamp="2026-10-01T12:00:00Z",
            is_restatement=True
        )

        with patch.object(self.radar, "check_sec_8k", return_value=[restatement_filing]):
            report = self.radar.investigate_ticker("XYZ")
            self.assertTrue(report.risk_veto, "Item 4.02 must trigger risk_veto=True")
            self.assertIn("4.02", str(report.veto_reason))
            self.assertEqual(report.composite_bias, -3.0)
            self.assertIn("TRADE BLOCKED", report.summary)

    def test_item_105_cyber_incident_scores_negative_bias(self):
        """Validates that Form 8-K Item 1.05 (Material Cybersecurity Incident) applies negative drift bias."""
        cyber_filing = SECFiling8K(
            ticker="TECH",
            title="8-K: Item 1.05 Material Cybersecurity Incident Disclosed",
            item_codes=["1.05"],
            url="https://sec.gov/tech",
            timestamp="2026-10-01T12:00:00Z",
            is_cyber_incident=True
        )

        with patch.object(self.radar, "check_sec_8k", return_value=[cyber_filing]):
            report = self.radar.investigate_ticker("TECH")
            self.assertFalse(report.risk_veto)
            self.assertLess(report.composite_bias, 0.0, "Cyber incident must induce negative drift bias")


class TestUSASpendingFederalContracts(unittest.TestCase):
    """Validates USASpending.gov contract awards ingestion, caching, and drift bias scoring."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_contracts_")
        self.radar = OSINTRadar(cache_dir=self.temp_dir, offline_mode=True)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_offline_mode_contracts_empty(self):
        """Validates that offline mode returns empty contracts list cleanly."""
        awards = self.radar.check_federal_contracts("PLTR")
        self.assertEqual(awards, [])

    def test_high_value_federal_contracts_boost_drift_bias(self):
        """Validates that >= $50M in federal contract awards drives positive stochastic drift bias (+2.0)."""
        mock_awards = [
            FederalContractAward(
                award_id="CONT-001",
                recipient="Palantir Technologies Inc",
                amount=75_000_000.0,
                agency="Department of Defense",
                description="Project Maven AI Integration Contract",
                date="2026-09-15"
            )
        ]

        with patch.object(self.radar, "check_federal_contracts", return_value=mock_awards):
            report = self.radar.investigate_ticker("PLTR")
            self.assertFalse(report.risk_veto)
            self.assertGreaterEqual(report.composite_bias, 2.0, ">= $50M contracts must boost bias to >= +2.0")
            self.assertEqual(len(report.contracts), 1)
            self.assertIn("Federal contracts awarded: $75,000,000.00", report.summary)


class TestCISAThreatsAndNews(unittest.TestCase):
    """Validates CISA KEV catalog parsing, threat disclosures, and breaking news aggregation."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_cisa_")
        self.radar = OSINTRadar(cache_dir=self.temp_dir, offline_mode=True)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_cisa_kev_threat_matching_penalizes_bias(self):
        """Validates that active CISA KEV zero-days penalize the ticker's composite drift bias."""
        mock_kev = [
            {
                "cveID": "CVE-2026-12345",
                "vendorProject": "Microsoft Corporation",
                "product": "Windows Kernel",
                "vulnerabilityName": "Privilege Escalation Zero-Day",
                "dateAdded": "2026-10-01"
            }
        ]

        self.radar._cisa_kev_cache = mock_kev
        threats = self.radar.check_cisa_cyber_threats("MSFT")
        self.assertEqual(len(threats), 1)
        self.assertEqual(threats[0].cve_id, "CVE-2026-12345")

        report = self.radar.investigate_ticker("MSFT")
        self.assertLess(report.composite_bias, 0.0, "Active CVE must penalize composite drift bias")
        self.assertEqual(len(report.threats), 1)

    def test_news_lexical_bias_scoring(self):
        """Validates that bullish and bearish keywords correctly skew drift bias score."""
        bullish_headlines = [
            {"title": "Palantir Surges as Q3 Earnings Beat Expectations Record Growth", "link": "http://x", "date": "today"},
            {"title": "DoD Awards Major AI Contract Partnership to Palantir", "link": "http://y", "date": "today"}
        ]
        with patch.object(self.radar, "check_breaking_news", return_value=bullish_headlines):
            report_bull = self.radar.investigate_ticker("PLTR")
            self.assertGreater(report_bull.composite_bias, 0.0)

        bearish_headlines = [
            {"title": "SEC Opens Formal Probe and Investigation into Company", "link": "http://x", "date": "today"},
            {"title": "Company Misses Revenue Targets and Slumps on Layoffs Warning", "link": "http://y", "date": "today"}
        ]
        with patch.object(self.radar, "check_breaking_news", return_value=bearish_headlines):
            report_bear = self.radar.investigate_ticker("PLTR")
            self.assertLess(report_bear.composite_bias, 0.0)

    def test_report_export_to_json(self):
        """Validates structured JSON serialization of the complete OSINT investigative dossier."""
        report = self.radar.investigate_ticker("SOFI")
        json_path = self.radar.export_report(report, output_dir=self.temp_dir)
        self.assertTrue(os.path.exists(json_path))

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.assertEqual(data["ticker"], "SOFI")
            self.assertIn("composite_bias", data)
            self.assertIn("risk_veto", data)
            self.assertIn("summary", data)


class TestRadarScannerOSINTIntegration(unittest.TestCase):
    """Validates integration between LiveRadarScanner and OSINTRadar."""

    def setUp(self):
        self.bridge = RobinhoodOptionsBridge(mode="sim")
        self.temp_dir = tempfile.mkdtemp(prefix="test_radar_osint_")
        self.osint_radar = OSINTRadar(cache_dir=self.temp_dir, offline_mode=True)
        self.scanner = LiveRadarScanner(bridge=self.bridge, osint_radar=self.osint_radar)

    def tearDown(self):
        if hasattr(self, "bridge") and hasattr(self.bridge, "close"):
            self.bridge.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_osint_veto_skips_ticker_in_scan(self):
        """Validates that a ticker flagged with risk_veto=True by OSINT is completely skipped by radar scanner."""
        vetoed_report = OSINTReport(
            ticker="SOFI",
            company_name="SoFi Technologies",
            timestamp="2026-10-07T00:00:00Z",
            risk_veto=True,
            veto_reason="CRITICAL: Severe SEC Form 8-K Item 4.02 Accounting Restatement",
            composite_bias=-3.0
        )

        with patch.object(self.osint_radar, "investigate_ticker", return_value=vetoed_report):
            candidates = self.scanner.scan_live_radar(tickers=["SOFI"], min_pop=0.60, top_n=3)
            # Since SOFI is vetoed and is the only ticker, candidates must be empty
            sofi_candidates = [c for c in candidates if c.get("symbol") == "SOFI"]
            self.assertEqual(len(sofi_candidates), 0, "Vetoed ticker SOFI must NOT have any generated candidates!")

    def test_radar_candidates_contain_osint_telemetry_and_table(self):
        """Validates that candidates output by scan_live_radar include OSINT telemetry and appear in table."""
        candidates = self.scanner.scan_live_radar(tickers=["SOFI", "F"], min_pop=0.60, top_n=2)
        self.assertGreater(len(candidates), 0)

        for c in candidates:
            self.assertIn("osint_bias", c)
            self.assertIn("osint_status", c)
            self.assertEqual(c["osint_status"], "APPROVED")

        table_str = format_radar_table(candidates)
        self.assertIn("OSINT", table_str, "ASCII radar table must include OSINT column header")


class TestCLIRunnerOSINTMode(unittest.TestCase):
    """Validates master CLI orchestrator execution of --osint mode and audit integration."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="test_runner_osint_")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_cli_osint_mode_execution(self):
        """Tests programmatic execution of 'options_campaign_runner.py --osint SOFI' returning 0."""
        if os.environ.get("RUN_LIVE_API_TESTS") == "1":
            exit_code = main(["--osint", "SOFI", "--output-dir", self.temp_dir])
        else:
            real_radar_cls = OSINTRadar
            with patch(
                "options_campaign_runner.OSINTRadar",
                side_effect=lambda *a, **kw: real_radar_cls(cache_dir=self.temp_dir, offline_mode=True),
            ):
                exit_code = main(["--osint", "SOFI", "--output-dir", self.temp_dir])
        self.assertEqual(exit_code, 0, f"Expected exit code 0 from --osint SOFI, got {exit_code}")

    def test_audit_osint_subsystem_verification(self):
        """Validates that audit_osint_subsystem returns passed=True with expected telemetry."""
        audit_res = audit_osint_subsystem()
        self.assertTrue(audit_res["passed"], f"OSINT subsystem audit failed: {audit_res['diagnostics']}")
        self.assertIn("OFAC SDN Filter Active", audit_res["diagnostics"])
        self.assertIn("CISA KEV", audit_res["diagnostics"])


if __name__ == "__main__":
    unittest.main()
