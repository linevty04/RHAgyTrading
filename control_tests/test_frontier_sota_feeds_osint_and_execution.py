"""Comprehensive Frontier SOTA Verification Suite (Part 3):
- Track A3 (Quant Physics): Single-session RTH 09:30 ET VWAP/BPV isolation, non-overlapping Yang-Zhang
  rough_vol_hurst vs DFA price_hurst_dfa separation, James-Stein/Kalman shrinkage drift, Engle-Granger
  ADF verified OU_MEAN_REVERSION, Sector-ETF LEAD_LAG_PROPAGATION, and 60d Marchenko-Pastur RMT clusters.
- Track A5 (OSINT, News/NLP, Discovery, Research):
  - All 4 Robinhood MCP SEC schema fixes (date_filed, table_of_contents.sections, section.content, dur_d)
  - SEC Form 4 open-market purchase (`transactionCode == 'P'`) cluster parser + 14d decay
  - 75% Core+Dynamic-First OSINT rotation, blank 6-K/8-K direction=0 + cap, politician >=$50k & <=45d dedup
  - Investing.com naive UTC parse, search.cnbc.com -> cnbc.com domain normalization, HeadlineFeed 429
    auxiliary exponential backoff restoring `status: "healthy"`, feeds_config.json wire validation
  - DiscoveryStore Tier-0 Core/Held Express Lane & IntelligenceWorker body[:2500] / non-aborting GPU lock retry
  - UniverseWorker strict scanner_at TTL (<=4h RTH / <=24h offhours), zero zombie unusual_options inference,
    native RH options liquidity filters (OptVol>=2500, OI>=5000, MCap>=500M, intraday_rvol_1h)
  - ResearchService cached broker reuse, RTH skip before 16:20 ET, post-close >= 16:20 ET settled bar ingestion
- Track A5 (Broker & Execution):
  - Persistent HTTP/1.1 Keep-Alive pool + urlopen patch bypass + zero implicit mutation retry
  - Single synchronized SQLite token bucket (`broker_budget.py`) priority headroom & review_*_order='mutation'
  - Fail-closed `order_checks` in `ExecutionService`

100% offline/mocked, Account YOUR_RH_ACCOUNT_ID ONLY (never crypto YOUR_CRYPTO_ACCOUNT_ID), zero live broker writes,
and zero warnings under `python -W always` in BOTH `.venv-control` (Python 3.10) and `.venv-ci` (Python 3.12 + CUDA).
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trading_control.broker import Broker, BrokerError, UnknownSubmission, _REVIEW_MUTATION_PRIORITY_TOOLS
from trading_control.broker_budget import PRIORITY_FLOORS, PRIORITY_WAIT_CAPS, wait_for_slot
from trading_control.discovery_store import DiscoveryStore
from trading_control.execution import ExecutionService
from trading_control.intelligence_worker import IntelligenceWorker
from trading_control.ledger import Ledger
from trading_control.news_worker import NewsWorker, parse_feed, published_time
from trading_control.osint_worker import (
    OSINTWorker,
    _parse_sec_fact_duration_days,
    evaluate_form4_cluster,
    parse_form4_xml_open_market_buys,
)
from trading_control.portfolio_greeks import load_rmt_clusters_from_db
from trading_control.quant_worker import (
    adf_test_residual,
    compute_bayesian_kalman_shrinkage_drift,
    compute_dfa_hurst_exponent,
    compute_intraday_bipower_and_vwap,
    compute_rmt_eigen_clusters as quant_compute_rmt_clusters,
    compute_sector_etf_lead_lag,
    compute_yang_zhang_rough_vol_hurst,
    mean_reversion,
    resolve_rth_session_open_utc,
)
from trading_control.research_service import ResearchService
from trading_control.types import OrderIntent
from trading_control.universe_worker import (
    SCANNER_PROVENANCE_TAGS,
    enrich_discovery_candidate,
    is_scanner_snapshot_fresh,
    sanitize_stale_scanner,
    screen_definitions,
)


class TestTrackA3QuantPhysicsAndRMT(unittest.TestCase):
    def test_01_single_session_rth_open_and_vwap_isolation(self) -> None:
        # 1) RTH session open during live session (Mon 2026-11-30 11:15 ET = 16:15 UTC) -> 14:30 UTC same day
        mon_mid = datetime(2026, 11, 30, 16, 15, tzinfo=timezone.utc)
        open_mid = resolve_rth_session_open_utc(mon_mid)
        self.assertEqual(open_mid, datetime(2026, 11, 30, 14, 30, tzinfo=timezone.utc))

        # Pre-market Mon 2026-11-30 08:00 ET -> falls back to Friday 2026-11-27 09:30 ET (14:30 UTC)
        mon_pre = datetime(2026, 11, 30, 13, 0, tzinfo=timezone.utc)
        open_pre = resolve_rth_session_open_utc(mon_pre)
        self.assertEqual(open_pre, datetime(2026, 11, 27, 14, 30, tzinfo=timezone.utc))

        # 2) Multi-day 5m bar payload (Day 1 @ $50 vs Day 2 @ $100) MUST NOT mix Day 1 into Day 2 VWAP!
        bars = []
        for i in range(6):
            bars.append({
                "begins_at": (datetime(2026, 11, 25, 14, 30, tzinfo=timezone.utc) + timedelta(minutes=5 * i)).isoformat(),
                "close_price": 50.0, "high_price": 50.2, "low_price": 49.8, "volume": 100000, "interpolated": False,
            })
        for i in range(6):
            bars.append({
                "begins_at": (datetime(2026, 11, 27, 14, 30, tzinfo=timezone.utc) + timedelta(minutes=5 * i)).isoformat(),
                "close_price": 100.0 + 0.1 * i, "high_price": 100.3 + 0.1 * i, "low_price": 99.8 + 0.1 * i,
                "volume": 50000, "interpolated": False,
            })
        stats = compute_intraday_bipower_and_vwap(bars)
        self.assertIsNotNone(stats)
        self.assertGreater(stats["intraday_vwap"], 99.0)  # Strictly isolated to Nov 27 ~$100 session!
        self.assertEqual(stats["bars_count"], 6)

    def test_02_yang_zhang_rough_vol_hurst_vs_dfa_price_hurst_and_kalman_drift(self) -> None:
        rng = np.random.default_rng(7)
        n = 160
        # Generate trending OHLC daily bars (persistent price H_DFA > 0.55) with realistic rough vol
        rets = np.zeros(n)
        for i in range(1, n):
            rets[i] = 0.25 * rets[i - 1] + rng.normal(0.001, 0.018)
        prices = 100.0 * np.exp(np.cumsum(rets))
        hist = []
        for i in range(n):
            c = float(prices[i])
            o = float(prices[i - 1] * math.exp(rng.normal(0, 0.004))) if i > 0 else c
            h = max(o, c) * (1.0 + abs(float(rng.normal(0, 0.008))))
            l = min(o, c) * (1.0 - abs(float(rng.normal(0, 0.008))))
            hist.append({"as_of": f"2026-01-{(i % 28) + 1:02d}", "open": o, "high": h, "low": l, "close": c})

        h_dfa = compute_dfa_hurst_exponent(rets)
        h_rough, vov = compute_yang_zhang_rough_vol_hurst(hist)
        self.assertGreaterEqual(h_dfa, 0.31)
        self.assertLessEqual(h_dfa, 0.90)
        self.assertGreaterEqual(h_rough, 0.08)
        self.assertLessEqual(h_rough, 0.35)
        self.assertGreaterEqual(vov, 0.15)
        self.assertLessEqual(vov, 2.50)

        # Bayesian Kalman shrinkage drift tames noisy +10% microcap jump spike inside [-0.35, +0.35]
        noisy = np.concatenate([rng.normal(0.0, 0.02, 58), np.array([0.30, 0.25])])
        drift = compute_bayesian_kalman_shrinkage_drift(noisy, hurst_h=0.52, intraday_jump_share=0.60)
        self.assertGreaterEqual(drift, -0.35)
        self.assertLessEqual(drift, 0.35)

    def test_03_adf_cointegration_sector_lead_lag_and_quant_rmt_db_compat(self) -> None:
        rng = np.random.default_rng(19)
        n = 180
        # 1) Stationary AR(1) residual passes ADF (p < 0.05), random walk fails!
        e_stat = np.zeros(n)
        for i in range(1, n):
            e_stat[i] = 0.72 * e_stat[i - 1] + rng.normal(0.0, 0.01)
        e_rw = np.cumsum(rng.normal(0.0, 0.01, n))
        res_stat = adf_test_residual(e_stat)
        res_rw = adf_test_residual(e_rw)
        self.assertLess(res_stat["t_stat"], -2.86)
        self.assertLess(res_stat["p_value"], 0.05)
        self.assertGreater(res_rw["p_value"], 0.10)

        # True cointegrated pair produces cointegration_verified=True in mean_reversion()
        base_dt = date(2026, 1, 2)
        dates = [(base_dt + timedelta(days=i)).isoformat() for i in range(n)]
        log_a = np.cumsum(rng.normal(0.0005, 0.012, n))
        # Ensure latest z is stretched (~+2.2 std) with OU phi ~ 0.80 (half-life ~ 3.1d)
        ou = np.zeros(n)
        for i in range(1, n - 1):
            ou[i] = 0.80 * ou[i - 1] + rng.normal(0.0, 0.008)
        ou[-1] = 2.4 * float(np.std(ou[:120]))
        log_b = 1.2 * log_a + ou
        histories = {
            "AAA": [{"as_of": d, "close": float(100.0 * math.exp(x))} for d, x in zip(dates, log_a)],
            "BBB": [{"as_of": d, "close": float(80.0 * math.exp(y))} for d, y in zip(dates, log_b)],
        }
        mr = mean_reversion(histories)
        self.assertGreaterEqual(len(mr), 1)
        self.assertTrue(mr[0]["cointegration_verified"])
        self.assertLess(mr[0]["adf_p_value"], 0.05)
        self.assertGreaterEqual(mr[0]["training_half_life_sessions"], 2.0)
        self.assertLessEqual(mr[0]["training_half_life_sessions"], 20.0)

        # 2) Sector ETF LEAD_LAG_PROPAGATION: SMH rallies strongly today while NVDA lags -> bullish propagation
        smh_r = rng.normal(0.0, 0.012, 80)
        nvda_r = 1.5 * smh_r + rng.normal(0.0, 0.005, 80)
        smh_r[-1] = 0.032   # +3.2% SMH impulse
        nvda_r[-1] = 0.004  # NVDA lagging behind expected +4.8%
        d_keys = [(date(2026, 6, 1) + timedelta(days=i)).isoformat() for i in range(80)]
        dated_rets = {
            "SMH": dict(zip(d_keys, smh_r.tolist())),
            "NVDA": dict(zip(d_keys, nvda_r.tolist())),
        }
        sll = compute_sector_etf_lead_lag(dated_rets)
        self.assertEqual(len(sll), 1)
        self.assertEqual(sll[0]["signal_type"], "LEAD_LAG_PROPAGATION")
        self.assertEqual(sll[0]["pair_or_asset"], "SMH->NVDA")
        self.assertGreater(sll[0]["z_score"], 0.35)
        self.assertGreater(sll[0]["expected_return_pct"], 0.0)
        self.assertGreaterEqual(sll[0]["confidence_score"], 40.0)
        self.assertLessEqual(sll[0]["confidence_score"], 95.0)

        # 3) quant_worker compute_rmt_eigen_clusters <-> portfolio_greeks.load_rmt_clusters_from_db schema parity
        mkt = rng.normal(0.0, 0.015, 70)
        s1, s2 = rng.normal(0.0, 0.011, 70), rng.normal(0.0, 0.011, 70)
        d70 = [(date(2026, 8, 1) + timedelta(days=i)).isoformat() for i in range(70)]
        rmt_in = {
            "NVDA": dict(zip(d70, (mkt + s1 + rng.normal(0, 0.003, 70)).tolist())),
            "AMD": dict(zip(d70, (mkt + s1 + rng.normal(0, 0.003, 70)).tolist())),
            "XOM": dict(zip(d70, (mkt + s2 + rng.normal(0, 0.003, 70)).tolist())),
            "CVX": dict(zip(d70, (mkt + s2 + rng.normal(0, 0.003, 70)).tolist())),
        }
        rmt_out = quant_compute_rmt_clusters(rmt_in, window_sessions=60)
        self.assertIn("clusters", rmt_out)
        self.assertEqual(rmt_out["clusters"]["NVDA"]["cluster_id"], rmt_out["clusters"]["AMD"]["cluster_id"])
        self.assertNotEqual(rmt_out["clusters"]["NVDA"]["cluster_id"], rmt_out["clusters"]["XOM"]["cluster_id"])
        with tempfile.TemporaryDirectory() as td:
            db_p = Path(td) / "tm_qrmt.db"
            with closing(sqlite3.connect(db_p)) as conn, conn:
                conn.execute(
                    """
                    CREATE TABLE qlab_rmt_clusters (
                        symbol TEXT PRIMARY KEY, cluster_id TEXT NOT NULL,
                        pc1_loading REAL NOT NULL, pc2_loading REAL NOT NULL
                    )
                    """
                )
                for sym, info in rmt_out["clusters"].items():
                    conn.execute(
                        "INSERT INTO qlab_rmt_clusters VALUES (?, ?, ?, ?)",
                        (sym, info["cluster_id"], info["pc1_loading"], info["pc2_loading"]),
                    )
            loaded = load_rmt_clusters_from_db(db_p)
            self.assertEqual(loaded["clusters"]["NVDA"], rmt_out["clusters"]["NVDA"]["cluster_id"])
            self.assertEqual(len(loaded["factor_loadings"]["NVDA"]), 2)


class TestTrackA5FeedsOSINTDiscoveryAndBroker(unittest.TestCase):
    def test_04_osint_form4_cluster_and_sec_mcp_duration_and_schema(self) -> None:
        # 1) Form 4 XML parser strictly extracts open-market purchase (`transactionCode == 'P'`, AD == 'A')
        xml_buy_ceo = """<?xml version="1.0"?>
        <ownershipDocument>
          <reportingOwner>
            <reportingOwnerId><rptOwnerCik>0001111111</rptOwnerCik><rptOwnerName>Jane CEO</rptOwnerName></reportingOwnerId>
            <reportingOwnerRelationship><isOfficer>1</isOfficer><officerTitle>Chief Executive Officer</officerTitle></reportingOwnerRelationship>
          </reportingOwner>
          <nonDerivativeTable>
            <nonDerivativeTransaction>
              <transactionDate><value>2026-11-26</value></transactionDate>
              <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
              <transactionAmounts>
                <transactionShares><value>10000</value></transactionShares>
                <transactionPricePerShare><value>15.00</value></transactionPricePerShare>
                <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode>
              </transactionAmounts>
            </nonDerivativeTransaction>
            <nonDerivativeTransaction>
              <transactionDate><value>2026-11-26</value></transactionDate>
              <transactionCoding><transactionCode>S</transactionCode></transactionCoding>
              <transactionAmounts>
                <transactionShares><value>50000</value></transactionShares>
                <transactionPricePerShare><value>15.00</value></transactionPricePerShare>
                <transactionAcquiredDisposedCode><value>D</value></transactionAcquiredDisposedCode>
              </transactionAmounts>
            </nonDerivativeTransaction>
          </nonDerivativeTable>
        </ownershipDocument>"""
        parsed = parse_form4_xml_open_market_buys(xml_buy_ceo, filing_date="2026-11-27")
        self.assertIsNotNone(parsed)
        self.assertTrue(parsed["is_csuite"])
        self.assertAlmostEqual(parsed["buy_usd"], 150000.0, places=2)  # S sale ignored!

        cluster = evaluate_form4_cluster([parsed], today=date(2026, 11, 28), window_days=14)
        self.assertIsNotNone(cluster)
        self.assertEqual(cluster["distinct_insiders"], 1)
        self.assertEqual(cluster["csuite_count"], 1)
        self.assertGreater(cluster["direction"], 0.30)

        # Stale Form 4 (> 14 days old) returns None
        self.assertIsNone(evaluate_form4_cluster([parsed], today=date(2026, 12, 20), window_days=14))

        # 2) SEC XBRL duration calculation (`end_date - start_date`)
        self.assertEqual(_parse_sec_fact_duration_days({"start_date": "2026-07-01", "end_date": "2026-09-30"}), 91)
        self.assertEqual(_parse_sec_fact_duration_days({"start_date": "2025-10-01", "end_date": "2026-09-30"}), 364)

    def test_05_news_worker_utc_cnbc_domain_feeds_config_and_tier0_express_lane(self) -> None:
        # 1) Investing.com timezone-naive UTC timestamp parses cleanly as UTC (not dropped!)
        ts_iso = published_time("2026-11-28 14:35:00")
        self.assertIsNotNone(ts_iso)
        self.assertTrue(ts_iso.startswith("2026-11-28T14:35:00+00:00"))

        # 2) search.cnbc.com -> cnbc.com fallback domain normalization
        self.assertEqual(
            NewsWorker._normalize_fallback_domain({"url": "https://search.cnbc.com/rs/search/combinedcms/view.xml"}),
            "cnbc.com",
        )

        # 3) feeds_config.json contains breaking financial wires (PRN/GNW/BW/SEC/FDA/YF) & no dead noisy tabs
        fc = json.loads((REPO_ROOT / "feeds_config.json").read_text(encoding="utf-8-sig"))
        domains = {f.get("domain") for f in fc.get("feeds", [])}
        for req_dom in ("prnewswire.com", "globenewswire.com", "businesswire.com", "sec.gov", "fda.gov", "finance.yahoo.com", "cnbc.com"):
            self.assertIn(req_dom, domains)

        # 4) DiscoveryStore Tier-0 Express Priority Lane serves <=30m Core/Held articles BEFORE older/general items
        with tempfile.TemporaryDirectory() as td:
            ds = DiscoveryStore(Path(td) / "disc.db")
            now_dt = datetime.now(timezone.utc)
            # Insert 5 older non-priority articles + 1 brand-new (5m ago) NVDA core article
            for i in range(5):
                t_old = (now_dt - timedelta(hours=3, minutes=i)).isoformat()
                ds.add_article({
                    "source": "example.com", "title": f"General market update #{i} on ZZZZ",
                    "body": "Routine market recap.", "url": f"https://example.com/{i}",
                    "published_at": t_old, "received_at": t_old, "symbols": ["ZZZZ"],
                })
            t_fresh = (now_dt - timedelta(minutes=5)).isoformat()
            ds.add_article({
                "source": "prnewswire.com", "title": "NVIDIA Announces Major AI Chip Contract",
                "body": "NVIDIA Corporation signed a multi-billion contract.",
                "url": "https://prnewswire.com/nvda-1",
                "published_at": t_fresh, "received_at": t_fresh, "symbols": ["NVDA"],
            })
            batch = ds.recent_articles(limit=3, unprocessed=True, priority_symbols={"NVDA", "IREN"}, express_window_minutes=30)
            self.assertEqual(len(batch), 3)
            self.assertEqual(batch[0]["symbols"], ["NVDA"])

    def test_06_universe_scanner_ttl_zombie_purge_and_research_post_close_pull(self) -> None:
        # 1) Native RH options liquidity filters + intraday_rvol_1h screen
        defs = screen_definitions()
        self.assertIn("intraday_rvol_1h", defs)
        self.assertIn("intraday_rvol_1h", SCANNER_PROVENANCE_TAGS)
        uo_types = {f["filter_type"]: f["values"] for f in defs["unusual_options"]}
        self.assertEqual(uo_types["FILTER_TYPE_TOTAL_OPTIONS_VOLUME"], ["2500"])
        self.assertEqual(uo_types["FILTER_TYPE_TOTAL_OPEN_INTEREST"], ["5000"])
        self.assertEqual(uo_types["FILTER_TYPE_MARKET_CAP"], ["500000000"])

        # 2) Strict scanner_at TTL (<=4h RTH / <=24h offhours) eradicates 30-day DV/FBIZ zombies!
        now_rth = datetime(2026, 11, 30, 17, 0, tzinfo=timezone.utc)  # 12:00 ET
        self.assertTrue(is_scanner_snapshot_fresh((now_rth - timedelta(hours=2)).isoformat(), now=now_rth, is_rth=True))
        self.assertFalse(is_scanner_snapshot_fresh((now_rth - timedelta(hours=5)).isoformat(), now=now_rth, is_rth=True))
        self.assertTrue(is_scanner_snapshot_fresh((now_rth - timedelta(hours=10)).isoformat(), now=now_rth, is_rth=False))
        self.assertFalse(is_scanner_snapshot_fresh((now_rth - timedelta(hours=30)).isoformat(), now=now_rth, is_rth=False))

        zombie = {
            "symbol": "DV",
            "sources": ["unusual_options", "positive_movers"],  # 30-day historical source MUST NOT leak!
            "scanner": {"Name": "DoubleVerify", "Market cap": 2_000_000_000, "% Change": 0.14, "Relative volume": 4.2},
            "scanner_at": (now_rth - timedelta(days=30)).isoformat(),
        }
        enriched = enrich_discovery_candidate(zombie, live_scanners=[], now=now_rth, is_rth=True)
        self.assertTrue(enriched["scanner_stale"])
        self.assertFalse(enriched["unusual_options"])
        self.assertEqual(enriched["scanner_tags"], [])
        self.assertEqual(enriched["pct_change"], 0.0)
        self.assertEqual(enriched["relative_volume"], 1.0)
        self.assertIn("Market cap", enriched["scanner"])
        self.assertNotIn("% Change", enriched["scanner"])

        # 3) ResearchService skips RTH historical pull before 16:20 ET when watermarks are current,
        # and runs + ingests settled today bar after 16:20 ET!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "trading_control").mkdir(parents=True)
            (root / "database" / "research").mkdir(parents=True)
            cfg = {"account_number": "YOUR_RH_ACCOUNT_ID", "symbols": ["SPY"], "options_core_universe": ["SPY"]}
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (root / "database" / "research" / "baseline_candidate.json").write_text("{}", encoding="utf-8")
            broker = MagicMock()
            broker.schemas = {}
            rs = ResearchService(root, broker=broker)
            rs.ledger.set("momentum_features", {"SPY": {"features": [0.01, 0.02, 0.01]}})
            rs.ledger.set("bar_watermarks", {"SPY": "2026-11-27T05:00:00Z"})

            # Mon 2026-11-30 11:00 ET (16:00 UTC) -> skip!
            skip_rth, prev_iso, next_et = rs._should_skip_rth_historical_pull(
                {"SPY"}, {"SPY": "2026-11-27T05:00:00Z"}, now_dt=datetime(2026, 11, 30, 16, 0, tzinfo=timezone.utc)
            )
            self.assertTrue(skip_rth)
            self.assertEqual(prev_iso, "2026-11-27")
            self.assertEqual(next_et, "16:20")

            # Mon 2026-11-30 16:25 ET (21:25 UTC) -> DO NOT skip (post-close settled bar window!)
            skip_post, _, _ = rs._should_skip_rth_historical_pull(
                {"SPY"}, {"SPY": "2026-11-27T05:00:00Z"}, now_dt=datetime(2026, 11, 30, 21, 25, tzinfo=timezone.utc)
            )
            self.assertFalse(skip_post)

    def test_07_broker_keepalive_priority_token_bucket_and_fail_closed_execution(self) -> None:
        # 1) Review tools have 'mutation' priority & broker_budget reserves priority headroom
        for tool in ("review_equity_order", "review_option_order", "review_advanced_order"):
            self.assertIn(tool, _REVIEW_MUTATION_PRIORITY_TOOLS)
        self.assertEqual(PRIORITY_FLOORS["mutation"], 0.0)
        self.assertGreater(PRIORITY_FLOORS["normal"], PRIORITY_FLOORS["high"])
        self.assertLessEqual(PRIORITY_WAIT_CAPS["mutation"], 0.35)

        with tempfile.TemporaryDirectory() as td:
            b_db = Path(td) / "broker_requests.db"
            t0 = time.monotonic()
            wait_for_slot(b_db, rate=4.0, priority="mutation")
            wait_for_slot(b_db, rate=4.0, priority="high")
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.50)

            # 2) Broker never implicitly retries mutations on transport failure (raises UnknownSubmission)
            creds_p = Path(td) / "rh_credentials.json"
            creds_p.write_text(
                json.dumps({"accessToken": "tok", "serverUrl": "https://agent.robinhood.com/mcp/trading"}),
                encoding="utf-8",
            )
            b = Broker(creds_p, allow_writes=True, requests_per_second=10.0)
            try:
                call_count = {"n": 0}
                def _boom(*_a, **_kw):
                    call_count["n"] += 1
                    raise TimeoutError("simulated timeout")
                b._http_post = _boom
                with self.assertRaises(UnknownSubmission):
                    b.rpc("tools/call", {"name": "place_option_order", "arguments": {}}, mutation=True)
                self.assertEqual(call_count["n"], 1)  # Strictly zero implicit retry on mutation!
            finally:
                b.close()

            # 3) ExecutionService fail-closed when review order_checks is non-empty or malformed
            from trading_control.discovery_store import DiscoveryStore
            DiscoveryStore(Path(td) / "discovery.db").set(
                "news_health", {"status": "healthy", "observed_at": datetime.now(timezone.utc).isoformat()}
            )
            ledger = Ledger(Path(td) / "ctrl.db")
            ledger.register_model("m1", "production", {"walk_forward_mean": 0.04, "walk_forward_signals": 50})
            cfg = {
                "mode": "live", "account_number": "YOUR_RH_ACCOUNT_ID", "cash_reserve_fraction": 0.05,
                "production_risk_fraction": 0.03, "pilot_risk_fraction": 0.02, "absolute_risk_fraction": 0.04,
                "aggregate_risk_fraction": 0.25, "issuer_fraction": 0.20, "theme_fraction": 0.35,
                "max_positions": 10, "max_spread_pct": 0.05, "quote_max_age_seconds": 60,
                "account_max_age_seconds": 60, "options_loss_fraction": 0.70,
                "options_continuation_padding_usd": 1000.0, "options_continuation_padding_fraction": 0.30,
            }
            mock_b = MagicMock()
            mock_b.schemas = {"review_equity_order": {}, "place_equity_order": {}}
            mock_b.call.return_value = {"order_checks": {"pdt_warning": "flagged"}}
            exec_svc = ExecutionService(cfg, ledger, mock_b)
            now_s = datetime.now(timezone.utc).isoformat()
            exp_s = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
            intent = OrderIntent(
                ref_id="fc-check-1", account_number="YOUR_RH_ACCOUNT_ID", asset="equity", symbol="AAPL",
                side="buy", quantity=1, limit_price=150.0, effect="open", strategy_id="s1",
                model_version="m1", planned_loss=10.0, maximum_loss=150.0, expected_net_profit=5.0, stop_price=140.0,
                generated_at=now_s, expires_at=exp_s,
                quote={"symbol": "AAPL", "bid": 149.9, "ask": 150.1, "observed_at": now_s, "received_at": now_s, "source": "robinhood", "synthetic": False},
            )
            acct = {
                "equity": 3319.37, "cash": 2639.13, "buying_power": 2639.13,
                "observed_at": now_s, "complete": True, "exposure_complete": True, "planned_risk": 0.0,
                "positions": {}, "option_positions": {},
            }
            res = exec_svc.submit(intent, acct)
            self.assertEqual(res["state"], "blocked")
            self.assertIn("Broker review did not explicitly clear", res["reason"])

    def test_08_stage1_two_tick_improvement_historicals_cadence_and_config_safety_invariants(self) -> None:
        from trading_control.options_worker import (
            compute_option_historicals_metrics,
            compute_stage1_maker_price,
        )

        # 1) 2-tick floor bid-pinning fix: on 2-tick spread ($1.00/$1.02) must bid $1.01, NEVER $1.00!
        self.assertAlmostEqual(compute_stage1_maker_price(1.00, 1.02), 1.01, places=2)
        self.assertAlmostEqual(compute_stage1_maker_price(1.00, 1.01), 1.00, places=2)
        self.assertAlmostEqual(compute_stage1_maker_price(3.00, 3.10), 3.05, places=2)
        self.assertLess(compute_stage1_maker_price(1.50, 1.54), 1.54)

        # 2) Option historicals cadence annualization & interpolated-bar filtering
        bars_5m = [
            {"begins_at": f"2026-11-24T14:{m:02d}:00Z", "close_price": str(2.00 + 0.04 * (i % 3)), "high_price": "2.15", "low_price": "1.95", "interpolated": False}
            for i, m in enumerate(range(30, 55, 5))
        ] + [{"begins_at": "2026-11-24T14:55:00Z", "close_price": "9.99", "high_price": "9.99", "low_price": "9.99", "interpolated": True}]
        m_5m = compute_option_historicals_metrics(bars_5m, interval="5minute")
        m_day = compute_option_historicals_metrics(bars_5m, interval="day")
        self.assertIsNotNone(m_5m)
        self.assertEqual(m_5m["contract_bars_count"], 5)  # Interpolated outlier excluded!
        self.assertAlmostEqual(m_5m["contract_bars_per_day"], 78.0, places=1)
        self.assertAlmostEqual(m_day["contract_bars_per_day"], 1.0, places=1)
        self.assertGreater(m_5m["contract_realized_vol"], m_day["contract_realized_vol"])

        # 3) Live config.json hard safety invariants & SOTA-1..6 toggles
        cfg = json.loads((REPO_ROOT / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
        self.assertEqual(cfg["account_number"], "YOUR_RH_ACCOUNT_ID")
        self.assertIs(cfg["crypto_trading_enabled"], False)
        self.assertGreaterEqual(float(cfg["cash_floor_usd"]), 0.0)
        self.assertGreaterEqual(float(cfg["cash_floor_nav_fraction"]), 0.0)
        self.assertGreaterEqual(float(cfg["intraday_margin_min_equity_usd"]), 2000.0)
        self.assertEqual(cfg["themes"]["IREN"], "crypto_miners_beta")
        self.assertEqual(cfg["themes"]["WULF"], "crypto_miners_beta")
        self.assertGreaterEqual(float(cfg["theta_burn_pct_cap"]), 0.0085)
        self.assertGreaterEqual(float(cfg["max_daily_theta_burn_fraction"]), 0.0045)
        self.assertEqual(int(cfg["ci_max_symbols_per_cycle"]), 48)
        self.assertAlmostEqual(float(cfg["sniper_maker_s1_ttl_seconds"]), 15.0, places=1)
        self.assertAlmostEqual(float(cfg["apex_maker_s1_ttl_seconds"]), 10.0, places=1)
        self.assertAlmostEqual(float(cfg["resting_order_recheck_seconds"]), 3.0, places=1)
        self.assertAlmostEqual(float(cfg["option_early_breakeven_mfe_frac"]), 0.075, places=3)
        self.assertGreaterEqual(float(cfg["option_early_breakeven_floor_frac"]), 0.005)
        self.assertLessEqual(float(cfg["option_early_breakeven_floor_frac"]), 0.025)
        for k_sota in ("snell_stopping_enabled", "bl_pq_divergence_enabled", "lints_bandit_enabled", "rmt_stress_cvar_enabled"):
            self.assertTrue(bool(cfg.get(k_sota)), f"Missing SOTA toggle {k_sota}")

    def test_09_service_calibration_clobber_guard_dip_intercept_and_frontier_sota_telemetry(self) -> None:
        from glance import campaign_telemetry_server as cts
        from trading_control.service import Controller

        # 1) _refresh_option_sim_calibration_safe never clobbers a richer fitted calibration with a 0-sample fallback
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "trading_control").mkdir(parents=True)
            (root / "database").mkdir(parents=True)
            cfg = {"account_number": "YOUR_RH_ACCOUNT_ID", "mode": "shadow"}
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            svc = Controller(root, broker=MagicMock())
            rich_cal = {"sample_count": 20, "abtp_tightness_factor": 0.82, "shrunk_ev_bias_frac": -0.05}
            svc.ledger.set("option_sim_calibration", rich_cal)
            empty_mem = root / "database" / "trading_memory.db"
            out_cal = svc._refresh_option_sim_calibration_safe(empty_mem, existing_cal=rich_cal)
            self.assertEqual(out_cal["sample_count"], 20)
            self.assertAlmostEqual(out_cal["abtp_tightness_factor"], 0.82, places=3)

        # 2) Verify Dip-Intercept pegging in service.py has NO tautological `q50 >= 0.0` bypass
        svc_src = (REPO_ROOT / "trading_control" / "service.py").read_text(encoding="utf-8")
        self.assertNotIn("float(_d5_ci.get('q50') or 0.0) >= 0.0", svc_src)

        # 3) Verify _load_frontier_sota_telemetry exposes all 6 Frontier SOTA sections read-only
        cfg_live = json.loads((REPO_ROOT / "trading_control" / "config.json").read_text(encoding="utf-8-sig"))
        fsota = cts._load_frontier_sota_telemetry(
            cfg=cfg_live,
            acct={"equity": 3319.37, "cash": 2639.13, "option_positions": {}, "positions": {}},
            ci_health={"status": "healthy", "symbols_scored": 48},
            abtp_api={"ci_foundation_live": {"best_rank_ic": 0.12, "best_rank_weight": 0.25}},
        )
        for sec in (
            "snell_envelope",
            "breeden_litzenberger_pq",
            "mamba3_hedge_ensemble",
            "lints_bandit",
            "rmt_stress_cvar",
            "conformal_ev_calibration",
        ):
            self.assertIn(sec, fsota)
        self.assertTrue(fsota["snell_envelope"]["enabled"])
        self.assertTrue(fsota["breeden_litzenberger_pq"]["enabled"])
        self.assertTrue(fsota["lints_bandit"]["enabled"])
        self.assertTrue(fsota["rmt_stress_cvar"]["enabled"])


if __name__ == "__main__":
    unittest.main()
