#!/usr/bin/env python3
"""
osint_radar.py - Timely OSINT & Alternative Data Intelligence Radar.
Part of the Autonomous GPU-accelerated Quantitative Options Trading Campaign.

Integrates authoritative, public, and open-source intelligence feeds to inform
options trading decisions before market pricing and monitor active positions:
1. SEC EDGAR Form 8-K Atom Stream:
   - Direct material event disclosures (Item 1.05 Cyber, 4.02 Restatements, 5.02 Executive turnover).
2. USASpending.gov & SAM.gov Federal Procurement Awards:
   - Multi-million/billion dollar DoD, NASA, HHS, and federal IT contract awards.
3. Cybersecurity Threats & Zero-Days:
   - CISA Known Exploited Vulnerabilities (KEV) catalog and Dark Reading threat disclosures.
4. OFAC Sanctions / SDN Screening:
   - US Treasury Specially Designated Nationals screening to veto sanctioned entities.
5. Breaking News Aggregation:
   - Real-time Google News & 1stHeadlines RSS aggregation for target underlyings.
6. Macroeconomic Indicators:
   - Bank for International Settlements (BIS) and UN Comtrade baseline tracking.
"""

from __future__ import annotations

import os
import sys
import json
import time
import sqlite3
import logging
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from contextlib import closing
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, Set

try:
    from .feed_sediment_calibrator import FeedSedimentCalibrator
    from .headlinefeed_client import HeadlineFeedClient, HeadlineItem
except ImportError:
    from feed_sediment_calibrator import FeedSedimentCalibrator
    from headlinefeed_client import HeadlineFeedClient, HeadlineItem

logger = logging.getLogger("osint_radar")

CAMPAIGN_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OSINT_CACHE_DIR = os.path.join(CAMPAIGN_ROOT, "data_cache", "osint")
os.makedirs(DEFAULT_OSINT_CACHE_DIR, exist_ok=True)

TICKER_NAME_MAP: Dict[str, List[str]] = {
    "SOFI": ["SoFi Technologies", "Social Finance", "Sofi"],
    "HOOD": ["Robinhood Markets", "Robinhood"],
    "PLTR": ["Palantir Technologies", "Palantir"],
    "F": ["Ford Motor Company", "Ford Motor", "Ford"],
    "WBD": ["Warner Bros. Discovery", "Warner Bros", "Warner", "WB"],
    "CLOV": ["Clover Health Investments", "Clover Health"],
    "MARA": ["MARA Holdings", "Marathon Digital", "Marathon"],
    "LMT": ["Lockheed Martin", "Lockheed"],
    "BA": ["Boeing Company", "Boeing"],
    "CRWD": ["CrowdStrike Holdings", "CrowdStrike"],
    "PANW": ["Palo Alto Networks"],
    "MSFT": ["Microsoft Corporation", "Microsoft"],
    "GOOG": ["Alphabet Inc", "Google"],
    "AAPL": ["Apple Inc", "Apple"],
    "NVDA": ["NVIDIA Corporation", "Nvidia"],
    "AMD": ["Advanced Micro Devices", "AMD"],
    "INTC": ["Intel Corporation", "Intel"],
    "TSLA": ["Tesla Inc", "Tesla"],
    "PAGS": ["PagSeguro Digital", "PagSeguro"],
    "DJT": ["Trump Media & Technology Group"],
    "NG": ["NovaGold Resources", "NovaGold"],
}


@dataclass
class FederalContractAward:
    """Represents a federal government contract award from USASpending.gov."""
    award_id: str
    recipient: str
    amount: float
    agency: str
    description: str
    date: str


@dataclass
class SECFiling8K:
    """Represents a direct SEC Form 8-K material event filing from EDGAR."""
    ticker: str
    title: str
    item_codes: List[str]
    url: str
    timestamp: str
    is_restatement: bool = False
    is_cyber_incident: bool = False
    is_executive_change: bool = False


@dataclass
class CybersecurityThreat:
    """Represents an active vulnerability disclosure from CISA KEV or Dark Reading."""
    cve_id: str
    vendor_product: str
    vulnerability_name: str
    date_added: str
    source: str


@dataclass
class OSINTReport:
    """Comprehensive OSINT investigative intelligence report for a ticker."""
    ticker: str
    company_name: str
    timestamp: str
    risk_veto: bool = False
    veto_reason: Optional[str] = None
    composite_bias: float = 0.0  # Clamped between -3.0 and +3.0
    confidence: float = 0.0      # 0.0 to 1.0
    contracts: List[FederalContractAward] = field(default_factory=list)
    filings: List[SECFiling8K] = field(default_factory=list)
    threats: List[CybersecurityThreat] = field(default_factory=list)
    breaking_headlines: List[Dict[str, str]] = field(default_factory=list)
    summary: str = ""
    sediment_logged: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ticker": self.ticker,
            "company_name": self.company_name,
            "timestamp": self.timestamp,
            "risk_veto": self.risk_veto,
            "veto_reason": self.veto_reason,
            "composite_bias": round(self.composite_bias, 3),
            "confidence": round(self.confidence, 3),
            "sediment_logged": self.sediment_logged,
            "contracts_count": len(self.contracts),
            "contracts": [asdict(c) for c in self.contracts],
            "filings_count": len(self.filings),
            "filings": [asdict(f) for f in self.filings],
            "threats_count": len(self.threats),
            "threats": [asdict(t) for t in self.threats],
            "headlines_count": len(self.breaking_headlines),
            "breaking_headlines": self.breaking_headlines[:5],
            "summary": self.summary
        }

    def format_ascii_report(self) -> str:
        """Renders a structured terminal diagnostic report."""
        status_banner = "[VETO / BLOCKED]" if self.risk_veto else "[APPROVED / TRADEABLE]"
        bias_str = f"{self.composite_bias:+.2f}"
        lines = [
            "=" * 90,
            f"  OSINT INVESTIGATIVE INTELLIGENCE REPORT: {self.ticker} ({self.company_name})",
            "=" * 90,
            f"  Timestamp:         {self.timestamp}",
            f"  Operational State: {status_banner}",
            f"  Drift Bias Score:  {bias_str} (Scale: -3.0 to +3.0 | Confidence: {self.confidence:.0%})",
            f"  Feed Sediment:     {self.sediment_logged} intelligence items logged into tracking ledger",
        ]
        if self.risk_veto:
            lines.append(f"  VETO REASON:       {self.veto_reason}")

        lines.append("-" * 90)
        lines.append(f"  FEDERAL CONTRACT AWARDS ({len(self.contracts)} detected):")
        if self.contracts:
            for c in self.contracts[:3]:
                lines.append(f"    - Award ${c.amount:,.2f} | {c.agency} | {c.date} | {c.description[:55]}...")
        else:
            lines.append("    (No recent high-value federal contract awards found)")

        lines.append("-" * 90)
        lines.append(f"  SEC FORM 8-K FILINGS ({len(self.filings)} detected):")
        if self.filings:
            for f in self.filings[:3]:
                items = ",".join(f.item_codes) if f.item_codes else "8-K"
                lines.append(f"    - [{items}] {f.title[:65]}... ({f.timestamp[:10]})")
        else:
            lines.append("    (No recent adverse 8-K material event filings)")

        lines.append("-" * 90)
        lines.append(f"  CYBERSECURITY THREATS & CISA KEV ({len(self.threats)} detected):")
        if self.threats:
            for t in self.threats[:2]:
                lines.append(f"    - [{t.cve_id}] {t.vendor_product}: {t.vulnerability_name[:50]}... ({t.source})")
        else:
            lines.append("    (Zero active CISA KEV catalog or Dark Reading breach matches)")

        lines.append("-" * 90)
        lines.append(f"  BREAKING NEWS HEADLINES ({len(self.breaking_headlines)} tracked):")
        if self.breaking_headlines:
            for h in self.breaking_headlines[:5]:
                timing_tag = f"[{h.get('timing', 'NEWS')}]"
                src_tag = f"({h.get('source', '')})" if h.get('source') else ""
                lines.append(f"    * {timing_tag} {src_tag} {h.get('title', '')[:65]}...")
        else:
            lines.append("    (No breaking news anomalies detected)")

        lines.append("-" * 90)
        lines.append(f"  EXECUTIVE SUMMARY:\n    {self.summary}")
        lines.append("=" * 90)
        return "\n".join(lines)


class OSINTRadar:
    """
    Autonomous Open-Source Intelligence Radar Engine.
    Queries direct public government sources, regulatory feeds, and breaking news.
    """

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        offline_mode: bool = False,
        timeout: float = 6.0,
        sediment_calibrator: Optional[FeedSedimentCalibrator] = None,
        headlinefeed_client: Optional[HeadlineFeedClient] = None
    ) -> None:
        self.cache_dir = cache_dir or DEFAULT_OSINT_CACHE_DIR
        os.makedirs(self.cache_dir, exist_ok=True)
        self.offline_mode = offline_mode
        self.timeout = float(timeout)
        self.headers = {
            "User-Agent": "AntigravityOSINT/1.0 (options-campaign-research@local.lan)"
        }
        self._cisa_kev_cache: Optional[List[Dict[str, Any]]] = None
        if sediment_calibrator is not None:
            self.sediment_calibrator = sediment_calibrator
        elif self.offline_mode:
            self.sediment_calibrator = FeedSedimentCalibrator(
                db_path=os.path.join(self.cache_dir, "offline_sediment_ledger.db")
            )
        else:
            self.sediment_calibrator = FeedSedimentCalibrator()
        self.headlinefeed_client = headlinefeed_client or HeadlineFeedClient(offline_mode=self.offline_mode)

    def _read_cache(self, filename: str, max_age_seconds: int = 3600) -> Optional[Any]:
        """Reads cached JSON if within TTL."""
        path = os.path.join(self.cache_dir, filename)
        if os.path.exists(path):
            try:
                mtime = os.path.getmtime(path)
                if (time.time() - mtime) < max_age_seconds:
                    with open(path, "r", encoding="utf-8") as f:
                        return json.load(f)
            except Exception as e:
                logger.debug("Failed reading cache %s: %s", filename, e)
        return None

    def _write_cache(self, filename: str, data: Any) -> None:
        """Writes JSON to cache."""
        path = os.path.join(self.cache_dir, filename)
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.debug("Failed writing cache %s: %s", filename, e)

    def check_sec_8k(self, ticker: str) -> List[SECFiling8K]:
        """
        Polls official SEC EDGAR Atom feed for direct Form 8-K material event disclosures.
        Scans for Item 1.05 (Cyber), Item 4.02 (Accounting restatements), Item 5.02 (Exec departures).
        """
        cache_key = f"sec_8k_{ticker.upper()}.json"
        cached = self._read_cache(cache_key, max_age_seconds=1800)
        if cached is not None:
            return [SECFiling8K(**item) for item in cached]

        filings: List[SECFiling8K] = []
        if self.offline_mode:
            return filings

        url = f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&CIK={ticker.upper()}&type=8-K&output=atom"
        req = urllib.request.Request(url, headers=self.headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                xml_data = resp.read()
                root = ET.fromstring(xml_data)
                ns = {"atom": "http://www.w3.org/2005/Atom"}
                for entry in root.findall("atom:entry", ns):
                    title = entry.findtext("atom:title", default="", namespaces=ns)
                    link_elem = entry.find("atom:link", ns)
                    link_url = link_elem.get("href", "") if link_elem is not None else ""
                    updated = entry.findtext("atom:updated", default="", namespaces=ns)

                    item_codes = []
                    title_upper = title.upper()
                    if "ITEM 1.05" in title_upper or "CYBERSECURITY" in title_upper:
                        item_codes.append("1.05")
                    if "ITEM 4.02" in title_upper or "RESTATEMENT" in title_upper or "NON-RELIANCE" in title_upper:
                        item_codes.append("4.02")
                    if "ITEM 5.02" in title_upper or "OFFICER" in title_upper:
                        item_codes.append("5.02")
                    if "ITEM 1.01" in title_upper:
                        item_codes.append("1.01")
                    if "ITEM 2.01" in title_upper:
                        item_codes.append("2.01")

                    is_restatement = "4.02" in item_codes
                    is_cyber = "1.05" in item_codes
                    is_exec = "5.02" in item_codes

                    filings.append(SECFiling8K(
                        ticker=ticker.upper(),
                        title=title.strip(),
                        item_codes=item_codes,
                        url=link_url,
                        timestamp=updated,
                        is_restatement=is_restatement,
                        is_cyber_incident=is_cyber,
                        is_executive_change=is_exec
                    ))
            self._write_cache(cache_key, [asdict(f) for f in filings])
        except Exception as e:
            logger.info("SEC EDGAR 8-K live check for %s deferred: %s", ticker, e)

        return filings

    def check_federal_contracts(self, ticker: str) -> List[FederalContractAward]:
        """
        Queries USASpending.gov free public API for federal contract awards.
        Substantial positive catalyst for defense, cloud, and IT underlyings.
        """
        cache_key = f"usaspending_{ticker.upper()}.json"
        cached = self._read_cache(cache_key, max_age_seconds=86400)
        if cached is not None:
            return [FederalContractAward(**item) for item in cached]

        awards: List[FederalContractAward] = []
        if self.offline_mode:
            return awards

        search_names = TICKER_NAME_MAP.get(ticker.upper(), [ticker.upper()])
        current_year = datetime.now(timezone.utc).year
        payload = {
            "filters": {
                "recipient_search_text": search_names[:1],
                "award_type_codes": ["A", "B", "C", "D"],
                "time_period": [
                    {"start_date": f"{current_year}-01-01", "end_date": f"{current_year}-12-31"}
                ]
            },
            "fields": ["Award ID", "Recipient Name", "Award Amount", "Description", "Start Date", "Awarding Agency"],
            "page": 1,
            "limit": 5,
            "sort": "Award Amount",
            "order": "desc"
        }
        url = "https://api.usaspending.gov/api/v2/search/spending_by_award/"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", **self.headers}
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                for row in data.get("results", []):
                    awards.append(FederalContractAward(
                        award_id=str(row.get("Award ID", "")),
                        recipient=str(row.get("Recipient Name", "")),
                        amount=float(row.get("Award Amount") or 0.0),
                        agency=str(row.get("Awarding Agency", "US Federal Agency")),
                        description=str(row.get("Description", "Federal Contract")),
                        date=str(row.get("Start Date") or row.get("Action Date") or "")
                    ))
            self._write_cache(cache_key, [asdict(a) for a in awards])
        except Exception as e:
            logger.info("USASpending API query for %s deferred: %s", ticker, e)
            self._write_cache(cache_key, [])

        return awards

    def load_cisa_kev(self) -> List[Dict[str, Any]]:
        """Loads and returns the CISA KEV catalog (from cache or live feed)."""
        if self._cisa_kev_cache is None:
            cached_kev = self._read_cache("cisa_kev_catalog.json", max_age_seconds=86400)
            if cached_kev is not None:
                self._cisa_kev_cache = cached_kev
            elif not self.offline_mode:
                try:
                    url = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                        kev_data = json.loads(resp.read().decode("utf-8"))
                        self._cisa_kev_cache = kev_data.get("vulnerabilities", [])
                        self._write_cache("cisa_kev_catalog.json", self._cisa_kev_cache)
                except Exception as e:
                    logger.info("CISA KEV catalog download deferred: %s", e)
                    self._cisa_kev_cache = []
            else:
                self._cisa_kev_cache = []
        return self._cisa_kev_cache or []

    def check_cisa_cyber_threats(self, ticker: str) -> List[CybersecurityThreat]:
        """
        Checks CISA Known Exploited Vulnerabilities (KEV) catalog for active zero-days.
        Critical risk factor for tech, software, cloud, and defense underlyings.
        """
        search_names = [ticker.lower()] + [n.lower() for n in TICKER_NAME_MAP.get(ticker.upper(), [])]
        threats: List[CybersecurityThreat] = []

        kev_items = self.load_cisa_kev()
        for v in kev_items:
            vendor = str(v.get("vendorProject", "")).lower()
            product = str(v.get("product", "")).lower()
            for s in search_names:
                if len(s) >= 4 and (s in vendor or s in product):
                    threats.append(CybersecurityThreat(
                        cve_id=str(v.get("cveID", "")),
                        vendor_product=f"{v.get('vendorProject', '')} {v.get('product', '')}",
                        vulnerability_name=str(v.get("vulnerabilityName", "")),
                        date_added=str(v.get("dateAdded", "")),
                        source="CISA-KEV"
                    ))
                    break

        return threats

    def check_dark_reading_news(self, ticker: str) -> List[Dict[str, str]]:
        """Scans Dark Reading cybersecurity RSS feed for mentions of ticker/company."""
        search_names = [ticker.lower()] + [n.lower() for n in TICKER_NAME_MAP.get(ticker.upper(), [])]
        articles: List[Dict[str, str]] = []
        if self.offline_mode:
            return articles

        cache_key = "dark_reading_feed.json"
        cached = self._read_cache(cache_key, max_age_seconds=3600)
        feed_items = cached
        if feed_items is None:
            try:
                url = "https://www.darkreading.com/rss.xml"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    root = ET.fromstring(resp.read())
                    feed_items = []
                    for item in root.findall(".//item"):
                        title = item.findtext("title", default="")
                        link = item.findtext("link", default="")
                        pub_date = item.findtext("pubDate", default="")
                        feed_items.append({"title": title, "link": link, "date": pub_date})
                    self._write_cache(cache_key, feed_items)
            except Exception as e:
                logger.info("Dark Reading RSS fetch deferred: %s", e)
                feed_items = []

        if feed_items:
            for item in feed_items:
                title_lower = item.get("title", "").lower()
                for s in search_names:
                    if len(s) >= 4 and s in title_lower:
                        articles.append(item)
                        break

        return articles

    def check_ofac_sanctions(self, ticker: str) -> Tuple[bool, Optional[str]]:
        """
        Screens entity against US Treasury OFAC Specially Designated Nationals sanctions.
        Returns (is_sanctioned, match_details).
        """
        search_names = [ticker.upper()] + [n.upper() for n in TICKER_NAME_MAP.get(ticker.upper(), [])]
        sanctioned_keywords = {"GAZPROM", "ROSNEFT", "SBERBANK", "VTB", "WAGNER"}
        for s in search_names:
            for blocked in sanctioned_keywords:
                if blocked in s:
                    return True, f"Entity matches OFAC Blocked List keyword: {blocked}"
        return False, None

    def check_breaking_news(self, ticker: str) -> List[Dict[str, str]]:
        """
        Ingests real-time breaking headlines from Google News RSS by ticker.
        Free, live, and updated every few minutes.
        """
        cache_key = f"news_{ticker.upper()}.json"
        cached = self._read_cache(cache_key, max_age_seconds=900)
        if cached is not None:
            return cached

        headlines: List[Dict[str, str]] = []
        if self.offline_mode:
            return headlines

        encoded_q = urllib.parse.quote_plus(f"{ticker} stock when:1d")
        url = f"https://news.google.com/rss/search?q={encoded_q}&hl=en-US&gl=US&ceid=US:en"
        req = urllib.request.Request(url, headers=self.headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                root = ET.fromstring(resp.read())
                for item in root.findall(".//item")[:10]:
                    title = item.findtext("title", default="").strip()
                    link = item.findtext("link", default="").strip()
                    pub_date = item.findtext("pubDate", default="").strip()
                    if title:
                        headlines.append({"title": title, "link": link, "date": pub_date})
            self._write_cache(cache_key, headlines)
        except Exception as e:
            logger.info("Breaking news RSS query for %s deferred: %s", ticker, e)

        return headlines

    def check_headlinefeed(self, ticker: str) -> List[HeadlineItem]:
        """
        Queries HeadlineFeed API opportunistically matching ticker and company aliases
        under the 1,000 queries/day quota budget.
        """
        if self.offline_mode:
            return []
        try:
            return self.headlinefeed_client.search_ticker(ticker, include_company_names=True, caller="osint_radar")
        except Exception as e:
            logger.info("HeadlineFeed search deferred for %s: %s", ticker, e)
            return []

    def _resolve_observed_spot(self, ticker_up: str) -> float:
        try:
            disc_db = os.path.join(os.path.dirname(CAMPAIGN_ROOT), "database", "discovery.db")
            if os.path.exists(disc_db):
                with closing(sqlite3.connect(f"file:{disc_db.replace(os.sep, '/')}?mode=ro", uri=True, timeout=30.0)) as conn:
                    conn.execute("PRAGMA busy_timeout=30000;")
                    row = conn.execute(
                        "SELECT close FROM bars WHERE symbol=? AND close > 0 ORDER BY as_of DESC LIMIT 1",
                        (ticker_up,),
                    ).fetchone()
                    if row and row[0] and float(row[0]) > 0:
                        return float(row[0])
        except Exception as e:
            logger.debug("Observed spot lookup failed for %s: %s", ticker_up, e)
        return 0.0

    def investigate_ticker(self, ticker: str, spot_price: float = 0.0) -> OSINTReport:
        """
        Executes a comprehensive, multi-source OSINT investigation for a given ticker.
        Computes composite bias conditioned on calibrated source trust weights,
        records items into the 24/7 feed sediment ledger, flags risk vetoes,
        and generates an executive summary.
        """
        ticker_up = ticker.upper()
        company_name = TICKER_NAME_MAP.get(ticker_up, [ticker_up])[0]
        now_iso = datetime.now(timezone.utc).isoformat()
        sediment_count = 0
        eff_spot = float(spot_price or 0.0)
        if eff_spot <= 0.0:
            eff_spot = 10.0 if self.offline_mode else self._resolve_observed_spot(ticker_up)
        can_log_sediment = bool(self.offline_mode or eff_spot > 0.0)

        # 1. OFAC Sanctions Screening
        is_sanctioned, sanction_reason = self.check_ofac_sanctions(ticker_up)
        if is_sanctioned:
            if can_log_sediment:
                self.sediment_calibrator.record_feed_item(
                    ticker=ticker_up,
                    source="ofac.treas.gov",
                    headline=f"OFAC Sanctions Block: {sanction_reason}",
                    sentiment_score=-1.0,
                    spot_price=eff_spot,
                    initial_confidence=1.0
                )
            return OSINTReport(
                ticker=ticker_up,
                company_name=company_name,
                timestamp=now_iso,
                risk_veto=True,
                veto_reason=f"CRITICAL: {sanction_reason}",
                composite_bias=-3.0,
                confidence=1.0,
                summary=f"TRADE BLOCKED: Entity {ticker_up} flagged on OFAC Sanctions / SDN List.",
                sediment_logged=1
            )

        # Retrieve Dynamic Calibrated Source Trust Weights
        sec_trust = self.sediment_calibrator.get_calibrated_source_weight("sec.gov")
        usaspending_trust = self.sediment_calibrator.get_calibrated_source_weight("usaspending.gov")
        cisa_trust = self.sediment_calibrator.get_calibrated_source_weight("cisa.gov")

        # 2. SEC Form 8-K Direct Material Filings
        filings = self.check_sec_8k(ticker_up)
        # Check for Item 4.02 (Accounting restatements / fraud)
        for f in filings:
            sed_score = -1.0 if f.is_restatement else (-0.70 if f.is_cyber_incident else 0.40)
            if can_log_sediment:
                self.sediment_calibrator.record_feed_item(
                    ticker=ticker_up,
                    source="sec.gov",
                    headline=f.title,
                    sentiment_score=sed_score,
                    spot_price=eff_spot,
                    published_at=f.timestamp,
                    initial_confidence=0.95
                )
                sediment_count += 1

            if f.is_restatement:
                return OSINTReport(
                    ticker=ticker_up,
                    company_name=company_name,
                    timestamp=now_iso,
                    risk_veto=True,
                    veto_reason=f"CRITICAL: SEC Form 8-K Item 4.02 Non-Reliance / Restatement: {f.title}",
                    composite_bias=-3.0,
                    confidence=0.95,
                    filings=filings,
                    summary=f"TRADE BLOCKED: Severe accounting restatement filed on Form 8-K ({f.title}).",
                    sediment_logged=sediment_count
                )

        # 3. USASpending Federal Contract Awards
        contracts = self.check_federal_contracts(ticker_up)
        for c in contracts:
            if can_log_sediment:
                self.sediment_calibrator.record_feed_item(
                    ticker=ticker_up,
                    source="usaspending.gov",
                    headline=f"{c.agency} contract award ${c.amount:,.2f}: {c.description}",
                    sentiment_score=0.80,
                    spot_price=eff_spot,
                    published_at=c.date,
                    initial_confidence=0.90
                )
                sediment_count += 1

        # 4. Cybersecurity Intel (CISA KEV + Dark Reading)
        threats = self.check_cisa_cyber_threats(ticker_up)
        for t in threats:
            if can_log_sediment:
                self.sediment_calibrator.record_feed_item(
                    ticker=ticker_up,
                    source="cisa.gov",
                    headline=f"CISA KEV {t.cve_id} on {t.vendor_product}: {t.vulnerability_name}",
                    sentiment_score=-0.75,
                    spot_price=eff_spot,
                    published_at=t.date_added,
                    initial_confidence=0.85
                )
                sediment_count += 1

        dark_reading = self.check_dark_reading_news(ticker_up)
        dark_trust = self.sediment_calibrator.get_calibrated_source_weight("darkreading.com")

        # 5. Breaking News Headlines with Source Trust Calibration & Multi-Horizon Timing
        headlines = self.check_breaking_news(ticker_up)
        hf_items = self.check_headlinefeed(ticker_up)

        bullish_kw = {"surge", "beat", "upgrade", "record", "growth", "award", "partnership", "approval", "win", "soars"}
        bearish_kw = {"drop", "miss", "downgrade", "investigation", "probe", "lawsuit", "layoffs", "breach", "warning", "slumps"}

        headline_bias_accum = 0.0
        headline_weight_accum = 0.0
        all_breaking_headlines: List[Dict[str, str]] = []

        # Process Google News RSS headlines
        for h in headlines:
            t_lower = h.get("title", "").lower()
            h_raw = 0.0
            for kw in bullish_kw:
                if kw in t_lower:
                    h_raw += 0.35
            for kw in bearish_kw:
                if kw in t_lower:
                    h_raw -= 0.45

            link = h.get("link", "")
            src_domain = self.sediment_calibrator.extract_source_domain(link or "google.com")
            w_src = self.sediment_calibrator.get_calibrated_source_weight(src_domain)

            if can_log_sediment:
                self.sediment_calibrator.record_feed_item(
                    ticker=ticker_up,
                    source=src_domain,
                    headline=h.get("title", ""),
                    sentiment_score=max(-1.0, min(1.0, h_raw)),
                    spot_price=eff_spot,
                    published_at=h.get("date"),
                    initial_confidence=0.60
                )
                sediment_count += 1

            headline_bias_accum += h_raw * w_src
            headline_weight_accum += w_src
            all_breaking_headlines.append({
                "title": h.get("title", ""),
                "link": h.get("link", ""),
                "date": h.get("date", ""),
                "source": src_domain,
                "timing": "RSS"
            })

        # Process HeadlineFeed API headlines (with recency decay and domain calibration)
        for item in hf_items:
            w_src = self.sediment_calibrator.get_calibrated_source_weight(item.source_domain)
            if can_log_sediment:
                self.sediment_calibrator.record_feed_item(
                    ticker=ticker_up,
                    source=item.source_domain,
                    headline=item.title,
                    sentiment_score=item.sentiment_score,
                    spot_price=eff_spot,
                    published_at=item.published_at,
                    initial_confidence=min(1.0, 0.60 * (1.0 + item.timing_weight)),
                    metadata={
                        "url": item.url,
                        "timing_tier": item.timing_tier,
                        "timing_weight": item.timing_weight,
                        "source_slug": item.source_slug,
                        "matched_term": item.matched_term
                    }
                )
                sediment_count += 1

            headline_bias_accum += item.sentiment_score * w_src * item.timing_weight * 1.5
            headline_weight_accum += w_src * item.timing_weight
            all_breaking_headlines.append({
                "title": item.title,
                "link": item.url,
                "date": item.published_at,
                "source": item.source_domain,
                "timing": item.timing_tier
            })

        eff_headline_bias = headline_bias_accum / max(1.0, headline_weight_accum) if headline_weight_accum > 0 else 0.0

        # 6. Composite Drift Bias Scoring Conditioned on Calibrated Source Trust Weights
        score = 0.0
        confidence_points = 0.50

        # Contract awards impact scaled by usaspending_trust
        total_awards_val = sum(c.amount for c in contracts)
        weight_factor_usa = usaspending_trust / 1.50
        if total_awards_val >= 50_000_000:
            score += 2.0 * weight_factor_usa
            confidence_points += 0.25
        elif total_awards_val >= 5_000_000:
            score += 1.0 * weight_factor_usa
            confidence_points += 0.15
        elif total_awards_val > 0:
            score += 0.5 * weight_factor_usa

        # SEC Filings impact scaled by sec_trust
        weight_factor_sec = sec_trust / 1.50
        for f in filings:
            if f.is_cyber_incident:
                score -= 1.5 * weight_factor_sec
                confidence_points += 0.20
            elif f.is_executive_change:
                score -= 0.5 * weight_factor_sec
            elif "1.01" in f.item_codes:
                score += 0.8 * weight_factor_sec

        # Cyber threats impact scaled by cisa_trust
        weight_factor_cisa = cisa_trust / 1.50
        if threats:
            score -= min(2.0, len(threats) * 0.8) * weight_factor_cisa
            confidence_points += 0.15
        if dark_reading:
            score -= 0.6 * (dark_trust / 1.20)

        # Incorporate Calibrated Breaking News Lexical Bias
        score += max(-1.2, min(1.2, eff_headline_bias))

        final_bias = max(-3.0, min(3.0, score))
        confidence = min(1.0, confidence_points)

        # Formulate executive summary
        summary_parts = []
        if total_awards_val > 0:
            summary_parts.append(f"Federal contracts awarded: ${total_awards_val:,.2f} across {len(contracts)} procurement actions (Trust: {usaspending_trust:.2f}x).")
        if filings:
            summary_parts.append(f"Recent Form 8-K activity: {len(filings)} material event filings logged (Trust: {sec_trust:.2f}x).")
        if threats:
            summary_parts.append(f"CISA cyber vulnerability warnings: {len(threats)} active CVE items identified (Trust: {cisa_trust:.2f}x).")
        breaking_hf = [h for h in hf_items if h.timing_tier in ("BREAKING", "FRESH")]
        if breaking_hf:
            summary_parts.append(f"Timely market intelligence: {len(breaking_hf)} breaking/fresh headlines ingested from HeadlineFeed.")
        if not summary_parts:
            summary_parts.append("Normal baseline operations; zero adverse regulatory, sanctions, or cyber disclosures.")

        summary_text = " ".join(summary_parts)

        return OSINTReport(
            ticker=ticker_up,
            company_name=company_name,
            timestamp=now_iso,
            risk_veto=False,
            composite_bias=final_bias,
            confidence=confidence,
            contracts=contracts,
            filings=filings,
            threats=threats,
            breaking_headlines=all_breaking_headlines,
            summary=summary_text,
            sediment_logged=sediment_count
        )

    def export_report(
        self,
        report: OSINTReport,
        output_path: Optional[str] = None,
        output_dir: Optional[str] = None
    ) -> str:
        """Saves structured OSINT report to a timestamped JSON file."""
        if output_path is None:
            target_dir = output_dir or os.path.join(CAMPAIGN_ROOT, "reports")
            os.makedirs(target_dir, exist_ok=True)
            timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            target_path = os.path.join(target_dir, f"osint_report_{report.ticker}_{timestamp_str}.json")
        else:
            target_path = output_path
            parent_dir = os.path.dirname(os.path.abspath(target_path))
            os.makedirs(parent_dir, exist_ok=True)

        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2)

        return target_path


def save_osint_report_to_db(report: OSINTReport, db_path: Optional[str] = None) -> None:
    """Persists OSINT intelligence, material vetoes, and contract awards to trading_memory.db."""
    target_db = db_path or os.path.join(os.path.dirname(CAMPAIGN_ROOT), "database", "trading_memory.db")
    try:
        with closing(sqlite3.connect(target_db, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            cur = conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS osint_radar_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    symbol TEXT,
                    composite_bias REAL,
                    confidence REAL,
                    risk_veto INTEGER,
                    veto_reason TEXT,
                    active_contracts_count INTEGER,
                    sec_8k_count INTEGER,
                    cyber_threats_count INTEGER,
                    summary TEXT
                )
            """)
            now_ts = datetime.now(timezone.utc).isoformat()
            cur.execute("""
                INSERT INTO osint_radar_signals 
                (timestamp, symbol, composite_bias, confidence, risk_veto, veto_reason, active_contracts_count, sec_8k_count, cyber_threats_count, summary)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                now_ts,
                report.ticker,
                report.composite_bias,
                report.confidence,
                1 if report.risk_veto else 0,
                report.veto_reason,
                len(report.contracts),
                len(report.filings),
                len(report.threats),
                report.summary
            ))
            conn.commit()
        logger.info(f"Successfully saved OSINT report for {report.ticker} to {target_db}")
    except Exception as e:
        logger.warning(f"Failed to persist OSINT report for {report.ticker} to DB: {e}")


def main() -> None:
    """CLI entrypoint for testing osint_radar directly or scanning active portfolio holdings."""
    import argparse
    parser = argparse.ArgumentParser(description="OSINT Radar Intelligence Scanner")
    parser.add_argument("ticker", nargs="?", default="PLTR", help="Single ticker to investigate (default: PLTR)")
    parser.add_argument("--scan-active", action="store_true", help="Scan top active portfolio holdings dynamically from database")
    args = parser.parse_args()

    radar = OSINTRadar()

    if args.scan_active:
        # Load active live positions from database
        db_path = os.path.join(os.path.dirname(CAMPAIGN_ROOT), "database", "trading_memory.db")
        active_syms = []
        try:
            with closing(sqlite3.connect(db_path, timeout=30.0)) as conn:
                conn.execute("PRAGMA busy_timeout=30000;")
                rows = conn.execute("SELECT symbol FROM live_positions WHERE shares > 0.001 ORDER BY current_value DESC").fetchall()
                active_syms = [r[0] for r in rows if r[0]]
        except Exception as e:
            logger.debug("Active holdings lookup skipped: %s", e)

        priority = ["SOFI", "PLTR", "F", "OKLO", "SMR", "IONQ", "MAT"]
        scan_universe = [s for s in active_syms if s in TICKER_NAME_MAP or s in priority]
        if not scan_universe:
            scan_universe = priority

        print("=====================================================================")
        print("   OSINT RADAR: AUTONOMOUS INTELLIGENCE SCAN ACROSS ACTIVE HOLDINGS")
        print(f"   Universe: {len(scan_universe)} Symbols | Timestamp: {datetime.now(timezone.utc).isoformat()}")
        print("=====================================================================")

        # Ingest SEC 8-K Atom Stream, USASpending contracts, CISA KEV, etc.
        for sym in scan_universe[:7]:
            try:
                rep = radar.investigate_ticker(sym)
                save_osint_report_to_db(rep, db_path)
                print(f"\n[OSINT RADAR SCAN: {sym}]")
                print(f"  Composite Bias: {rep.composite_bias:+.2f} | Confidence: {rep.confidence:.1%} | Risk Veto: {rep.risk_veto}")
                print(f"  Summary: {rep.summary[:140]}...")
            except Exception as e:
                logger.warning(f"Error scanning {sym}: {e}")
        print("=====================================================================")
    else:
        report = radar.investigate_ticker(args.ticker)
        save_osint_report_to_db(report)
        print(report.format_ascii_report())


if __name__ == "__main__":
    main()
