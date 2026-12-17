#!/usr/bin/env python3
"""
headlinefeed_client.py - Timely HeadlineFeed API Client & Quota-Managed Sediment Feeder.
Part of the Autonomous GPU-Accelerated Quantitative Options Campaign and Trading System.

Integrates https://api.headlinefeed.dev/api/search with:
1. Strict 1,000 queries/day quota management and persistent tracking.
2. Opportunistic ticker and company name matching (e.g., 'SOFI'/'SoFi', 'WBD'/'Warner'/'WB').
3. Multi-horizon timing categorization:
   - BREAKING (<1h): Highest kinetic market-timing alpha.
   - FRESH (1h-4h): Pre-trade informational drift.
   - INTRADAY (4h-24h): Same-day market momentum.
   - MATURED (>24h): Sediment ready for retroactive truth assessment.
4. Intelligent caching with TTL to minimize redundant queries.
5. Domain normalization for seamless integration into Bayesian Source Trust Calibrator.
"""

from __future__ import annotations

import os
import sys
import json
import time
import re
import math
import hashlib
import logging
import random
import threading
import contextlib
import urllib.request
import urllib.parse
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional, Tuple, Set

if os.name == "nt":
    import msvcrt
else:
    import fcntl

_QUOTA_THREAD_LOCKS_GUARD = threading.Lock()
_QUOTA_THREAD_LOCKS: Dict[str, threading.RLock] = {}


def _get_quota_thread_lock(quota_file: str) -> threading.RLock:
    key = os.path.normcase(os.path.abspath(quota_file))
    with _QUOTA_THREAD_LOCKS_GUARD:
        lk = _QUOTA_THREAD_LOCKS.get(key)
        if lk is None:
            lk = threading.RLock()
            _QUOTA_THREAD_LOCKS[key] = lk
        return lk

logger = logging.getLogger("headlinefeed_client")

CAMPAIGN_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_CACHE = os.path.join(CAMPAIGN_ROOT, "data_cache", "headlinefeed")
DEFAULT_QUOTA_FILE = os.path.join(DEFAULT_DATA_CACHE, "headlinefeed_quota.json")
DEFAULT_CACHE_DIR = os.path.join(DEFAULT_DATA_CACHE, "cache")

os.makedirs(DEFAULT_DATA_CACHE, exist_ok=True)
os.makedirs(DEFAULT_CACHE_DIR, exist_ok=True)

# Default HeadlineFeed Bearer Token
DEFAULT_API_TOKEN = os.environ.get("HEADLINEFEED_API_KEY", "hlf_9bcc04594e8248369824f6f317fc8475")
SEARCH_ENDPOINT = "https://api.headlinefeed.dev/api/search"
SOURCES_ENDPOINT = "https://api.headlinefeed.dev/api/sources"

# Ticker to Search Term & Company Alias Map
TICKER_SEARCH_TERMS: Dict[str, List[str]] = {
    "SOFI": ["SOFI", "SoFi"],
    "HOOD": ["HOOD", "Robinhood"],
    "PLTR": ["PLTR", "Palantir"],
    "F": ["Ford"],
    "WBD": ["WBD", "Warner", "WB"],
    "NVDA": ["NVDA", "Nvidia"],
    "TSLA": ["TSLA", "Tesla"],
    "AAPL": ["AAPL", "Apple"],
    "MSFT": ["MSFT", "Microsoft"],
    "AMZN": ["AMZN", "Amazon"],
    "GOOG": ["GOOG", "Google", "Alphabet"],
    "GOOGL": ["GOOGL", "Google", "Alphabet"],
    "META": ["META", "Meta"],
    "AMD": ["AMD"],
    "INTC": ["INTC", "Intel"],
    "DIS": ["DIS", "Disney"],
    "NFLX": ["NFLX", "Netflix"],
    "BA": ["BA", "Boeing"],
    "LMT": ["LMT", "Lockheed"],
    "CRWD": ["CRWD", "CrowdStrike"],
    "PANW": ["PANW", "Palo Alto"],
    "CLOV": ["CLOV", "Clover Health"],
    "MARA": ["MARA", "Marathon"],
    "DJT": ["DJT", "Trump Media"],
    "OKLO": ["OKLO", "Oklo"],
    "SMR": ["SMR", "NuScale"],
    "APLD": ["APLD", "Applied Digital"],
    "IONQ": ["IONQ", "IonQ"],
    "LEU": ["LEU", "Centrus Energy"],
    "GLW": ["GLW", "Corning"],
    "MAT": ["MAT", "Mattel"],
    "NVO": ["NVO", "Novo Nordisk"],
    "RDW": ["RDW", "Redwire"],
    "QXO": ["QXO"],
    "TIC": ["TIC"],
    "NU": ["NU", "Nu Holdings", "Nubank"],
    "LEVI": ["LEVI", "Levi Strauss"],
    "T": ["AT&T"],
    "QCOM": ["QCOM", "Qualcomm"],
    "ARM": ["ARM", "Arm Holdings"],
    "HLIO": ["HLIO", "Helios Technologies"],
    "LUNR": ["LUNR", "Intuitive Machines"],
    "NNE": ["NNE", "Nano Nuclear"],
    "USAR": ["USAR", "USA Rare Earth"],
    "FISN": ["FISN"],
    "ABEO": ["ABEO", "Abeona"],
    "FSLY": ["FSLY", "Fastly"],
    "EWTX": ["EWTX", "Edgewise"],
    "NVAX": ["NVAX", "Novavax"],
    "ERAS": ["ERAS", "Erasca"],
    "ADT": ["ADT", "ADT Inc"],
    "BRZE": ["BRZE", "Braze"],
    "RRC": ["RRC", "Range Resources"],
    "LCII": ["LCII", "LCI Industries", "Lippert"],
    "NCLH": ["NCLH", "Norwegian Cruise"],
    "LW": ["LW", "Lamb Weston"],
    "PEP": ["PEP", "PepsiCo"],
    "LTM": ["LTM", "LATAM Airlines"],
    "REPL": ["REPL", "Replimune"],
    "VTYX": ["VTYX", "Ventyx"],
    "TERN": ["TERN", "Terns Pharmaceuticals"],
    "SYRE": ["SYRE", "Spyre"],
    "ALDX": ["ALDX", "Aldeyra"],
    "BCRX": ["BCRX", "BioCryst"],
    "DAWN": ["DAWN", "Day One Biopharmaceuticals"],
    "WFC": ["WFC", "Wells Fargo"],
    "UBER": ["UBER", "Uber"],
    "STZ": ["STZ", "Constellation Brands"],
    "VZ": ["VZ", "Verizon"],
    "CCL": ["CCL", "Carnival"],
    "FUBO": ["FUBO", "fuboTV"],
}

# Known Source Slugs to Canonical Web Domains
SLUG_DOMAIN_MAP: Dict[str, str] = {
    "investing-com": "investing.com",
    "techcrunch": "techcrunch.com",
    "pymnts": "pymnts.com",
    "livemint": "livemint.com",
    "al-jazeera": "aljazeera.com",
    "the-drive": "thedrive.com",
    "cryptoslate": "cryptoslate.com",
    "biztoc": "biztoc.com",
    "slashgear": "slashgear.com",
    "motley-fool": "fool.com",
    "marketwatch": "marketwatch.com",
    "bloomberg": "bloomberg.com",
    "reuters": "reuters.com",
    "cnbc": "cnbc.com",
    "financial-times": "ft.com",
    "forbes": "forbes.com",
    "wsj": "wsj.com",
    "wall-street-journal": "wsj.com",
    "bbc": "bbc.com",
    "bbc-news": "bbc.com",
    "cnn": "cnn.com",
    "seeking-alpha": "seekingalpha.com",
    "benzinga": "benzinga.com",
    "the-verge": "theverge.com",
    "arstechnica": "arstechnica.com",
    "coindesk": "coindesk.com",
    "cointelegraph": "cointelegraph.com",
    "barrons": "barrons.com",
    "associated-press": "apnews.com",
    "ap-news": "apnews.com",
    "business-insider": "businessinsider.com",
    "new-york-times": "nytimes.com",
    "nyt": "nytimes.com",
    "washington-post": "washingtonpost.com"
}


def normalize_headlinefeed_source(source_slug: str, url: str = "") -> str:
    """
    Normalizes a HeadlineFeed source slug or article URL into a canonical domain name.
    Examples:
      - "investing-com" -> "investing.com"
      - "https://www.pymnts.com/payments/123" -> "pymnts.com"
      - "the-drive" -> "thedrive.com"
    """
    if url and url.startswith("http"):
        try:
            parsed = urllib.parse.urlparse(url)
            netloc = parsed.netloc.lower()
            for prefix in ("www.", "news.", "feeds.", "amp."):
                if netloc.startswith(prefix):
                    netloc = netloc[len(prefix):]
            if netloc:
                return netloc
        except Exception:
            pass

    slug = (source_slug or "").strip().lower()
    if slug in SLUG_DOMAIN_MAP:
        return SLUG_DOMAIN_MAP[slug]

    for tld in ("-com", "-org", "-net", "-co", "-io", "-gov", "-edu"):
        if slug.endswith(tld):
            return slug[:-len(tld)] + "." + tld[1:]

    # Remove dashes if it resembles a domain or append .com
    cleaned = re.sub(r"[^a-z0-9\-]", "", slug)
    if cleaned:
        return f"{cleaned.replace('-', '')}.com"
    return "headlinefeed.dev"


@dataclass
class HeadlineItem:
    """Represents an enriched headline from HeadlineFeed."""
    title: str
    source_slug: str
    source_domain: str
    url: str
    published_at: str
    description: str
    ticker: str
    matched_term: str
    age_hours: float
    timing_tier: str       # BREAKING, FRESH, INTRADAY, MATURED
    timing_weight: float   # Exponential recency decay [0.0, 1.0]
    sentiment_score: float # Scored NLP sentiment [-1.0, 1.0]
    discovered_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HeadlineFeedQuotaManager:
    """
    Thread-safe and cross-process-safe persistent quota manager enforcing the 1,000 queries/day ceiling.
    Persists query consumption and timestamps to data_cache/headlinefeed/headlinefeed_quota.json.
    """

    def __init__(self, quota_file: str = DEFAULT_QUOTA_FILE, max_daily_budget: int = 950):
        self.quota_file = quota_file
        self.max_daily_budget = max_daily_budget  # Safe cushion below 1,000
        self.min_query_interval = 0.5  # Seconds between requests to prevent burst spikes
        self._last_request_time = 0.0
        self._last_known_state: Optional[Dict[str, Any]] = None
        self._load_or_reset()

    def _get_utc_today(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    @contextlib.contextmanager
    def _quota_lock(self, timeout: float = 10.0):
        """Serializes quota read-modify-write across both threads and Windows/POSIX processes."""
        tlock = _get_quota_thread_lock(self.quota_file)
        with tlock:
            lock_path = f"{self.quota_file}.lock"
            parent_dir = os.path.dirname(os.path.abspath(lock_path))
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            lf = None
            locked = False
            deadline = time.monotonic() + max(0.2, float(timeout))
            try:
                lf = open(lock_path, "a+b")
                while True:
                    try:
                        lf.seek(0)
                        if os.name == "nt":
                            msvcrt.locking(lf.fileno(), msvcrt.LK_NBLCK, 1)
                        else:
                            fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        locked = True
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            break
                        time.sleep(0.01 + random.uniform(0.0, 0.015))
                yield locked
            finally:
                if lf is not None:
                    if locked:
                        try:
                            lf.seek(0)
                            if os.name == "nt":
                                msvcrt.locking(lf.fileno(), msvcrt.LK_UNLCK, 1)
                            else:
                                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
                        except OSError:
                            pass
                    try:
                        lf.close()
                    except OSError:
                        pass

    def _read_file_with_retry(self) -> Optional[str]:
        """Reads quota file contents cleanly, retrying transient Windows sharing violations."""
        last_err: Optional[OSError] = None
        for attempt in range(10):
            try:
                with open(self.quota_file, "r", encoding="utf-8") as f:
                    return f.read()
            except FileNotFoundError:
                return None
            except OSError as exc:
                last_err = exc
                time.sleep(0.015 * (attempt + 1) + random.uniform(0.0, 0.015))
        if last_err is not None:
            raise last_err
        return None

    def _load_or_reset_unlocked(self) -> Dict[str, Any]:
        today_str = self._get_utc_today()
        default_state: Dict[str, Any] = {
            "date_utc": today_str,
            "queries_used": 0,
            "max_daily_budget": self.max_daily_budget,
            "queries_by_caller": {},
            "recent_queries": []
        }

        needs_save = False
        state = default_state
        try:
            raw_text = self._read_file_with_retry()
        except OSError as e:
            # Never wipe an existing quota file back to 0 on transient lock/permission contention.
            logger.warning("Transient I/O lock reading quota file; preserving last known state: %s", e)
            if self._last_known_state and self._last_known_state.get("date_utc") == today_str:
                return dict(self._last_known_state)
            return default_state

        if raw_text is None:
            needs_save = True
        else:
            try:
                data = json.loads(raw_text)
                if not isinstance(data, dict):
                    raise ValueError("Quota JSON root is not an object")
                if data.get("date_utc") == today_str:
                    state = data
                    if self.max_daily_budget and state.get("max_daily_budget") != self.max_daily_budget:
                        state["max_daily_budget"] = self.max_daily_budget
                else:
                    # New calendar day, reset counters (file handle is ALREADY closed!)
                    logger.info("HeadlineFeed quota reset for new UTC day: %s", today_str)
                    state = default_state
                    needs_save = True
            except Exception as e:
                logger.warning("Error parsing quota file, reinitializing: %s", e)
                state = default_state
                needs_save = True

        if needs_save:
            self._save_unlocked(state)
        self._last_known_state = dict(state)
        return state

    def _load_or_reset(self) -> Dict[str, Any]:
        with self._quota_lock():
            return self._load_or_reset_unlocked()

    def _save_unlocked(self, state: Dict[str, Any]) -> None:
        temp_file = f"{self.quota_file}.tmp.{os.getpid()}.{threading.get_ident()}"
        try:
            parent_dir = os.path.dirname(os.path.abspath(self.quota_file))
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            last_err: Optional[OSError] = None
            for attempt in range(12):
                try:
                    os.replace(temp_file, self.quota_file)
                    last_err = None
                    break
                except OSError as exc:
                    last_err = exc
                    time.sleep(0.025 * (attempt + 1) + random.uniform(0.0, 0.025))
            if last_err is not None:
                logger.warning("Deferred atomic replace of HeadlineFeed quota state after 12 retries: %s", last_err)
            else:
                self._last_known_state = dict(state)
        except Exception as e:
            logger.error("Failed to persist HeadlineFeed quota state: %s", e)
        finally:
            try:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
            except OSError:
                pass

    def _save(self, state: Dict[str, Any]) -> None:
        with self._quota_lock():
            self._save_unlocked(state)

    def can_query(self, count: int = 1) -> bool:
        """Returns True if there is remaining quota today for `count` queries."""
        state = self._load_or_reset()
        used = state.get("queries_used", 0)
        return (used + count) <= self.max_daily_budget

    def remaining_budget(self) -> int:
        """Returns number of queries remaining today."""
        state = self._load_or_reset()
        used = state.get("queries_used", 0)
        return max(0, self.max_daily_budget - used)

    def throttle(self) -> None:
        """Applies gentle rate spacing between queries."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self.min_query_interval:
            time.sleep(self.min_query_interval - elapsed)
        self._last_request_time = time.time()

    def record_query(self, term: str, count: int = 1, caller: str = "general") -> None:
        """Records consumption of queries atomically across threads and processes."""
        with self._quota_lock():
            state = self._load_or_reset_unlocked()
            state["queries_used"] = state.get("queries_used", 0) + count

            caller_counts = state.setdefault("queries_by_caller", {})
            caller_counts[caller] = caller_counts.get(caller, 0) + count

            recent = state.setdefault("recent_queries", [])
            recent.append({
                "term": term,
                "count": count,
                "caller": caller,
                "timestamp": datetime.now(timezone.utc).isoformat()
            })
            if len(recent) > 100:
                state["recent_queries"] = recent[-100:]

            self._save_unlocked(state)
            used_now = state["queries_used"]
        logger.info(
            "[HEADLINEFEED-QUOTA] Used %d/%d queries today (consumed %d by '%s' for '%s')",
            used_now, self.max_daily_budget, count, caller, term
        )

    def get_stats(self) -> Dict[str, Any]:
        """Returns comprehensive quota telemetry."""
        state = self._load_or_reset()
        return {
            "date_utc": state.get("date_utc"),
            "queries_used": state.get("queries_used", 0),
            "max_daily_budget": self.max_daily_budget,
            "remaining_budget": self.remaining_budget(),
            "burn_rate_pct": round(state.get("queries_used", 0) / max(1, self.max_daily_budget) * 100.0, 1),
            "queries_by_caller": state.get("queries_by_caller", {})
        }


class HeadlineFeedClient:
    """
    High-Performance, Quota-Managed HeadlineFeed API Client.
    Supports opportunistic searching, timing decay computation, sentiment scoring,
    and automatic sediment feeding.
    """

    def __init__(
        self,
        token: Optional[str] = None,
        cache_dir: str = DEFAULT_CACHE_DIR,
        quota_manager: Optional[HeadlineFeedQuotaManager] = None,
        cache_ttl_seconds: int = 900,  # 15 minutes cache TTL
        offline_mode: bool = False
    ):
        self.token = token or DEFAULT_API_TOKEN
        self.cache_dir = cache_dir
        self.cache_ttl = cache_ttl_seconds
        self.offline_mode = offline_mode
        self.quota_mgr = quota_manager or HeadlineFeedQuotaManager()
        self._memory_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}

        os.makedirs(self.cache_dir, exist_ok=True)

    def _get_cache_key(self, title: str, start_date: Optional[str], end_date: Optional[str], source: Optional[str]) -> str:
        raw = f"{title.lower()}:{start_date}:{end_date}:{source}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _read_cache(self, cache_key: str) -> Optional[Dict[str, Any]]:
        # Check memory cache
        if cache_key in self._memory_cache:
            ts, val = self._memory_cache[cache_key]
            if time.time() - ts < self.cache_ttl:
                return val

        # Check disk cache
        path = os.path.join(self.cache_dir, f"{cache_key}.json")
        if os.path.exists(path):
            try:
                mtime = os.path.getmtime(path)
                if time.time() - mtime < self.cache_ttl:
                    with open(path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    self._memory_cache[cache_key] = (time.time(), data)
                    return data
            except Exception:
                pass
        return None

    def _write_cache(self, cache_key: str, data: Dict[str, Any]) -> None:
        self._memory_cache[cache_key] = (time.time(), data)
        path = os.path.join(self.cache_dir, f"{cache_key}.json")
        tmp_path = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp_path, path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass

    def search(
        self,
        title: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        source: Optional[str] = None,
        caller: str = "general"
    ) -> Dict[str, Any]:
        """
        Executes a search query against https://api.headlinefeed.dev/api/search.
        Honors daily quota limits, cache TTL, and rate spacing.
        """
        title_clean = (title or "").strip()
        if not title_clean:
            return {"headlines": [], "total": 0}

        cache_key = self._get_cache_key(title_clean, start_date, end_date, source)
        cached = self._read_cache(cache_key)
        if cached is not None:
            logger.debug("[HEADLINEFEED] Serving cached search for '%s' (%s)", title_clean, cache_key[:8])
            return cached

        if self.offline_mode:
            logger.debug("[HEADLINEFEED] Offline mode enabled, returning empty results for '%s'", title_clean)
            return {"headlines": [], "total": 0}

        # Verify daily quota budget
        if not self.quota_mgr.can_query(count=1):
            logger.warning("[HEADLINEFEED] Daily quota limit reached (%d). Skipping live query for '%s'", self.quota_mgr.max_daily_budget, title_clean)
            return {"headlines": [], "total": 0, "quota_exceeded": True}

        # Construct payload
        payload: Dict[str, Any] = {"title": title_clean}
        if start_date and end_date:
            payload["startDate"] = start_date
            payload["endDate"] = end_date
        if source:
            payload["source"] = source

        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "User-Agent": "Autonomous-Trading-Sediment-Engine/1.0"
        }

        self.quota_mgr.throttle()
        req = urllib.request.Request(
            SEARCH_ENDPOINT,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST"
        )

        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                if resp.status == 200:
                    raw_data = resp.read().decode("utf-8")
                    data = json.loads(raw_data)
                    self.quota_mgr.record_query(term=title_clean, count=1, caller=caller)
                    self._write_cache(cache_key, data)
                    return data
                elif resp.status == 429:
                    logger.error("[HEADLINEFEED] Rate limit HTTP 429 received from server.")
                    return {"headlines": [], "total": 0, "rate_limited": True}
                else:
                    logger.warning("[HEADLINEFEED] HTTP response %d: %s", resp.status, resp.reason)
                    return {"headlines": [], "total": 0}
        except urllib.error.HTTPError as e:
            if e.code == 429:
                logger.error("[HEADLINEFEED] HTTP 429 Too Many Requests: %s", e)
            else:
                logger.warning("[HEADLINEFEED] HTTP Error %d querying '%s': %s", e.code, title_clean, e)
            return {"headlines": [], "total": 0}
        except Exception as e:
            logger.info("[HEADLINEFEED] Search request deferred for '%s': %s", title_clean, e)
            return {"headlines": [], "total": 0}

    def score_headline_sentiment(self, text: str) -> float:
        """
        Fast keyword-based sentiment scorer for financial headlines.
        Returns float in [-1.0, 1.0].
        """
        t_low = text.lower()
        score = 0.0

        bullish_kw = {
            "surge": 0.50, "soars": 0.50, "record": 0.40, "beat": 0.45,
            "buyback": 0.55, "merger": 0.40, "acquisition": 0.45, "deal": 0.35,
            "approval": 0.50, "upgrade": 0.45, "profit": 0.35, "growth": 0.35,
            "rally": 0.40, "partnership": 0.35, "outperform": 0.40, "breakthrough": 0.50
        }
        bearish_kw = {
            "slump": -0.50, "plunge": -0.55, "sink": -0.50, "rout": -0.50,
            "recall": -0.45, "lawsuit": -0.45, "sued": -0.45, "probe": -0.45,
            "investigation": -0.45, "downgrade": -0.50, "warning": -0.40,
            "loss": -0.35, "missed": -0.45, "tumbles": -0.50, "fraud": -0.80,
            "breach": -0.50, "layoffs": -0.35, "antitrust": -0.45
        }

        for kw, w in bullish_kw.items():
            if re.search(r'\b' + re.escape(kw) + r'\b', t_low):
                score += w
        for kw, w in bearish_kw.items():
            if re.search(r'\b' + re.escape(kw) + r'\b', t_low):
                score += w

        return max(-1.0, min(1.0, score))

    def compute_timing_metrics(self, published_at_str: str) -> Tuple[float, str, float]:
        """
        Computes (age_hours, timing_tier, timing_weight) from publishedAt timestamp.
        Timing weight uses exponential decay: exp(-age_hours / 16.0).
        """
        now = datetime.now(timezone.utc)
        age_hours = 0.0

        if published_at_str:
            try:
                # Parse ISO-8601 timestamps like "2026-10-07T14:30:11.000Z" (Py3.10-safe fractional digits)
                cleaned_ts = re.sub(
                    r"\.(\d+)",
                    lambda m: "." + (m.group(1)[:6]).ljust(6, "0"),
                    str(published_at_str).strip(),
                )
                if cleaned_ts.endswith(("Z", "z")):
                    cleaned_ts = cleaned_ts[:-1] + "+00:00"
                cleaned_ts = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", cleaned_ts)
                pub_dt = datetime.fromisoformat(cleaned_ts)
                if pub_dt.tzinfo is None:
                    pub_dt = pub_dt.replace(tzinfo=timezone.utc)
                age_hours = max(0.0, (now - pub_dt).total_seconds() / 3600.0)
            except Exception:
                age_hours = 2.0  # Default fallback age

        if age_hours < 1.0:
            timing_tier = "BREAKING"
        elif age_hours < 4.0:
            timing_tier = "FRESH"
        elif age_hours < 24.0:
            timing_tier = "INTRADAY"
        else:
            timing_tier = "MATURED"

        # Exponential recency weighting: 1h -> 0.94, 4h -> 0.78, 24h -> 0.22, 72h -> 0.01
        timing_weight = math.exp(-age_hours / 16.0)
        return age_hours, timing_tier, timing_weight

    def search_ticker(
        self,
        ticker: str,
        include_company_names: bool = True,
        max_results: int = 25,
        caller: str = "osint"
    ) -> List[HeadlineItem]:
        """
        Opportunistically searches for a ticker and company aliases.
        Examples:
          - ticker='SOFI' searches 'SOFI' and 'SoFi'
          - ticker='WBD' searches 'WBD', 'Warner', 'WB'
        Deduplicates results by URL and title, attaches sentiment and timing metrics.
        """
        ticker_up = (ticker or "").strip().upper()
        if not ticker_up:
            return []

        search_terms: List[str] = [ticker_up]
        if include_company_names and ticker_up in TICKER_SEARCH_TERMS:
            for term in TICKER_SEARCH_TERMS[ticker_up]:
                if term not in search_terms:
                    search_terms.append(term)

        # Cap search terms based on quota health
        rem_budget = self.quota_mgr.remaining_budget()
        if rem_budget < 100:
            # Low budget mode: query only the primary term
            search_terms = search_terms[:1]
        elif rem_budget < 300:
            # Medium budget: query up to 2 terms
            search_terms = search_terms[:2]

        raw_headlines: List[Dict[str, Any]] = []
        for term in search_terms:
            res = self.search(title=term, caller=caller)
            hl_list = res.get("headlines", [])
            for h in hl_list:
                h["_matched_term"] = term
            raw_headlines.extend(hl_list)

        # Deduplicate by URL or Title
        seen_keys: Set[str] = set()
        deduped: List[HeadlineItem] = []

        for h in raw_headlines:
            title = (h.get("title") or "").strip()
            url = (h.get("url") or "").strip()
            if not title:
                continue

            unique_key = url if url else title.lower()
            if unique_key in seen_keys:
                continue
            seen_keys.add(unique_key)

            source_slug = h.get("source", "headlinefeed")
            source_domain = normalize_headlinefeed_source(source_slug, url=url)
            pub_at = h.get("publishedAt", "")
            desc = (h.get("description") or "").strip()
            matched_term = h.get("_matched_term", ticker_up)

            full_text = f"{title} {desc}"
            sentiment = self.score_headline_sentiment(full_text)
            age_hours, timing_tier, timing_weight = self.compute_timing_metrics(pub_at)

            item = HeadlineItem(
                title=title,
                source_slug=source_slug,
                source_domain=source_domain,
                url=url,
                published_at=pub_at,
                description=desc,
                ticker=ticker_up,
                matched_term=matched_term,
                age_hours=round(age_hours, 2),
                timing_tier=timing_tier,
                timing_weight=round(timing_weight, 4),
                sentiment_score=round(sentiment, 3)
            )
            deduped.append(item)

        # Sort by published_at / timing_weight descending (freshest first)
        deduped.sort(key=lambda x: (x.timing_weight, x.published_at), reverse=True)
        return deduped[:max_results]

    def get_available_sources(self) -> List[str]:
        """
        Retrieves available sources catalog from https://api.headlinefeed.dev/api/sources.
        Public endpoint, cached for 24 hours. Does not consume the 1,000 search quota.
        """
        cache_file = os.path.join(self.cache_dir, "available_sources.json")
        if os.path.exists(cache_file):
            try:
                mtime = os.path.getmtime(cache_file)
                if time.time() - mtime < 86400:
                    with open(cache_file, "r", encoding="utf-8") as f:
                        return json.load(f).get("sources", [])
            except Exception:
                pass

        if self.offline_mode:
            return list(SLUG_DOMAIN_MAP.keys())

        try:
            req = urllib.request.Request(SOURCES_ENDPOINT, headers={"User-Agent": "Autonomous-Trading/1.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    sources = data.get("sources", [])
                    tmp_cache = f"{cache_file}.tmp.{os.getpid()}.{threading.get_ident()}"
                    try:
                        with open(tmp_cache, "w", encoding="utf-8") as f:
                            json.dump(data, f)
                        os.replace(tmp_cache, cache_file)
                    finally:
                        if os.path.exists(tmp_cache):
                            try:
                                os.remove(tmp_cache)
                            except OSError:
                                pass
                    return sources
        except Exception as e:
            logger.info("Could not refresh HeadlineFeed sources catalog: %s", e)

        return list(SLUG_DOMAIN_MAP.keys())


if __name__ == "__main__":
    client = HeadlineFeedClient()
    print("HeadlineFeed Quota Stats:", client.quota_mgr.get_stats())
    target = sys.argv[1] if len(sys.argv) > 1 else "SOFI"
    print(f"Searching for ticker: {target}")
    results = client.search_ticker(target)
    print(f"Found {len(results)} headlines for {target}:")
    for r in results[:5]:
        print(f"[{r.timing_tier}] ({r.source_domain}) {r.title}")
        print(f"       Published: {r.published_at} | Sentiment: {r.sentiment_score:+0.2f} | Weight: {r.timing_weight:0.3f}")
