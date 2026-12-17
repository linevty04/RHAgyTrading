import os
import re
import json
import sqlite3
import hashlib
import urllib.request
import xml.etree.ElementTree as ET
from contextlib import closing
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "feeds_config.json")
DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "database", "trading_memory.db")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}


def _parse_iso_pub(ts_s: str) -> datetime:
    norm = re.sub(r"\.(\d+)", lambda m: "." + (m.group(1)[:6]).ljust(6, "0"), str(ts_s).strip())
    if norm.endswith(("Z", "z")):
        norm = norm[:-1] + "+00:00"
    norm = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", norm)
    dt = datetime.fromisoformat(norm)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def init_db():
    with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
        conn.execute("PRAGMA busy_timeout=30000;")
        conn.execute("PRAGMA journal_mode=WAL;")
        cur = conn.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS articles (
            id TEXT PRIMARY KEY,
            feed_name TEXT,
            category TEXT,
            title TEXT,
            description TEXT,
            link TEXT,
            pub_date TEXT,
            discovered_at TEXT,
            processed INTEGER DEFAULT 0
        )
        """)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS trades (
            order_id TEXT PRIMARY KEY,
            symbol TEXT,
            side TEXT,
            quantity REAL,
            price REAL,
            order_type TEXT,
            status TEXT,
            catalyst_rationale TEXT,
            created_at TEXT,
            average_cost REAL,
            realized_pnl REAL
        )
        """)
        t_cols = {r[1] for r in cur.execute("PRAGMA table_info(trades)").fetchall()}
        if "average_cost" not in t_cols:
            try:
                cur.execute("ALTER TABLE trades ADD COLUMN average_cost REAL")
            except Exception:
                pass
        if "realized_pnl" not in t_cols:
            try:
                cur.execute("ALTER TABLE trades ADD COLUMN realized_pnl REAL")
            except Exception:
                pass
        cur.execute("""
        CREATE TABLE IF NOT EXISTS portfolio_snapshots (
            timestamp TEXT PRIMARY KEY,
            total_value REAL,
            equity_value REAL,
            cash REAL,
            buying_power REAL,
            options_value REAL DEFAULT 0.0,
            unsettled_funds REAL DEFAULT 0.0
        )
        """)
        ps_cols = {r[1] for r in cur.execute("PRAGMA table_info(portfolio_snapshots)").fetchall()}
        if "options_value" not in ps_cols:
            try:
                cur.execute("ALTER TABLE portfolio_snapshots ADD COLUMN options_value REAL DEFAULT 0.0")
            except Exception:
                pass
        if "unsettled_funds" not in ps_cols:
            try:
                cur.execute("ALTER TABLE portfolio_snapshots ADD COLUMN unsettled_funds REAL DEFAULT 0.0")
            except Exception:
                pass
        conn.commit()

def _fetch_single_feed(feed):
    name = feed["name"]
    url = feed["url"]
    cat = feed.get("category", "general")
    articles = []
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=6) as resp:
            content = resp.read()
            root = ET.fromstring(content)
            items = root.findall(".//item")
            if not items:
                items = root.findall(".//{http://www.w3.org/2005/Atom}entry")

            for item in items:
                title = (item.findtext("title") or item.findtext("{http://www.w3.org/2005/Atom}title") or "").strip()
                desc = (item.findtext("description") or item.findtext("{http://www.w3.org/2005/Atom}summary") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub_date = (item.findtext("pubDate") or item.findtext("{http://www.w3.org/2005/Atom}published") or item.findtext("{http://www.w3.org/2005/Atom}updated") or "").strip()

                if not title or not pub_date:
                    continue

                # Strict freshness gate: reject articles older than 48 hours
                try:
                    from email.utils import parsedate_to_datetime
                    dt = parsedate_to_datetime(pub_date) if "," in pub_date else _parse_iso_pub(pub_date)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    age_sec = (datetime.now(timezone.utc) - dt).total_seconds()
                    if age_sec < -3600 or age_sec > 172800:
                        continue
                except Exception:
                    continue

                article_id = hashlib.sha256(f"{name}:{title}:{link}".encode("utf-8")).hexdigest()
                now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
                articles.append((article_id, name, cat, title, desc, link, pub_date, now_str))
    except Exception:
        pass
    return articles

def collect_feeds():
    init_db()
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    feeds = config.get("feeds", [])
    all_articles = []

    # Parallelize fetch across 12 worker threads
    with ThreadPoolExecutor(max_workers=12) as executor:
        futures = [executor.submit(_fetch_single_feed, feed) for feed in feeds]
        for f in as_completed(futures):
            try:
                res = f.result()
                if res:
                    all_articles.extend(res)
            except Exception:
                pass

    new_count = 0
    with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
        conn.execute("PRAGMA busy_timeout=30000;")
        cur = conn.cursor()
        for art in all_articles:
            cur.execute(
                "INSERT OR IGNORE INTO articles (id, feed_name, category, title, description, link, pub_date, discovered_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                art
            )
            if cur.rowcount > 0:
                new_count += 1
        conn.commit()

    # Opportunistic HeadlineFeed integration (spread across 1,000 queries/day quota)
    try:
        hf_new = collect_headlinefeed_opportunistic(max_tickers=2)
        new_count += hf_new
    except Exception:
        pass

    return new_count

def collect_headlinefeed_opportunistic(max_tickers: int = 2) -> int:
    """
    Opportunistically polls HeadlineFeed API for high-conviction target tickers
    without exceeding the 1,000 queries/day quota.
    Deduplicates and saves articles into database/trading_memory.db.
    """
    try:
        try:
            from .headlinefeed_client import HeadlineFeedClient
        except ImportError:
            from headlinefeed_client import HeadlineFeedClient
        client = HeadlineFeedClient()
        if not client.quota_mgr.can_query(count=1):
            return 0

        # Dynamically rotate through all active portfolio holdings and priority tickers
        active_syms = []
        try:
            with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn_u:
                conn_u.execute("PRAGMA busy_timeout=30000;")
                rows = conn_u.execute("SELECT symbol FROM live_positions WHERE shares > 1e-6 ORDER BY current_value DESC").fetchall()
            active_syms = [r[0] for r in rows if r[0]]
        except Exception:
            pass

        base_priority = ["SOFI", "WBD", "HOOD", "PLTR", "F", "NVDA", "TSLA", "OKLO", "SMR", "APLD", "IONQ"]
        combined = []
        for s in active_syms + base_priority:
            if s not in combined:
                combined.append(s)

        target_universe = combined if combined else base_priority
        now_dt = datetime.now(timezone.utc)
        idx_offset = (now_dt.hour * 4 + now_dt.minute // 15) % len(target_universe)
        cycle_targets = [target_universe[(idx_offset + i) % len(target_universe)] for i in range(max_tickers)]

        all_items = []
        for ticker in cycle_targets:
            if not client.quota_mgr.can_query(count=1):
                break
            items = client.search_ticker(ticker, include_company_names=True, max_results=15, caller="parent_campaign")
            all_items.extend(items)

        if not all_items:
            return 0

        new_count = 0
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
        with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            cur = conn.cursor()
            for item in all_items:
                art_id = hashlib.sha256(f"headlinefeed:{item.source_domain}:{item.title}:{item.url}".encode("utf-8")).hexdigest()
                feed_name = f"HeadlineFeed:{item.source_domain}"
                pub_date = item.published_at or now_str
                cur.execute(
                    "INSERT OR IGNORE INTO articles (id, feed_name, category, title, description, link, pub_date, discovered_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (art_id, feed_name, "headlinefeed", item.title, item.description, item.url, pub_date, now_str)
                )
                if cur.rowcount > 0:
                    new_count += 1
            conn.commit()
        return new_count
    except Exception:
        return 0

if __name__ == "__main__":
    count = collect_feeds()
    print(f"Collected and saved {count} new articles to database.")
