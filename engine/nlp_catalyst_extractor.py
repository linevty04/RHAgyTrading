import os
import re
import json
import sqlite3
from collections import defaultdict
from contextlib import closing

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "database", "trading_memory.db")

# Known company to ticker mapping
COMPANY_TICKER_MAP = {
    "nvidia": "NVDA",
    "novo nordisk": "NVO",
    "tesla": "TSLA",
    "apple": "AAPL",
    "microsoft": "MSFT",
    "amazon": "AMZN",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "meta": "META",
    "warner": "WBD",
    "wb": "WBD",
    "warner bros": "WBD",
    "warner bros. discovery": "WBD",
    "sofi": "SOFI",
    "social finance": "SOFI",
    "robinhood": "HOOD",
    "hood": "HOOD",
    "palantir": "PLTR",
    "pltr": "PLTR",
    "ford": "F",
    "ford motor": "F",
    "paramount": "PARA",
    "mattel": "MAT",
    "qxo": "QXO",
    "eli lilly": "LLY",
    "broadcom": "AVGO",
    "amd": "AMD",
    "intel": "INTC",
    "qualcomm": "QCOM",
    "taiwan semiconductor": "TSM",
    "tsmc": "TSM",
    "exxon": "XOM",
    "chevron": "CVX",
    "verizon": "VZ",
    "at&t": "T",
    "disney": "DIS",
    "netflix": "NFLX",
    "trump media": "DJT",
    "uber": "UBER",
    "international paper": "IP",
    "boeing": "BA",
    "lockheed": "LMT",
    "pfizer": "PFE",
    "moderna": "MRNA",
    "oklo": "OKLO",
    "nuscale": "SMR",
    "smr": "SMR",
    "applied digital": "APLD",
    "apld": "APLD",
    "ionq": "IONQ",
    "centrus": "LEU",
    "redwire": "RDW",
    "corning": "GLW",
    "crowdstrike": "CRWD",
    "crwd": "CRWD",
    "arm holdings": "ARM"
}

SEDIMENT_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Options_Trading_Campaign", "data_cache", "sediment", "sediment_ledger.db")
_DEFAULT_SEDIMENT_DB_PATH = SEDIMENT_DB_PATH
SHARED_SEDIMENT_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "database", "sediment_ledger.db")

def get_calibrated_source_weights():
    weights = {
        "sec.gov": 2.00,
        "usaspending.gov": 1.95,
        "cisa.gov": 1.85,
        "wsj.com": 1.35,
        "bloomberg.com": 1.35,
        "reuters.com": 1.30,
        "cnbc.com": 1.15,
        "marketwatch.com": 1.10,
        "fool.com": 0.85,
        "benzinga.com": 0.90,
        "yahoo.com": 0.90,
        "unknown": 1.00
    }
    cand_paths = (SEDIMENT_DB_PATH, SHARED_SEDIMENT_DB_PATH) if SEDIMENT_DB_PATH == _DEFAULT_SEDIMENT_DB_PATH else (SEDIMENT_DB_PATH,)
    for cand_path in cand_paths:
        if os.path.exists(cand_path):
            try:
                with closing(sqlite3.connect(f"file:{cand_path}?mode=ro", uri=True, timeout=30.0)) as s_conn:
                    s_conn.execute("PRAGMA busy_timeout=30000;")
                    s_cur = s_conn.cursor()
                    rows = s_cur.execute("SELECT source_domain, calibrated_weight FROM source_trust_registry").fetchall()
                    if rows:
                        for dom, w in rows:
                            if dom and w:
                                weights[dom.lower()] = float(w)
                        break
            except Exception:
                pass
    return weights

def extract_domain_from_feed(feed_name: str) -> str:
    feed_low = (feed_name or "").lower()
    if feed_low.startswith("headlinefeed:"):
        return feed_low.split("headlinefeed:", 1)[1].strip()
    if "wsj" in feed_low or "wall street journal" in feed_low:
        return "wsj.com"
    if "bloomberg" in feed_low:
        return "bloomberg.com"
    if "reuters" in feed_low:
        return "reuters.com"
    if "cnbc" in feed_low:
        return "cnbc.com"
    if "marketwatch" in feed_low:
        return "marketwatch.com"
    if "sec" in feed_low or "edgar" in feed_low:
        return "sec.gov"
    if "usaspending" in feed_low or "contract" in feed_low:
        return "usaspending.gov"
    if "cisa" in feed_low:
        return "cisa.gov"
    if "benzinga" in feed_low:
        return "benzinga.com"
    if "yahoo" in feed_low:
        return "yahoo.com"
    return "unknown"

# High-impact catalyst keyword weights
CATALYST_KEYWORDS = {
    "buyback": 2.5,
    "share repurchase": 2.5,
    "surge": 2.0,
    "record": 2.0,
    "breakthrough": 2.2,
    "approval": 2.0,
    "clinical trial": 2.2,
    "acquisition": 2.0,
    "merger": 2.0,
    "takeover": 2.0,
    "deal": 1.5,
    "earnings": 1.8,
    "profit": 1.5,
    "revenue": 1.5,
    "contract": 1.7,
    "obesity": 2.0,
    "ai": 1.6,
    "patent": 1.5,
    "rally": 1.6,
    "beat": 1.5,
    "raises guidance": 2.5,
    "soars": 2.0,
    "outperform": 1.8,
    "upgrade": 1.8
}

NEGATIVE_KEYWORDS = {
    "slump": -2.0,
    "plunge": -2.2,
    "sink": -2.0,
    "rout": -2.0,
    "recall": -1.8,
    "lawsuit": -1.8,
    "sued": -1.8,
    "antitrust": -1.8,
    "investigation": -1.8,
    "loss": -1.4,
    "missed": -1.8,
    "drops": -1.5,
    "tumbles": -2.0,
    "warning": -1.6,
    "downgrade": -1.8,
    "insolvency": -2.5,
    "fraud": -3.0
}

_COMPILED_COMPANY_PATTERNS = [
    (re.compile(r'\b' + re.escape(company) + r'\b'), ticker)
    for company, ticker in COMPANY_TICKER_MAP.items()
]
_COMPILED_TICKER_PATTERNS = [
    (re.compile(r'\b' + re.escape(ticker) + r'\b'), ticker)
    for ticker in sorted(set(COMPANY_TICKER_MAP.values()) | {"ARM"})
    if len(ticker) >= 2
]
_COMPILED_CATALYST_KEYWORDS = [
    (re.compile(r'\b' + re.escape(kw) + r'\b'), weight)
    for kw, weight in CATALYST_KEYWORDS.items()
]
_COMPILED_NEGATIVE_KEYWORDS = [
    (re.compile(r'\b' + re.escape(nkw) + r'\b'), nweight)
    for nkw, nweight in NEGATIVE_KEYWORDS.items()
]

def extract_catalysts(min_score=1.0, include_processed=True):
    ticker_scores = defaultdict(lambda: {"score": 0.0, "mentions": 0, "articles": [], "sentiment": 0.0})
    osint_signals = {}
    with closing(sqlite3.connect(DB_PATH, timeout=30.0)) as conn:
        conn.execute("PRAGMA busy_timeout=30000;")
        cur = conn.cursor()

        src_weights = get_calibrated_source_weights()

        if include_processed:
            cur.execute("SELECT id, title, description, feed_name, pub_date FROM articles ORDER BY id DESC LIMIT 2500")
        else:
            cur.execute("SELECT id, title, description, feed_name, pub_date FROM articles WHERE processed = 0")
        rows = cur.fetchall()

        processed_ids = []

        for row in rows:
            art_id, title, desc, feed, pub_date = row
            processed_ids.append(art_id)
            full_text = f"{title} {desc}".lower()

            # Find mentioned tickers/companies
            found_tickers = set()
            for pattern, ticker in _COMPILED_COMPANY_PATTERNS:
                if pattern.search(full_text):
                    found_tickers.add(ticker)

            # Also search for standalone uppercase ticker symbols in title
            if title:
                for pattern, ticker in _COMPILED_TICKER_PATTERNS:
                    if pattern.search(title):
                        found_tickers.add(ticker)

            if not found_tickers:
                continue

            # Determine source domain, dynamic Bayesian trust weight, and multi-horizon recency decay
            src_dom = extract_domain_from_feed(feed)
            w_src = src_weights.get(src_dom.lower(), src_weights.get("unknown", 1.0))
            recency_mult = 1.0
            if pub_date:
                try:
                    from email.utils import parsedate_to_datetime
                    from datetime import datetime, timezone
                    import math
                    pub_s = str(pub_date).strip()
                    if ',' in pub_s:
                        dt = parsedate_to_datetime(pub_s)
                    else:
                        norm_s = re.sub(r"\.(\d+)", lambda m: "." + (m.group(1)[:6]).ljust(6, "0"), pub_s).replace('Z', '+00:00')
                        dt = datetime.fromisoformat(norm_s)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    age_h = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 3600.0)
                    recency_mult = max(0.25, math.exp(-age_h / 16.0))
                except Exception:
                    recency_mult = 0.85
            eff_w = w_src * recency_mult

            # Score text with calibrated Bayesian trust weighting & recency decay
            catalyst_score = 0.0
            sentiment_score = 0.0
            for kw_pat, weight in _COMPILED_CATALYST_KEYWORDS:
                if kw_pat.search(full_text):
                    catalyst_score += weight * eff_w
                    sentiment_score += weight * eff_w

            for nkw_pat, nweight in _COMPILED_NEGATIVE_KEYWORDS:
                if nkw_pat.search(full_text):
                    catalyst_score += abs(nweight) * 0.5 * eff_w # counts toward volatility/volume
                    sentiment_score += nweight * eff_w

            for ticker in found_tickers:
                entry = ticker_scores[ticker]
                entry["score"] += max(catalyst_score, 1.0 * eff_w)
                entry["sentiment"] += sentiment_score
                entry["mentions"] += 1
                if len(entry["articles"]) < 4:
                    entry["articles"].append({"title": title, "feed": feed, "date": pub_date, "weight": round(eff_w, 2)})

        # Mark only fetched rows as processed
        if processed_ids:
            for i in range(0, len(processed_ids), 500):
                batch_ids = processed_ids[i:i + 500]
                placeholders = ",".join("?" for _ in batch_ids)
                cur.execute(f"UPDATE articles SET processed = 1 WHERE processed = 0 AND id IN ({placeholders})", batch_ids)
            conn.commit()

        # Bridge live 15-minute discovery.db catalysts (NewsWorker, OSINTWorker, IntelligenceWorker LLM)
        disc_db_path = os.path.join(os.path.dirname(DB_PATH), "discovery.db")
        if os.path.exists(disc_db_path):
            try:
                from datetime import datetime, timezone, timedelta
                cutoff_iso = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
                with closing(sqlite3.connect(f"file:{disc_db_path}?mode=ro", uri=True, timeout=30.0)) as d_conn:
                    d_conn.execute("PRAGMA busy_timeout=30000;")
                    d_cur = d_conn.cursor()
                    for sym, kind, direction, score, payload, obs_at in d_cur.execute(
                        "SELECT symbol, kind, direction, score, payload, observed_at FROM catalysts WHERE REPLACE(REPLACE(observed_at, ' ', 'T'), 'Z', '+00:00') >= ? ORDER BY REPLACE(REPLACE(observed_at, ' ', 'T'), 'Z', '+00:00') DESC LIMIT 200",
                        (cutoff_iso,)
                    ).fetchall():
                        if not sym:
                            continue
                        rationale = ""
                        if payload:
                            try:
                                p = json.loads(payload)
                                if isinstance(p, dict):
                                    ext = p.get("extraction") or {}
                                    aw = p.get("award") or {}
                                    ev = p.get("event") or {}
                                    rationale = (
                                        ext.get("summary")
                                        or p.get("title")
                                        or p.get("rationale")
                                        or p.get("summary")
                                        or ext.get("title")
                                        or aw.get("Description")
                                        or p.get("interpretation")
                                        or (ev.get("report") or {}).get("date")
                                        or ""
                                    )
                            except Exception:
                                rationale = str(payload)[:90]
                        entry = ticker_scores[str(sym)]
                        sc = float(score or 0.0) * 3.0
                        dir_val = float(direction or 0)
                        entry["score"] += max(sc, 0.5)
                        entry["sentiment"] += dir_val * sc
                        entry["mentions"] += 1
                        if len(entry["articles"]) < 4:
                            entry["articles"].append({"title": f"[{kind}] {str(rationale or '')[:90]}", "feed": "discovery.db", "date": obs_at, "weight": round(sc, 2)})
            except Exception:
                pass

        # Query OSINT Radar signals to integrate material regulatory & cyber disclosures
        try:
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
            osint_rows = cur.execute("SELECT symbol, composite_bias, confidence, risk_veto, veto_reason FROM osint_radar_signals ORDER BY id DESC LIMIT 250").fetchall()
            for sym, bias, conf, veto, v_reason in osint_rows:
                if sym not in osint_signals:
                    osint_signals[sym] = {
                        "bias": float(bias or 0.0),
                        "confidence": float(conf or 0.5),
                        "risk_veto": bool(veto),
                        "veto_reason": v_reason
                    }
        except Exception:
            pass

    # Filter and rank
    ranked = []
    for ticker, data in ticker_scores.items():
        osint_info = osint_signals.get(ticker, {})
        osint_veto = osint_info.get("risk_veto", False)
        osint_bias = osint_info.get("bias", 0.0)

        # Blend OSINT bias into overall sentiment
        blended_sentiment = data["sentiment"] + (osint_bias * 2.0)
        final_score = data["score"]

        # If flagged with a critical OSINT regulatory veto (e.g. Item 4.02 fraud/restatement), penalize heavily
        if osint_veto:
            blended_sentiment = -10.0

        if final_score >= min_score:
            ranked.append({
                "ticker": ticker,
                "symbol": ticker,
                "catalyst_score": round(final_score, 2),
                "sentiment": round(blended_sentiment, 2),
                "mentions": data["mentions"],
                "articles": data["articles"],
                "osint_bias": round(osint_bias, 2),
                "risk_veto": osint_veto,
                "veto_reason": osint_info.get("veto_reason")
            })

    ranked.sort(key=lambda x: (x["sentiment"], x["catalyst_score"]), reverse=True)
    return ranked

if __name__ == "__main__":
    candidates = extract_catalysts(min_score=1.0)
    print(f"Extracted {len(candidates)} candidate tickers from news feeds:")
    for c in candidates[:10]:
        print(f"[{c['ticker']}] Sentiment: {c['sentiment']} | Catalyst Score: {c['catalyst_score']} | Mentions: {c['mentions']}")
        for a in c['articles'][:2]:
            print(f"   -> {a['title']} ({a['feed']})")
