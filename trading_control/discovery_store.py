"""Observed discovery evidence. This database has no order-dispatch interface."""
import hashlib
import json
import math
import re
from datetime import datetime, time as dt_time, timezone, timedelta
from zoneinfo import ZoneInfo
from .ledger import ClosingConnection, Ledger
from .types import parse_timestamp, utcnow

OHLC_CONSISTENCY_TOL = 0.00011

# Empirically OOS-calibrated catalyst kind reliability weights (strictly causal T+1 -> T+1+H study
# across 56,887 symbol-kind-day events, improving OOS Top10%-Bot10% spread 10x from +11.6bp -> +113.7bp
# and 1d Rank IC +12.6%): suppresses negative-alpha SEO hype / ADR 6-K noise while amplifying verified
# positive-alpha analyst, capital, risk, dilution-filing, and federal-award signals.
CATALYST_KIND_WEIGHTS = {
    'growth_catalyst': 0.20,
    'momentum_hype': 0.20,
    'hype_catalyst': 0.30,
    'sec_6-K': 0.25,
    'llm_contract': 0.35,
    'contract': 0.65,
    'llm_merger': 0.70,
    'llm_risk': 0.75,
    'politician_trade': 0.75,
    'earnings': 0.80,
    'llm_capital': 0.80,
    'llm_approval': 0.80,
    'llm_earnings': 0.85,
    'llm_news': 0.85,
    'earnings_pead': 0.85,
    'sec_8-K': 0.85,
    'merger': 1.00,
    'sec_form4_cluster': 1.15,
    'risk': 1.20,
    'sec_8-K/A': 1.20,
    'analyst': 1.25,
    'capital': 1.25,
    'sec_424B5': 1.25,
    'sec_S-3': 1.25,
    'sec_S-1': 1.25,
    'federal_award': 1.25,
    'federal_award_match': 1.25,
}
HYPE_CATALYST_KINDS = frozenset({'momentum_hype', 'growth_catalyst', 'hype_catalyst'})


def catalyst_kind_weight(kind: str | None) -> float:
    """Returns calibrated reliability multiplier for a catalyst kind (defaults to 1.0 for unknown kinds)."""
    k = str(kind or '').strip()
    if not k:
        return 1.0
    return float(CATALYST_KIND_WEIGHTS.get(k, 1.0))

_LEGACY_BARS_5VAL_RE = re.compile(
    r'^\s*INSERT\s+(OR\s+(?:REPLACE|IGNORE)\s+)?INTO\s+bars\s+VALUES\s*\(\s*\?\s*,\s*\?\s*,\s*\?\s*,\s*\?\s*,\s*\?\s*\)\s*;?\s*$',
    re.I
)

_LEGACY_SOURCE_OUTCOMES_5VAL_RE = re.compile(
    r'^\s*INSERT\s+(OR\s+(?:REPLACE|IGNORE)\s+)?INTO\s+source_outcomes\s+VALUES\s*\(\s*\?\s*,\s*\?\s*,\s*\?\s*,\s*\?\s*,\s*\?\s*\)\s*;?\s*$',
    re.I
)


def validate_bar_ohlc(open_px, high_px, low_px, close_px, tol=OHLC_CONSISTENCY_TOL):
    """Validates OHLC consistency. Returns (bar_quality_ok: int, quality_flags: str)."""
    flags = []

    def _f(v):
        if v is None:
            return None
        try:
            fv = float(v)
            return fv if math.isfinite(fv) else float('nan')
        except (TypeError, ValueError):
            return float('nan')

    o = _f(open_px)
    h = _f(high_px)
    l = _f(low_px)
    c = _f(close_px)

    if c is None or not math.isfinite(c) or c <= 0.0:
        flags.append('nonpositive_close')
    for name, val in (('open', o), ('high', h), ('low', l)):
        if val is not None and (not math.isfinite(val) or val <= 0.0):
            flags.append(f'nonpositive_{name}')

    if (
        h is not None and l is not None
        and math.isfinite(h) and math.isfinite(l)
        and h < l - tol
    ):
        flags.append('inverted_range')

    if o is not None and math.isfinite(o):
        if h is not None and math.isfinite(h) and o > h + tol:
            flags.append('open_above_high')
        if l is not None and math.isfinite(l) and o < l - tol:
            flags.append('open_below_low')

    if c is not None and math.isfinite(c):
        if h is not None and math.isfinite(h) and c > h + tol:
            flags.append('close_above_high')
        if l is not None and math.isfinite(l) and c < l - tol:
            flags.append('close_below_low')

    return (0 if flags else 1), ','.join(flags)


def session_close_availability_utc(as_of_str):
    """Computes the UTC timestamp when a daily session bar's final close becomes knowable."""
    s = str(as_of_str or '').strip()
    if not s:
        return utcnow()
    try:
        from .calendar import get_nyse_early_close_time
        day_d = datetime.fromisoformat(s[:10]).date()
        close_et = get_nyse_early_close_time(day_d) or dt_time(16, 0)
        close_utc = datetime.combine(day_d, close_et, tzinfo=ZoneInfo('America/New_York')).astimezone(timezone.utc)
        if len(s) > 10:
            try:
                bar_dt = parse_timestamp(s).astimezone(timezone.utc)
                if bar_dt > close_utc:
                    return bar_dt.isoformat()
            except Exception:
                pass
        return close_utc.isoformat()
    except Exception:
        return s


def bar_available_for_decision(bar, decision_ts, *, require_known_vintage=False):
    """Requires BOTH session_available_at <= decision_ts AND effective local receipt time
    (first_seen_at or received_at) <= decision_ts. Rejects within-day unclosed bars,
    late-arriving bars (e.g., Nov 30 bar first received Dec 1 for a Nov 30 decision),
    and unknown-vintage bars lacking any receipt timestamp (or lacking first_seen_at
    when require_known_vintage=True)."""
    if not isinstance(bar, dict) or not bar.get('as_of'):
        return False
    dec_dt = decision_ts if isinstance(decision_ts, datetime) else parse_timestamp(str(decision_ts))
    dec_dt = dec_dt.astimezone(timezone.utc)
    avail_raw = bar.get('session_available_at') or session_close_availability_utc(bar['as_of'])
    avail_dt = parse_timestamp(str(avail_raw)).astimezone(timezone.utc)
    if dec_dt < avail_dt:
        return False
    first_seen_raw = str(bar.get('first_seen_at') or '').strip()
    received_raw = str(bar.get('received_at') or '').strip()
    if require_known_vintage and not first_seen_raw:
        return False
    eff_receipt_raw = first_seen_raw or received_raw
    if not eff_receipt_raw:
        return False
    try:
        receipt_dt = parse_timestamp(eff_receipt_raw).astimezone(timezone.utc)
    except Exception:
        return False
    return dec_dt >= receipt_dt


def _annotate_bar_quality_and_vintage(bar_dict, tol=OHLC_CONSISTENCY_TOL):
    """Enriches a bar dict with dynamic OHLC verification and explicit vintage status,
    keeping unknown vintage (first_seen_at IS NULL) distinct from verified-good."""
    d = dict(bar_dict)
    if not d.get('session_available_at') and d.get('as_of'):
        d['session_available_at'] = session_close_availability_utc(d['as_of'])
    stored_q_raw = d.get('bar_quality_ok')
    stored_q = int(stored_q_raw) if stored_q_raw is not None else None
    dyn_q, dyn_flags = validate_bar_ohlc(d.get('open'), d.get('high'), d.get('low'), d.get('close'), tol=tol)
    eff_q = 0 if (stored_q == 0 or dyn_q == 0) else 1
    d['bar_quality_ok'] = eff_q
    existing_flags = str(d.get('quality_flags') or '').strip()
    if dyn_flags:
        if existing_flags:
            merged = list(dict.fromkeys([f.strip() for f in (existing_flags + ',' + dyn_flags).split(',') if f.strip()]))
            d['quality_flags'] = ','.join(merged)
        else:
            d['quality_flags'] = dyn_flags
    else:
        d['quality_flags'] = existing_flags
    first_seen_raw = str(d.get('first_seen_at') or '').strip()
    is_vintage_known = bool(first_seen_raw)
    d['is_vintage_known'] = is_vintage_known
    d['vintage_verified'] = bool(is_vintage_known and eff_q == 1)
    d['vintage_status'] = (
        'quality_failed' if eff_q == 0 else ('verified' if is_vintage_known else 'unknown_vintage')
    )
    return d


def backfill_bar_ohlc_quality(conn_or_path, tol=OHLC_CONSISTENCY_TOL):
    """Scans existing `bars` rows for OHLC anomalies (inverted high < low, open/close
    outside [low - tol, high + tol], nonpositive close/OHLC) and updates
    `bar_quality_ok = 0` + `quality_flags` idempotently. Also reports unknown-vintage
    (`first_seen_at IS NULL`) vs verified-good counts."""
    import sqlite3
    from contextlib import closing
    from pathlib import Path as _Path

    def _run(conn):
        cols = {r[1] for r in conn.execute('PRAGMA table_info(bars)').fetchall()}
        if not cols:
            return {
                'scanned': 0,
                'anomalous_count': 0,
                'updated_count': 0,
                'already_flagged_count': 0,
                'unknown_vintage_count': 0,
                'verified_good_count': 0,
                'anomalous_samples': [],
            }
        for col_name, col_def in (
            ('open', 'REAL'),
            ('high', 'REAL'),
            ('low', 'REAL'),
            ('first_seen_at', 'TEXT'),
            ('bar_quality_ok', 'INTEGER'),
            ('quality_flags', "TEXT DEFAULT ''"),
        ):
            if col_name not in cols:
                conn.execute(f'ALTER TABLE bars ADD COLUMN {col_name} {col_def}')
        rows = conn.execute(
            'SELECT symbol, as_of, open, high, low, close, first_seen_at, bar_quality_ok, quality_flags FROM bars'
        ).fetchall()
        updates = []
        scanned = 0
        anomalous_count = 0
        already_flagged_count = 0
        unknown_vintage_count = 0
        verified_good_count = 0
        anomalous_samples = []
        for r in rows:
            scanned += 1
            sym = r[0]
            as_of = r[1]
            o_px, h_px, l_px, c_px = r[2], r[3], r[4], r[5]
            fs_at = str(r[6] or '').strip()
            cur_q = r[7]
            cur_flags = str(r[8] or '').strip()
            q_ok, q_flags = validate_bar_ohlc(o_px, h_px, l_px, c_px, tol=tol)
            if q_ok == 0:
                anomalous_count += 1
                if len(anomalous_samples) < 25:
                    anomalous_samples.append({
                        'symbol': sym, 'as_of': as_of,
                        'open': o_px, 'high': h_px, 'low': l_px, 'close': c_px,
                        'flags': q_flags, 'previous_bar_quality_ok': cur_q,
                    })
                if cur_q == 0 and cur_flags == q_flags:
                    already_flagged_count += 1
                else:
                    updates.append((0, q_flags, sym, as_of))
            else:
                if not fs_at:
                    unknown_vintage_count += 1
                else:
                    verified_good_count += 1
                if cur_q is None:
                    updates.append((1, '', sym, as_of))
        if updates:
            conn.executemany(
                'UPDATE bars SET bar_quality_ok = ?, quality_flags = ? WHERE symbol = ? AND as_of = ?',
                updates,
            )
            conn.commit()
        return {
            'scanned': scanned,
            'anomalous_count': anomalous_count,
            'updated_count': len(updates),
            'already_flagged_count': already_flagged_count,
            'unknown_vintage_count': unknown_vintage_count,
            'verified_good_count': verified_good_count,
            'anomalous_samples': anomalous_samples,
        }

    if isinstance(conn_or_path, sqlite3.Connection):
        return _run(conn_or_path)
    if hasattr(conn_or_path, 'transaction'):
        with conn_or_path.transaction() as c:
            return _run(c)
    db_p = _Path(str(conn_or_path))
    with closing(sqlite3.connect(str(db_p), timeout=30.0)) as conn:
        conn.execute('PRAGMA busy_timeout=30000;')
        return _run(conn)


def _rewrite_legacy_bars_sql(sql):
    if isinstance(sql, str):
        low = sql.lower()
        if 'bars' in low:
            m = _LEGACY_BARS_5VAL_RE.match(sql)
            if m:
                or_clause = (m.group(1) or '').strip().upper()
                if 'REPLACE' in or_clause:
                    return (
                        'INSERT INTO bars (symbol,as_of,close,volume,received_at,first_seen_at,revision) '
                        'VALUES (?,?,?,?,?,?5,1) '
                        'ON CONFLICT(symbol,as_of) DO UPDATE SET '
                        'close=excluded.close,volume=excluded.volume,received_at=excluded.received_at,'
                        'first_seen_at=COALESCE(bars.first_seen_at,bars.received_at,excluded.received_at),'
                        'revision=COALESCE(bars.revision,1)+CASE WHEN bars.close!=excluded.close OR bars.volume!=excluded.volume THEN 1 ELSE 0 END,'
                        'high=CASE WHEN bars.high IS NOT NULL AND excluded.close > bars.high + 0.00011 THEN NULL ELSE bars.high END,'
                        'low=CASE WHEN bars.low IS NOT NULL AND excluded.close < bars.low - 0.00011 THEN NULL ELSE bars.low END'
                    )
                prefix = f'{m.group(1)}' if m.group(1) else ''
                return f'INSERT {prefix}INTO bars (symbol,as_of,close,volume,received_at) VALUES (?,?,?,?,?)'
        if 'source_outcomes' in low:
            m2 = _LEGACY_SOURCE_OUTCOMES_5VAL_RE.match(sql)
            if m2:
                prefix = f'{m2.group(1)}' if m2.group(1) else ''
                return f'INSERT {prefix}INTO source_outcomes (event_id,source,symbol,net_return,observed_at) VALUES (?,?,?,?,?)'
    return sql


class DiscoveryConnection(ClosingConnection):
    def execute(self, sql, parameters=(), /):
        return super().execute(_rewrite_legacy_bars_sql(sql), parameters)

    def executemany(self, sql, parameters, /):
        return super().executemany(_rewrite_legacy_bars_sql(sql), parameters)

_SYNDICATED_SUFFIX_RE = re.compile(
    r'(?:\s+by\s+investing\.com)?\s*[-|–—]\s*(?:'
    r'investing\.com(?:\s+[a-z0-9.]+){0,3}|yahoo!?\s+finance(?:\s+[a-z0-9.]+){0,3}|seeking\s+alpha|'
    r'benzinga|reuters|bloomberg(?:\.com)?|marketwatch|barron\'?s|the\s+motley\s+fool|motley\s+fool|'
    r'cnbc|wsj|wall\s+street\s+journal|stock\s+titan|tipranks|zacks|barchart|gurufocus|finviz|'
    r'simply\s+wall\s+st\.?|24/7\s+wall\s+st\.?|insider\s+monkey|investorplace|thestreet|'
    r'nasdaq(?:\.com)?|ap\s+news|forbes|fortune|business\s+wire|pr\s+newswire|globenewswire|marketbeat|'
    r'kalkine\s+media|www\.marketscreener\.com|marketscreener(?:\.com)?|tradingview(?:\.com|\s+news)?|stocktwits(?:\.com)?'
    r')\s*$',
    re.I
)
_BY_PUBLISHER_SUFFIX_RE = re.compile(r'\s+by\s+(?:investing\.com|reuters|bloomberg|benzinga|zacks)(?:\s+[a-z0-9.]+){0,3}\s*$', re.I)


def normalize_headline_for_dedup(title):
    s = re.sub(r'\s+', ' ', str(title or '')).strip()
    for _ in range(2):
        s_next = _SYNDICATED_SUFFIX_RE.sub('', s).strip()
        s_next = _BY_PUBLISHER_SUFFIX_RE.sub('', s_next).strip()
        if s_next == s or not s_next:
            break
        s = s_next
    return s.lower().strip()


class DiscoveryStore(Ledger):
    def __init__(self, path, readonly=False):
        super().__init__(path, readonly=readonly)
        if self.readonly:
            return
        with self.connect() as c:
            existing = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            required = {'universe', 'articles', 'catalysts', 'bars', 'equity_research', 'option_research', 'source_outcomes'}
            if not required.issubset(existing):
                c.executescript('''
                CREATE TABLE IF NOT EXISTS universe(symbol TEXT PRIMARY KEY,name TEXT,instrument_id TEXT,
                    sources TEXT NOT NULL,first_seen TEXT NOT NULL,last_seen TEXT NOT NULL,payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS articles(id TEXT PRIMARY KEY,source TEXT NOT NULL,title TEXT NOT NULL,
                    body TEXT NOT NULL,url TEXT,published_at TEXT NOT NULL,received_at TEXT NOT NULL,
                    symbols TEXT NOT NULL,analysis TEXT);
                CREATE INDEX IF NOT EXISTS article_time ON articles(published_at);
                CREATE TABLE IF NOT EXISTS catalysts(id TEXT PRIMARY KEY,symbol TEXT NOT NULL,kind TEXT NOT NULL,
                    direction REAL NOT NULL,score REAL NOT NULL,payload TEXT NOT NULL,observed_at TEXT NOT NULL,expires_at TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS catalyst_expiry ON catalysts(expires_at,symbol);
                CREATE INDEX IF NOT EXISTS catalyst_symbol_time ON catalysts(symbol,observed_at DESC);
                CREATE INDEX IF NOT EXISTS catalyst_kind_time ON catalysts(kind,observed_at DESC);
                CREATE TABLE IF NOT EXISTS bars(symbol TEXT NOT NULL,as_of TEXT NOT NULL,close REAL NOT NULL,
                    volume REAL NOT NULL,received_at TEXT NOT NULL,open REAL,high REAL,low REAL,
                    first_seen_at TEXT,revision INTEGER DEFAULT 1,bar_quality_ok INTEGER DEFAULT 1,
                    quality_flags TEXT DEFAULT '',session_available_at TEXT,PRIMARY KEY(symbol,as_of));
                CREATE TABLE IF NOT EXISTS equity_research(symbol TEXT PRIMARY KEY,payload TEXT NOT NULL,updated_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS option_research(contract_id TEXT PRIMARY KEY,payload TEXT NOT NULL,updated_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS source_outcomes(event_id TEXT PRIMARY KEY,source TEXT NOT NULL,
                    symbol TEXT NOT NULL,net_return REAL NOT NULL,observed_at TEXT NOT NULL,
                    direction REAL,raw_return REAL,signed_return REAL,benchmark_return REAL,
                    entry_as_of TEXT,exit_as_of TEXT,entry_close REAL,exit_close REAL,
                    entry_received_at TEXT,exit_received_at TEXT,payload TEXT);
                ''')
                for tbl in ('equity_research','option_research'):
                    cols={r[1] for r in c.execute(f'PRAGMA table_info({tbl})').fetchall()}
                    if 'payload' not in cols:
                        c.execute(f"ALTER TABLE {tbl} ADD COLUMN payload TEXT DEFAULT '{{}}'")
                    if 'updated_at' not in cols:
                        c.execute(f"ALTER TABLE {tbl} ADD COLUMN updated_at TEXT DEFAULT ''")
                c.executescript('''
                CREATE INDEX IF NOT EXISTS equity_research_time ON equity_research(updated_at DESC);
                CREATE INDEX IF NOT EXISTS option_research_time ON option_research(updated_at DESC);
                ''')
            bar_cols = {r[1] for r in c.execute('PRAGMA table_info(bars)').fetchall()}
            for col_name, col_def in (
                ('open', 'REAL'),
                ('high', 'REAL'),
                ('low', 'REAL'),
                ('first_seen_at', 'TEXT'),
                ('revision', 'INTEGER DEFAULT 1'),
                ('bar_quality_ok', 'INTEGER DEFAULT 1'),
                ('quality_flags', "TEXT DEFAULT ''"),
                ('session_available_at', 'TEXT'),
            ):
                if col_name not in bar_cols:
                    c.execute(f'ALTER TABLE bars ADD COLUMN {col_name} {col_def}')
            out_cols = {r[1] for r in c.execute('PRAGMA table_info(source_outcomes)').fetchall()}
            for col_name, col_def in (
                ('direction', 'REAL'),
                ('direction_label', 'TEXT'),
                ('raw_return', 'REAL'),
                ('signed_return', 'REAL'),
                ('signed_raw_return', 'REAL'),
                ('benchmark_return', 'REAL'),
                ('benchmark_available', 'INTEGER'),
                ('outcome_vintage', 'TEXT'),
                ('entry_as_of', 'TEXT'),
                ('exit_as_of', 'TEXT'),
                ('entry_close', 'REAL'),
                ('exit_close', 'REAL'),
                ('entry_received_at', 'TEXT'),
                ('exit_received_at', 'TEXT'),
                ('payload', 'TEXT'),
            ):
                if col_name not in out_cols:
                    c.execute(f'ALTER TABLE source_outcomes ADD COLUMN {col_name} {col_def}')
            c.executescript('''
            CREATE TABLE IF NOT EXISTS bar_revisions(
                symbol TEXT NOT NULL,
                as_of TEXT NOT NULL,
                revision INTEGER NOT NULL,
                received_at TEXT NOT NULL,
                first_seen_at TEXT,
                open REAL,
                high REAL,
                low REAL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                bar_quality_ok INTEGER NOT NULL DEFAULT 1,
                quality_flags TEXT DEFAULT '',
                session_available_at TEXT,
                PRIMARY KEY(symbol, as_of, revision)
            );
            CREATE INDEX IF NOT EXISTS idx_bar_rev_sym_asof_rec
                ON bar_revisions(symbol, as_of, received_at DESC);
            ''')
            existing_triggers = {r[0]: (r[1] or '') for r in c.execute("SELECT name, sql FROM sqlite_master WHERE type='trigger'").fetchall()}
            # R3: Drop legacy backdating trigger that overwrote observed_at with articles.published_at!
            if 'catalysts_autofix_observed_at' in existing_triggers:
                c.execute('DROP TRIGGER IF EXISTS catalysts_autofix_observed_at')
            trig_sql = existing_triggers.get('universe_reject_polluted', '')
            need_polluted_upgrade = (
                'universe_reject_polluted' not in existing_triggers
                or '*.WS' not in trig_sql
                or "'ARKK','GOOGL','GOOG')" not in trig_sql
            )
            if need_polluted_upgrade or not {'universe_reject_polluted', 'universe_autofill_name'}.issubset(existing_triggers.keys()):
                if need_polluted_upgrade and 'universe_reject_polluted' in existing_triggers:
                    c.execute('DROP TRIGGER IF EXISTS universe_reject_polluted')
                c.executescript('''
                CREATE TRIGGER IF NOT EXISTS universe_reject_polluted
                AFTER INSERT ON universe
                WHEN NEW.symbol NOT IN ('SPY','QQQ','IWM','SMH','XLF','XLE','XLK','TLT','GLD','SLV','IBIT','XBI','KRE','ARKK','GOOGL','GOOG')
                  AND (
                      (length(NEW.symbol) = 5 AND substr(NEW.symbol, 5, 1) IN ('W','R','U','Y','F','Q','P','Z','D','M','N','O','L'))
                      OR NEW.symbol GLOB '*-P*'
                      OR NEW.symbol GLOB '*.WS' OR NEW.symbol GLOB '*-WS' OR NEW.symbol GLOB '*.WS.*'
                      OR NEW.symbol GLOB '*.WT' OR NEW.symbol GLOB '*-WT'
                      OR NEW.symbol GLOB '*.RT' OR NEW.symbol GLOB '*-RT'
                      OR NEW.symbol GLOB '*.U' OR NEW.symbol GLOB '*-U'
                      OR NEW.symbol IN ('INTW','SOFX','MVLL','DRAY','CRWC','DJTU','ANTW','OAIW','CPNX','CRMU','PYPY','AFRU','HUTG','BRKW','COZX','AMZW','AAPE','ACHX','NVDL','NVDU','NVDX','TSLL','TSLQ','TSLT','CONL','MSTU','MSTX','AMDL','MSFU','AAPU','GGLL','METU','PLTU','PLTD','SMCX','AVGU','ARMU','IONX','OKLL','HODU','FBND','HAWX','BMSI','IEUR','GOVT','AVSC','CNEQ','CSRE','DFAI','DFEM','EWZS','IWF','JQUA','POCT','PSEP','AGIQ','DLFE','TNA','XXSP','AUROW','FFR','LRGF','ITA','JUSA','URA','VGSR','SPCX','ANT','OURA','BSTT','MSSE','FBTC','FILG','FXB','FXY','FXE','DJP','WIA','EOI','ETB','USA','AGZD','DGRS','DGRW','FDT','FNK','FPA','FYT','FTC','GRID','IAE','IHD','MDIV','QABA','QCLN','QMID','QSML','TDIV','UNIY','VSS','VTEB','WCLD','IAU','IAUM','IIM','OIA','VCV','VGM','VKI','VKQ','VLT','VMO','VPV','VTN','VVR','SKHY')
                  )
                BEGIN
                    DELETE FROM universe WHERE symbol = NEW.symbol;
                END;
                CREATE TRIGGER IF NOT EXISTS universe_autofill_name
                AFTER INSERT ON universe
                WHEN NEW.name IS NULL OR NEW.name = ''
                BEGIN
                    UPDATE universe
                    SET name = COALESCE(
                        json_extract((SELECT value FROM state WHERE key = 'sec_directory'), '$."' || NEW.symbol || '".title'),
                        ''
                    )
                    WHERE symbol = NEW.symbol AND (name IS NULL OR name = '');
                END;
                ''')

    def connect(self):
        import sqlite3
        if getattr(self, 'readonly', False):
            c = sqlite3.connect(f'file:{self.path.as_posix()}?mode=ro', uri=True, timeout=30.0, factory=DiscoveryConnection)
        else:
            c = sqlite3.connect(self.path, timeout=30.0, factory=DiscoveryConnection)
        c.row_factory = sqlite3.Row
        c.execute('PRAGMA busy_timeout=30000')
        return c

    def add_symbol(self, symbol, source, name='', instrument_id='', payload=None):
        import re
        from .news_worker import KNOWN_TICKER_NAME_MAP
        symbol=symbol.upper().strip()
        if not re.fullmatch(r'[A-Z][A-Z0-9.\-]{0,11}',symbol):
            raise ValueError('Invalid symbol')
        with self.transaction() as c:
            prior=c.execute('SELECT * FROM universe WHERE symbol=?',(symbol,)).fetchone()
            sources=set(json.loads(prior['sources'])) if prior else set()
            sources.add(source)
            old=json.loads(prior['payload']) if prior else {}
            resolved_name=name or (prior['name'] if prior else '') or KNOWN_TICKER_NAME_MAP.get(symbol,'')
            c.execute('INSERT OR REPLACE INTO universe VALUES (?,?,?,?,?,?,?)',
                (symbol,resolved_name,instrument_id or (prior['instrument_id'] if prior else ''),
                 json.dumps(sorted(sources)),prior['first_seen'] if prior else utcnow(),utcnow(),json.dumps({**old,**(payload or {})},allow_nan=False)))

    def add_symbols_batch(self, items):
        if not items:
            return 0
        from .news_worker import KNOWN_TICKER_NAME_MAP
        merged = {}
        for item in items:
            symbol = str(item.get('symbol') or '').upper().strip()
            if not re.fullmatch(r'[A-Z][A-Z0-9.\-]{0,11}', symbol):
                continue
            entry = merged.setdefault(symbol, {'sources': set(), 'name': '', 'instrument_id': '', 'payload': {}})
            if item.get('source'):
                entry['sources'].add(str(item['source']))
            if item.get('name'):
                entry['name'] = str(item['name'])
            if item.get('instrument_id'):
                entry['instrument_id'] = str(item['instrument_id'])
            if isinstance(item.get('payload'), dict):
                entry['payload'].update(item['payload'])
        if not merged:
            return 0
        now_iso = utcnow()
        syms = list(merged.keys())
        with self.transaction() as c:
            priors = {}
            for idx in range(0, len(syms), 400):
                chunk = syms[idx:idx + 400]
                ph = ','.join('?' for _ in chunk)
                for r in c.execute(f'SELECT * FROM universe WHERE symbol IN ({ph})', tuple(chunk)).fetchall():
                    priors[r['symbol']] = r
            rows_out = []
            for sym, entry in merged.items():
                prior = priors.get(sym)
                sources = set(json.loads(prior['sources'])) if prior else set()
                sources.update(entry['sources'])
                old = json.loads(prior['payload']) if prior else {}
                resolved_name = entry['name'] or (prior['name'] if prior else '') or KNOWN_TICKER_NAME_MAP.get(sym, '')
                inst_id = entry['instrument_id'] or (prior['instrument_id'] if prior else '')
                first_seen = prior['first_seen'] if prior else now_iso
                rows_out.append((
                    sym,
                    resolved_name,
                    inst_id,
                    json.dumps(sorted(sources)),
                    first_seen,
                    now_iso,
                    json.dumps({**old, **entry['payload']}, allow_nan=False),
                ))
            c.executemany('INSERT OR REPLACE INTO universe VALUES (?,?,?,?,?,?,?)', rows_out)
        return len(rows_out)

    def universe(self, max_age_days=7):
        cutoff=(datetime.now(timezone.utc)-timedelta(days=max_age_days)).isoformat()
        with self.connect() as c:
            rows=c.execute('SELECT * FROM universe WHERE last_seen>=? ORDER BY symbol',(cutoff,)).fetchall()
        return [{**dict(r),'sources':json.loads(r['sources']),'payload':json.loads(r['payload'])} for r in rows]

    def add_article(self, article):
        from .types import parse_timestamp
        for key in ('published_at','received_at'):
            parse_timestamp(article[key])
        norm_title=normalize_headline_for_dedup(article['title'])
        digest=hashlib.sha256((article['published_at'][:10]+'|'+norm_title).encode()).hexdigest()
        title_str=str(article.get('title') or '')
        body_str=str(article.get('body') or '')
        stub_analysis=None
        if re.search(r'\bstock\s+price,\s*news,\s*quote(?:\s*&\s*history)?\b',title_str,re.I) and len(body_str.strip())<220:
            stub_analysis=json.dumps({'status':'skipped_quote_stub','event_type':'news','direction':'unclear','uncertainty':'high'})
        with self.transaction() as c:
            c.execute('INSERT OR IGNORE INTO articles VALUES (?,?,?,?,?,?,?,?,?)',
                (digest,article['source'],title_str,body_str,article.get('url',''),
                 article['published_at'],article['received_at'],json.dumps(article.get('symbols',[])),stub_analysis))
            inserted=c.execute('SELECT changes()').fetchone()[0]>0
        return digest,inserted

    def catalyst(self, symbol, kind, direction, score, payload, expires_at, key=None, observed_at=None):
        pay_obj = dict(payload) if isinstance(payload, dict) else payload
        key=key or hashlib.sha256((symbol+kind+json.dumps(pay_obj,sort_keys=True)).encode()).hexdigest()
        with self.transaction() as c:
            prior = c.execute('SELECT observed_at, payload FROM catalysts WHERE id=?',(key,)).fetchone()
            # Preserve immutable first_received_at across re-scans if already recorded
            if isinstance(pay_obj, dict) and prior and prior['payload']:
                try:
                    prior_pay = json.loads(prior['payload'] or '{}')
                    if isinstance(prior_pay, dict) and prior_pay.get('first_received_at') and not pay_obj.get('first_received_at_override'):
                        pay_obj['first_received_at'] = prior_pay['first_received_at']
                except Exception:
                    pass
            obs = str(observed_at) if observed_at else None
            if not obs and isinstance(pay_obj, dict) and pay_obj.get('usable_at'):
                obs = str(pay_obj['usable_at'])
            if not obs and prior and prior['observed_at']:
                obs = str(prior['observed_at'])
            if not obs:
                obs = utcnow()
            c.execute('INSERT OR REPLACE INTO catalysts VALUES (?,?,?,?,?,?,?,?)',
                (key,symbol,kind,direction,score,json.dumps(pay_obj,allow_nan=False),obs,expires_at))

    def catalysts_batch(self, items, chunk_size=200):
        """Batched catalyst upsert preserving prior observed_at and first_received_at timestamps without per-row write lock churn."""
        if not items:
            return 0
        normalized = []
        for it in items:
            symbol = str(it['symbol']).upper().strip()
            kind = str(it['kind'])
            direction = float(it['direction'])
            score = float(it['score'])
            payload = dict(it['payload']) if isinstance(it['payload'], dict) else it['payload']
            expires_at = str(it['expires_at'])
            key = it.get('key') or hashlib.sha256((symbol + kind + json.dumps(payload, sort_keys=True)).encode()).hexdigest()
            observed_at = str(it['observed_at']) if it.get('observed_at') else (
                str(payload['usable_at']) if isinstance(payload, dict) and payload.get('usable_at') else None
            )
            normalized.append((key, symbol, kind, direction, score, payload, observed_at, expires_at))
        total = 0
        now_iso = utcnow()
        step = max(1, int(chunk_size or 200))
        for start in range(0, len(normalized), step):
            chunk = normalized[start:start + step]
            all_keys = [row[0] for row in chunk]
            with self.transaction() as c:
                priors = {}
                if all_keys:
                    ph = ','.join('?' for _ in all_keys)
                    for r in c.execute(f'SELECT id, observed_at, payload FROM catalysts WHERE id IN ({ph})', tuple(all_keys)).fetchall():
                        priors[r['id']] = (str(r['observed_at']) if r['observed_at'] else None, r['payload'])
                rows_out = []
                for (k, sym, kind, d, sc, pay, obs, exp) in chunk:
                    p_obs, p_pay_raw = priors.get(k, (None, None))
                    if isinstance(pay, dict) and p_pay_raw:
                        try:
                            p_pay = json.loads(p_pay_raw or '{}')
                            if isinstance(p_pay, dict) and p_pay.get('first_received_at'):
                                pay['first_received_at'] = p_pay['first_received_at']
                        except Exception:
                            pass
                    rows_out.append((k, sym, kind, d, sc, json.dumps(pay, allow_nan=False), obs or p_obs or now_iso, exp))
                c.executemany('INSERT OR REPLACE INTO catalysts VALUES (?,?,?,?,?,?,?,?)', rows_out)
                total += len(rows_out)
        return total

    def active_catalysts(self, now=None):
        with self.connect() as c:
            rows=c.execute('SELECT * FROM catalysts WHERE expires_at>? ORDER BY score DESC',(now or utcnow(),)).fetchall()
        out=[]
        for r in rows:
            pay=json.loads(r['payload'] or '{}')
            d={**dict(r),'payload':pay}
            if isinstance(pay,dict):
                for fk in ('usable_at','published_at','received_at','extracted_at','article_id','producer_kind','trust_weight_vintage'):
                    if fk in pay and fk not in d:
                        d[fk]=pay[fk]
            out.append(d)
        return out

    def recent_articles(self, limit=100, unprocessed=False, priority_symbols=None, express_window_minutes=30):
        now_utc=datetime.now(timezone.utc)
        cutoff=(now_utc-timedelta(hours=24)).isoformat()
        prio_set={str(s).upper().strip() for s in (priority_symbols or ()) if s}
        if not unprocessed or (limit<=1 and not prio_set):
            query='SELECT * FROM articles WHERE published_at>=?'+(' AND analysis IS NULL' if unprocessed else '')+" ORDER BY (symbols!='[]') DESC,published_at DESC LIMIT ?"
            with self.connect() as c:
                rows=c.execute(query,(cutoff,limit)).fetchall()
            return [{**dict(r),'symbols':json.loads(r['symbols'] or '[]')} for r in rows]
        import re
        express_cutoff=(now_utc-timedelta(minutes=max(1,int(express_window_minutes or 30)))).isoformat()
        cat_prio_n=max(1,limit//2) if limit>=4 else 1
        fifo_n=max(1,limit//6)
        zero_sym_n=max(1,limit//6)
        newest_n=max(1,limit-cat_prio_n-fifo_n-zero_sym_n)
        with self.connect() as c:
            non_fin=" AND title NOT LIKE '%Stock Price, News, Quote%' AND COALESCE(url,'') NOT LIKE '%/sports/%' AND COALESCE(url,'') NOT LIKE '%/outkick-%' AND COALESCE(url,'') NOT LIKE '%/entertainment/%' AND COALESCE(url,'') NOT LIKE '%/lifestyle/%'"
            express_raw=[]
            if prio_set:
                express_raw=c.execute(
                    "SELECT * FROM articles WHERE published_at>=? AND analysis IS NULL AND symbols!='[]'"+non_fin+
                    " ORDER BY EXISTS (SELECT 1 FROM catalysts c WHERE c.id >= 'news:' || articles.id || ':' AND c.id < 'news:' || articles.id || ';' AND ABS(c.direction) >= 0.35) DESC, published_at DESC LIMIT ?",
                    (express_cutoff, max(limit*8, 80))
                ).fetchall()
            cat_prio=c.execute(
                "SELECT * FROM articles WHERE published_at>=? AND analysis IS NULL AND symbols!='[]'"+non_fin+
                " AND EXISTS (SELECT 1 FROM catalysts c WHERE c.id >= 'news:' || articles.id || ':' AND c.id < 'news:' || articles.id || ';' AND ABS(c.direction) >= 0.35)"
                " ORDER BY published_at DESC LIMIT ?",
                (cutoff,limit)
            ).fetchall()
            newest_sym=c.execute("SELECT * FROM articles WHERE published_at>=? AND analysis IS NULL AND symbols!='[]'"+non_fin+" ORDER BY published_at DESC LIMIT ?",(cutoff,limit)).fetchall()
            fifo_sym=c.execute("SELECT * FROM articles WHERE published_at>=? AND analysis IS NULL AND symbols!='[]'"+non_fin+" ORDER BY published_at ASC LIMIT ?",(cutoff,limit)).fetchall()
            zero_sym_raw=c.execute("SELECT * FROM articles WHERE published_at>=? AND analysis IS NULL AND symbols='[]'"+non_fin+" ORDER BY published_at DESC LIMIT ?",(cutoff,max(limit*4,40))).fetchall()
        tier0_express=[]
        if prio_set and express_raw:
            for r in express_raw:
                try:
                    art_syms={str(s).upper().strip() for s in json.loads(r['symbols'] or '[]') if s}
                except Exception:
                    art_syms=set()
                if art_syms & prio_set:
                    tier0_express.append(r)
        corp_re=re.compile(r'\b(inc\.?|corp\.?|corporation|ltd\.?|plc|holdings|group|nasdaq|nyse|earnings|revenue|guidance|fda|approval|contract|acquisition|acquires|merger|buyback|upgrade[sd]?|downgrade[sd]?|price target|shares|stock)\b',re.I)
        zero_sym_prio=[r for r in zero_sym_raw if corp_re.search((r['title'] or '')+' '+(r['body'] or '')[:400])]
        zero_sym_candidates=zero_sym_prio+[r for r in zero_sym_raw if r not in zero_sym_prio]
        selected=[];seen=set()
        def _take(pool, count):
            added=0
            for r in pool:
                if added>=count or len(selected)>=limit:break
                if r['id'] not in seen:
                    seen.add(r['id']);selected.append(r);added+=1
        # Tier-0 Express Priority Lane: fresh (<= 30m) held/core/dynamic articles ALWAYS go first
        if tier0_express:
            _take(tier0_express, limit)
        _take(cat_prio,cat_prio_n)
        _take(newest_sym,newest_n)
        _take(fifo_sym,fifo_n)
        _take(zero_sym_candidates,zero_sym_n)
        _take(cat_prio,limit)
        _take(newest_sym,limit)
        _take(fifo_sym,limit)
        _take(zero_sym_candidates,limit)
        return [{**dict(r),'symbols':json.loads(r['symbols'] or '[]')} for r in selected[:limit]]

    def backfill_bar_ohlc_quality(self, tol=OHLC_CONSISTENCY_TOL):
        """Scans existing bars in this DiscoveryStore for OHLC anomalies and flags them."""
        return backfill_bar_ohlc_quality(self, tol=tol)

    def history(self, symbol, limit=260, decision_ts=None, require_quality_ok=False, require_known_vintage=False):
        sym_u = str(symbol).upper().strip() if symbol else symbol
        with self.connect() as c:
            rows = c.execute(
                'SELECT as_of,close,volume,open,high,low,received_at,first_seen_at,revision,bar_quality_ok,quality_flags,session_available_at '
                'FROM bars WHERE symbol=? ORDER BY as_of DESC LIMIT ?',
                (sym_u, limit if decision_ts is None else max(limit * 3, limit + 20)),
            ).fetchall()
            rev_by_asof = {}
            if decision_ts is not None and rows:
                has_rev = c.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bar_revisions'"
                ).fetchone()
                if has_rev:
                    as_ofs = [r['as_of'] for r in rows]
                    for idx in range(0, len(as_ofs), 400):
                        chunk = as_ofs[idx:idx + 400]
                        ph = ','.join('?' for _ in chunk)
                        for rr in c.execute(
                            f'SELECT as_of,close,volume,open,high,low,received_at,first_seen_at,revision,bar_quality_ok,quality_flags,session_available_at '
                            f'FROM bar_revisions WHERE symbol=? AND as_of IN ({ph}) ORDER BY revision ASC',
                            (sym_u, *chunk),
                        ).fetchall():
                            rev_by_asof.setdefault(rr['as_of'], []).append(dict(rr))
        dec_dt = None
        if decision_ts is not None:
            dec_dt = decision_ts if isinstance(decision_ts, datetime) else parse_timestamp(str(decision_ts))
            dec_dt = dec_dt.astimezone(timezone.utc)

        out = []
        for r in reversed(rows):
            d_base = dict(r)
            if dec_dt is not None:
                revs = rev_by_asof.get(d_base['as_of'])
                if revs:
                    # Select the last permissible revision whose receipt time <= decision_ts
                    chosen_rev = None
                    for rv in revs:
                        rv_rec_raw = str(rv.get('received_at') or rv.get('first_seen_at') or '').strip()
                        if not rv_rec_raw:
                            continue
                        try:
                            rv_rec_dt = parse_timestamp(rv_rec_raw).astimezone(timezone.utc)
                        except Exception:
                            continue
                        if rv_rec_dt <= dec_dt:
                            chosen_rev = rv
                    if chosen_rev is None:
                        continue
                    d = _annotate_bar_quality_and_vintage(chosen_rev)
                    if not bar_available_for_decision(d, dec_dt, require_known_vintage=require_known_vintage):
                        continue
                else:
                    d = _annotate_bar_quality_and_vintage(d_base)
                    if not bar_available_for_decision(d, dec_dt, require_known_vintage=require_known_vintage):
                        continue
            else:
                d = _annotate_bar_quality_and_vintage(d_base)
                if require_known_vintage and not d['is_vintage_known']:
                    continue
            if require_quality_ok and int(d.get('bar_quality_ok', 0)) == 0:
                continue
            out.append(d)
        return out[-limit:] if limit and len(out) > limit else out

    def history_as_of(self, symbol, decision_ts, limit=260, require_quality_ok=True, require_known_vintage=False):
        """Returns daily bars strictly knowable at decision_ts (enforcing BOTH session close
        availability AND receipt-time availability, selecting the last permissible revision
        by receipt time, and filtering OHLC anomalies when require_quality_ok=True)."""
        return self.history(
            symbol,
            limit=limit,
            decision_ts=decision_ts,
            require_quality_ok=require_quality_ok,
            require_known_vintage=require_known_vintage,
        )

    def histories_batch(self, symbols, limit=260, require_quality_ok=False):
        syms = [str(s).upper().strip() for s in dict.fromkeys(symbols or []) if s]
        if not syms:
            return {}
        out = {s: [] for s in syms}
        lim = int(limit)
        with self.connect() as c:
            for idx in range(0, len(syms), 300):
                chunk = syms[idx:idx + 300]
                ph = ','.join('?' for _ in chunk)
                q = (
                    f'SELECT symbol,as_of,close,volume,open,high,low,received_at,first_seen_at,revision,bar_quality_ok,quality_flags,session_available_at FROM ('
                    f'SELECT symbol,as_of,close,volume,open,high,low,received_at,first_seen_at,revision,bar_quality_ok,quality_flags,session_available_at,'
                    f'ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY as_of DESC) AS rn '
                    f'FROM bars WHERE symbol IN ({ph})'
                    f') WHERE rn<=? ORDER BY symbol ASC, as_of ASC'
                )
                for r in c.execute(q, (*chunk, lim)).fetchall():
                    d = dict(r)
                    sym = d.pop('symbol')
                    d = _annotate_bar_quality_and_vintage(d)
                    if require_quality_ok and int(d.get('bar_quality_ok', 0)) == 0:
                        continue
                    out.setdefault(sym, []).append(d)
        return out

    def upsert_bars(self, rows):
        """
        Upserts daily OHLCV bars while:
          - Preserving immutable first_seen_at and monotonically incrementing revision on content change.
          - Preventing stale prior high/low/open from becoming inconsistent with an updated close/open.
          - Validating OHLC bounds (tol=$0.00011) into bar_quality_ok (1/0) and quality_flags.
          - Recording explicit session_available_at so intraday decisions cannot use same-day final close.
        """
        if not rows:
            return 0
        now_iso = utcnow()
        # Deduplicate incoming rows by (symbol, as_of) preserving last occurrence in batch
        staged = []
        for r in rows:
            sym = str(r['symbol']).upper().strip()
            as_of = str(r.get('as_of') or r['date'])
            staged.append((
                sym,
                as_of,
                float(r['close']),
                float(r.get('volume', 0.0) or 0.0),
                str(r.get('received_at') or now_iso),
                float(r['open']) if r.get('open') is not None else None,
                float(r['high']) if r.get('high') is not None else None,
                float(r['low']) if r.get('low') is not None else None,
                str(r.get('first_seen_at')) if r.get('first_seen_at') else None,
                str(r.get('session_available_at')) if r.get('session_available_at') else session_close_availability_utc(as_of),
            ))

        with self.transaction() as c:
            # Fetch existing rows for incoming (symbol, as_of) keys in batches
            priors = {}
            by_sym = {}
            for rec in staged:
                by_sym.setdefault(rec[0], set()).add(rec[1])
            for sym, dates_set in by_sym.items():
                dates_list = list(dates_set)
                for idx in range(0, len(dates_list), 400):
                    chunk = dates_list[idx:idx + 400]
                    ph = ','.join('?' for _ in chunk)
                    for pr in c.execute(
                        f'SELECT symbol,as_of,close,volume,received_at,open,high,low,first_seen_at,revision '
                        f'FROM bars WHERE symbol=? AND as_of IN ({ph})',
                        (sym, *chunk),
                    ).fetchall():
                        priors[(pr['symbol'], pr['as_of'])] = dict(pr)

            params = []
            for (sym, as_of, close_px, vol, rec_at, in_open, in_high, in_low, in_first_seen, sess_avail) in staged:
                prior = priors.get((sym, as_of))
                if prior is not None:
                    first_seen = prior.get('first_seen_at') or prior.get('received_at') or in_first_seen or rec_at
                    p_open, p_high, p_low, p_close, p_vol = (
                        prior.get('open'), prior.get('high'), prior.get('low'), prior.get('close'), prior.get('volume')
                    )
                    # If incoming revision provides full OHLC, use it directly without mixing prior values.
                    if in_open is not None and in_high is not None and in_low is not None:
                        eff_open, eff_high, eff_low = in_open, in_high, in_low
                    else:
                        eff_open = in_open if in_open is not None else p_open
                        eff_high = in_high if in_high is not None else p_high
                        eff_low = in_low if in_low is not None else p_low
                        # Prevent stale prior high/low/open from contradicting an updated close/open/high/low
                        if in_high is None and eff_high is not None:
                            if close_px > eff_high + OHLC_CONSISTENCY_TOL or (eff_open is not None and eff_open > eff_high + OHLC_CONSISTENCY_TOL):
                                eff_high = None
                        if in_low is None and eff_low is not None:
                            if close_px < eff_low - OHLC_CONSISTENCY_TOL or (eff_open is not None and eff_open < eff_low - OHLC_CONSISTENCY_TOL):
                                eff_low = None
                        if in_open is None and eff_open is not None:
                            if (eff_high is not None and eff_open > eff_high + OHLC_CONSISTENCY_TOL) or (
                                eff_low is not None and eff_open < eff_low - OHLC_CONSISTENCY_TOL
                            ):
                                eff_open = None
                        if in_high is None and in_low is None and eff_high is not None and eff_low is not None and eff_high < eff_low - OHLC_CONSISTENCY_TOL:
                            eff_high, eff_low = None, None

                    def _diff(a, b):
                        if a is None and b is None:
                            return False
                        if a is None or b is None:
                            return True
                        return abs(float(a) - float(b)) > 1e-9

                    changed = any((
                        _diff(close_px, p_close),
                        _diff(vol, p_vol),
                        _diff(eff_open, p_open),
                        _diff(eff_high, p_high),
                        _diff(eff_low, p_low),
                    ))
                    revision = int(prior.get('revision') or 1) + (1 if changed else 0)
                else:
                    first_seen = in_first_seen or rec_at
                    eff_open, eff_high, eff_low = in_open, in_high, in_low
                    revision = 1

                q_ok, q_flags = validate_bar_ohlc(eff_open, eff_high, eff_low, close_px)
                params.append((
                    sym, as_of, close_px, vol, rec_at,
                    eff_open, eff_high, eff_low,
                    first_seen, revision, q_ok, q_flags, sess_avail,
                ))
                # Update in-batch cache so duplicate (sym, as_of) in same call increments revision accurately
                priors[(sym, as_of)] = {
                    'symbol': sym, 'as_of': as_of, 'close': close_px, 'volume': vol,
                    'received_at': rec_at, 'open': eff_open, 'high': eff_high, 'low': eff_low,
                    'first_seen_at': first_seen, 'revision': revision,
                }

            c.executemany(
                'INSERT INTO bars (symbol,as_of,close,volume,received_at,open,high,low,'
                'first_seen_at,revision,bar_quality_ok,quality_flags,session_available_at) '
                'VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) '
                'ON CONFLICT(symbol,as_of) DO UPDATE SET '
                'close=excluded.close,volume=excluded.volume,received_at=excluded.received_at,'
                'open=excluded.open,high=excluded.high,low=excluded.low,'
                'first_seen_at=COALESCE(bars.first_seen_at,excluded.first_seen_at),'
                'revision=excluded.revision,'
                'bar_quality_ok=excluded.bar_quality_ok,'
                'quality_flags=excluded.quality_flags,'
                'session_available_at=excluded.session_available_at',
                params,
            )
            c.executemany(
                'INSERT OR IGNORE INTO bar_revisions ('
                'symbol,as_of,revision,received_at,first_seen_at,open,high,low,'
                'close,volume,bar_quality_ok,quality_flags,session_available_at'
                ') VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',
                [
                    (
                        sym, as_of, rev, rec_at, first_seen, eff_o, eff_h, eff_l,
                        close_px, vol, q_ok, q_flags, sess_avail,
                    )
                    for (sym, as_of, close_px, vol, rec_at, eff_o, eff_h, eff_l,
                         first_seen, rev, q_ok, q_flags, sess_avail) in params
                ],
            )
        return len(params)

    def research(self, table, key, payload, updated_at=None):
        if table not in ('equity_research','option_research'):
            raise ValueError('Unknown research collection')
        pk_col='symbol' if table=='equity_research' else 'contract_id'
        ts=str(updated_at) if updated_at else utcnow()
        with self.transaction() as c:
            c.execute(f'INSERT OR REPLACE INTO {table} ({pk_col},payload,updated_at) VALUES (?,?,?)',(key,json.dumps(payload,allow_nan=False),ts))

    def research_batch(self, table, items, updated_at=None):
        if table not in ('equity_research', 'option_research'):
            raise ValueError('Unknown research collection')
        if not items:
            return 0
        pk_col = 'symbol' if table == 'equity_research' else 'contract_id'
        default_ts = str(updated_at) if updated_at else utcnow()
        params = [
            (
                key,
                json.dumps(payload, allow_nan=False),
                str(item_ts) if item_ts else default_ts,
            )
            for key, payload, *rest in (
                (it[0], it[1], it[2] if len(it) > 2 else None) for it in items
            )
            for item_ts in (rest[0],)
        ]
        with self.transaction() as c:
            c.executemany(
                f'INSERT OR REPLACE INTO {table} ({pk_col},payload,updated_at) VALUES (?,?,?)',
                params,
            )
        return len(params)

    def ranked(self, limit=100):
        cutoff=(datetime.now(timezone.utc)-timedelta(hours=24)).isoformat()
        with self.connect() as c:
            rows=c.execute("SELECT payload FROM equity_research WHERE updated_at>=? AND payload IS NOT NULL AND payload != ''",(cutoff,)).fetchall()
        values=[]
        for r in rows:
            if not r or not r[0]:continue
            try:
                obj=json.loads(r[0])
                if isinstance(obj,dict):values.append(obj)
            except Exception:
                continue
        return sorted(values,key=lambda r:r.get('discovery_score',0),reverse=True)[:limit]
