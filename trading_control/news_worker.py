"""Independent RSS and quota-controlled HeadlineFeed ingestion."""
import hashlib
import html
import importlib.util
import json
import logging
import re
import sys
import threading
import time
import urllib.error
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse
from urllib.parse import quote_plus
from .discovery_common import Worker, fetch
from .types import parse_timestamp, utcnow


def published_time(value):
    if not value:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    dt = None
    try:
        dt = parse_timestamp(raw)
    except (ValueError, TypeError):
        try:
            dt = parsedate_to_datetime(raw)
        except (ValueError, TypeError):
            norm = raw[:-1] + '+00:00' if raw.endswith(('Z', 'z')) else raw
            try:
                dt = datetime.fromisoformat(norm)
            except (ValueError, TypeError):
                for fmt in ('%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M', '%Y/%m/%d %H:%M:%S', '%a, %d %b %Y %H:%M:%S'):
                    try:
                        dt = datetime.strptime(raw, fmt)
                        break
                    except ValueError:
                        continue
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def clean_text(text):
    return re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]+>',' ',text or ''))).strip()


def parse_feed(raw, source, now=None):
    now=now or datetime.now(timezone.utc)
    root=ET.fromstring(raw)
    items=root.findall('.//item') or root.findall('.//{http://www.w3.org/2005/Atom}entry')
    rows=[]
    for item in items[:100]:
        def field(name,atom=None):
            return item.findtext(name) or item.findtext('{http://www.w3.org/2005/Atom}'+(atom or name)) or ''
        title=clean_text(field('title'));body=clean_text(field('description','summary'))
        timestamp=published_time(field('pubDate','published') or field('updated'))
        if not title or not timestamp:continue
        pub_dt=parse_timestamp(timestamp)
        age=(now-pub_dt).total_seconds()
        if not -180<=age<=86400:continue
        if age<0:
            timestamp=now.isoformat()
        link=field('link')
        if not link:
            element=item.find('{http://www.w3.org/2005/Atom}link')
            if element is not None:link=element.get('href','')
        publisher=item.find('source')
        publisher_domain=urlparse(publisher.get('url','')).hostname if publisher is not None else None
        rows.append({'title':title,'body':body[:16000],'source':publisher_domain or source,'url':link,
                     'published_at':timestamp,'received_at':now.isoformat()})
    return rows


AMBIGUOUS_SINGLE_NAMES = {
    'news', 'target', 'price', 'market', 'shares', 'stock', 'stocks', 'capital', 'holdings', 'group',
    'trust', 'system', 'systems', 'energy', 'global', 'first', 'united', 'national', 'american',
    'general', 'select', 'premier', 'summit', 'horizon', 'pioneer', 'alliance', 'partners', 'resources',
    'nasdaq', 'nyse', 'cboe', 'amex', 'reuters', 'bloomberg', 'forbes', 'fortune', 'barrons',
    'benzinga', 'marketwatch', 'morningstar', 'factset', 'strategy', 'post', 'people', 'team',
    'star', 'bullish', 'bill', 'bancorp', 'match', 'popular', 'safe', 'ball', 'reliance', 'rogers',
    'stewart', 'quantum', 'happen', 'monster', 'pool', 'waters', 'root', 'citizens', 'stem', 'crown',
    'block', 'dana', 'flex', 'fold', 'grab', 'pros', 'stride', 'strive', 'toast', 'troops', 'discover',
    'fidelity', 'vanguard', 'evercore', 'oppenheimer', 'lazard', 'southern', 'spire', 'shell', 'repay',
    'lear', 'dave', 'seer', 'snap', 'vale', 'zoom', 'forward', 'progress', 'guardian', 'warrior',
    'encore', 'meridian', 'catalyst', 'velocity', 'pinnacle', 'heritage', 'keystone', 'landmark',
    'amplify', 'banner', 'berry', 'buckle', 'click', 'coherent', 'compass', 'employers', 'enact',
    'fluent', 'fossil', 'harmonic', 'integer', 'interface', 'intrusion', 'joint', 'lineage',
    'navigator', 'noble', 'reformation', 'snail', 'stewards', 'stratum', 'torrid', 'national bank',
    'new york times', 'spacex', 'anthropic', 'openai', 'paramount',
    'realty', 'income', 'dominion', 'motor', 'motors'
}
AMBIGUOUS_PROSE_TICKERS = {
    'ALL', 'ARE', 'CAN', 'FOR', 'HAS', 'NOW', 'ONE', 'OUT', 'SEE', 'TWO', 'WAY', 'YOU', 'NEW', 'LOW',
    'BIG', 'RUN', 'EAT', 'KEY', 'PAY', 'NET', 'CAR', 'MAN', 'DAY', 'TEN', 'ANY', 'ODD', 'TOP', 'BUY',
    'ICE', 'AIR', 'ARM', 'ELF', 'FIX', 'FUN', 'GAP', 'HIT', 'JOB', 'LAW', 'LEG', 'LOG', 'MAP', 'MEN',
    'OIL', 'OWL', 'PAR', 'PIN', 'POST', 'PRO', 'RAW', 'RED', 'SAY', 'SET', 'SIX', 'SKY', 'SON',
    'SUN', 'TAX', 'TEA', 'TRY', 'USE', 'VET', 'WAR', 'WIN', 'YES', 'TRUE', 'WOW', 'TALK', 'FOLD', 'FARM',
    'FORA', 'SOL', 'AI', 'ON', 'BE', 'IT', 'VS', 'BY', 'AS', 'DE', 'AN', 'EL', 'SO', 'HE', 'TV', 'UP',
    'OR', 'GO', 'AD', 'REAL', 'OPEN', 'NEXT', 'SAFE', 'BALL', 'FIVE', 'VIA', 'LIFE', 'TECH', 'GAME',
    'HELP', 'RACE', 'EVER', 'FOUR', 'PLAY', 'WEST', 'DRUG', 'SELF', 'CASH', 'GOLD', 'STEP', 'PATH',
    'WORK', 'CARE', 'HOME', 'BEST', 'FAST', 'NINE', 'PEAK', 'EDGE', 'CORE', 'LINK', 'WAVE', 'RUSH',
    'TURN', 'VIEW', 'WISE', 'ZOOM', 'STAR', 'TEAM', 'BILL', 'POOL', 'ROOT', 'STEM', 'BULL', 'BEAR',
    'PUMP', 'HOLD', 'HIGH', 'GOOD', 'MAIN', 'LINE', 'LIVE', 'LOVE', 'MIND', 'MOVE', 'MUST', 'NAME',
    'NEAR', 'NEED', 'NICE', 'NOTE', 'ONCE', 'ONLY', 'OVER', 'PACE', 'PACK', 'PAGE', 'PAID', 'PAIN',
    'PAIR', 'PARK', 'PART', 'PASS', 'PAST', 'PICK', 'PLAN', 'PLOT', 'PLUG', 'PLUS', 'POLL', 'POOR',
    'PORT', 'PURE', 'PUSH', 'QUIT', 'RAID', 'RAIL', 'RAIN', 'RAMP', 'RANK', 'RARE', 'RATE', 'READ',
    'REAR', 'RENT', 'REST', 'RICE', 'RICH', 'RIDE', 'RING', 'RISE', 'RISK', 'ROAD', 'ROCK', 'ROLE',
    'ROLL', 'ROOF', 'ROOM', 'ROPE', 'ROSE', 'ROUT', 'RULE', 'SAID', 'SAIL', 'SAKE', 'SALE', 'SALT',
    'SAME', 'SAND', 'SAVE', 'SCAN', 'SEAL', 'SEAT', 'SEED', 'SEEK', 'SEEM', 'SEEN', 'SELL', 'SEND',
    'SENT', 'SHIP', 'SHOE', 'SHOP', 'SHOT', 'SHOW', 'SHUT', 'SICK', 'SIDE', 'SIGN', 'SITE', 'SIZE',
    'SKIN', 'SKIP', 'SLOW', 'SNAP', 'SNOW', 'SOFT', 'SOIL', 'SOLD', 'SOLE', 'SOME', 'SONG', 'SOON',
    'SORT', 'SOUL', 'SPOT', 'STAY', 'STOP', 'SUCH', 'SUIT', 'SURE', 'SWAP', 'SWIM', 'SYNC', 'TAIL',
    'TAKE', 'TALE', 'TALL', 'TANK', 'TAPE', 'TASK', 'TEAR', 'TELL', 'TEND', 'TENT', 'TERM', 'TEST',
    'TEXT', 'THAN', 'THAT', 'THEM', 'THEN', 'THEY', 'THIN', 'THIS', 'THUS', 'TICK', 'TIDE', 'TIER',
    'TIES', 'TILE', 'TILL', 'TIME', 'TINY', 'TIPS', 'TIRE', 'TOLD', 'TOLL', 'TONE', 'TOOK', 'TOOL',
    'TOPS', 'TORE', 'TORN', 'TOUR', 'TOWN', 'TOYS', 'TRAP', 'TRAY', 'TREE', 'TREK', 'TRIM', 'TRIO',
    'TRIP', 'TUBE', 'TUNE', 'TWIN', 'TYPE', 'UNIT', 'UPON', 'URGE', 'USED', 'USER', 'USES', 'VAIN',
    'VARY', 'VAST', 'VERY', 'VEST', 'VETO', 'VIBE', 'VICE', 'VINE', 'VOID', 'VOLT', 'VOTE', 'WAGE',
    'WAIT', 'WAKE', 'WALK', 'WALL', 'WANT', 'WARD', 'WARM', 'WARN', 'WASH', 'WAYS', 'WEAK', 'WEAR',
    'WEEK', 'WELL', 'WENT', 'WERE', 'WHAT', 'WHEN', 'WHOM', 'WIDE', 'WIFE', 'WILD', 'WILL', 'WIND',
    'WINE', 'WING', 'WIRE', 'WISH', 'WITH', 'WOKE', 'WOLF', 'WOOD', 'WOOL', 'WORD', 'WORE', 'WORM',
    'WORN', 'WRAP', 'YARD', 'YEAR', 'YOUR', 'ZERO', 'ZONE', 'ASX', 'CVE', 'NWS', 'NWSA', 'CIA', 'CMA',
    'BNS', 'CFG', 'RF', 'SF', 'DAN', 'CCK', 'FLD', 'TISI', 'STHO', 'PPLI', 'BLSH', 'TBBK', 'BPOP',
    'HAPN', 'QMCO', 'CTO', 'COO', 'CEO', 'CFO', 'CIO', 'SVP', 'EVP', 'PRE', 'ADV', 'DEF', 'EPS', 'ROE',
    'ROA', 'YOY', 'QOQ', 'MOM', 'IPO', 'ETF', 'GDP', 'CPI', 'PPI', 'PCE', 'FED', 'SEC', 'FDA', 'DOJ',
    'FTC', 'EPA', 'DOD', 'HHS', 'CMS', 'NIH', 'CDC', 'FCC', 'FAA', 'TSA', 'IRS', 'USD', 'EUR', 'GBP',
    'CAD', 'AUD', 'JPY', 'CNY', 'HKD', 'SGD', 'INR', 'CHF', 'BTC', 'ETH', 'USA'
}

DERIVATIVE_OR_INVERSE_ETF_TICKERS = {
    'PSQ', 'SQQQ', 'TQQQ', 'QID', 'QLD', 'SDS', 'SH', 'SPXU', 'SPXS', 'SPXL', 'UPRO',
    'SOXL', 'SOXS', 'TSLL', 'TSLQ', 'TSLS', 'TSLT', 'TSLY', 'TSDD',
    'NVDL', 'NVDS', 'NVDU', 'NVDX', 'NVDY', 'NVDQ',
    'CONL', 'CONY', 'MSTU', 'MSTZ', 'MSTX', 'MSTY',
    'INTW', 'SOFX', 'MVLL', 'DRAY', 'CRWC', 'DJTU', 'ANTW', 'OAIW', 'CPNX', 'CRMU', 'PYPY', 'AFRU',
    'HUTG', 'BRKW', 'COZX', 'AMZW', 'AMZY', 'AAPE', 'ACHX', 'AMDL', 'AMDY', 'MSFU', 'MSFO',
    'AAPU', 'APLY', 'GGLL', 'GOOY', 'METU', 'FBY', 'NFLY', 'PLTU', 'PLTD', 'SMCX', 'AVGU',
    'ARMU', 'IONX', 'OKLL', 'HODU', 'YMAX', 'YMAG', 'ULTY', 'QDTE', 'XDTE', 'RDTE',
    'UVXY', 'UVIX', 'SVIX', 'SVXY', 'VXX', 'LABU', 'LABD', 'TZA', 'FAS', 'FAZ', 'DPST', 'TMF', 'TMV', 'BOIL', 'KOLD',
}

POLLUTED_ETF_OR_DERIVATIVE_TICKERS = DERIVATIVE_OR_INVERSE_ETF_TICKERS | {
    'FBND', 'HAWX', 'BMSI', 'IEUR', 'GOVT', 'AVSC', 'CNEQ', 'CSRE',
    'DFAI', 'DFEM', 'EWZS', 'IWF', 'JQUA', 'POCT', 'PSEP', 'AGIQ', 'DLFE', 'TNA', 'XXSP', 'AUROW', 'FFR',
    'LRGF', 'ITA', 'JUSA', 'URA', 'VGSR', 'SPCX', 'ANT', 'OURA', 'BSTT', 'MSSE', 'FBTC', 'FILG',
    'FXB', 'FXY', 'FXE', 'DJP', 'WIA', 'EOI', 'ETB', 'USA', 'AGZD', 'DGRW', 'DGRS', 'FDT', 'FNK',
    'FPA', 'FTC', 'FYT', 'GRID', 'IAE', 'IHD', 'MDIV', 'QABA', 'QCLN', 'QMID', 'QSML', 'TDIV',
    'UNIY', 'VSS', 'VTEB', 'WCLD', 'IAU', 'IAUM', 'IIM', 'OIA', 'VCV', 'VGM', 'VKI', 'VKQ',
    'VLT', 'VMO', 'VPV', 'VTN', 'VVR', 'SKHY'
}

_DERIVATIVE_ETF_SPAN_RE = re.compile(
    r'(?:'
    r'\b(?:ProShares|Direxion|GraniteShares|YieldMax|Defiance|Roundhill|Kurv|REX(?:\s+Shares)?|T-Rex|Tradr|Leverage\s+Shares)\b'
    r'[^.;:\n]{0,85}?\b(?:ETF|ETN|Shares|Fund|Trust)\b(?:\s*\([^)]{1,24}\))?'
    r'|\b[A-Z][A-Za-z0-9&\-\s]{0,55}?\b(?:Short\s+[A-Z]{2,5}\s+ETF|Short\s+ETF|Inverse\s+ETF|UltraPro[^.;:\n]{0,30}?ETF|'
    r'UltraShort[^.;:\n]{0,30}?ETF|Growth\s*&\s*Income\s+ETF|Option\s+Income[^.;:\n]{0,30}?ETF|'
    r'Covered\s+Call\s+ETF|Income\s+ETF|Distribution\s+(?:Target|Tg)\s+\d+\s+ETF)\b(?:\s*\([^)]{1,24}\))?'
    r')',
    re.I,
)

_DERIVATIVE_ETF_MARKER_RE = re.compile(
    r'(?:'
    r'\b(?:proshares\s+(?:short|ultrashort|ultra\b)|yieldmax|graniteshares|direxion|defiance\s+(?:daily|etf|leveraged|option)|'
    r'roundhill|kurv\b|rex\s+shares|rex\s+[A-Z]{2,5}\s+(?:growth|income|etf)|t-rex\s+2x|tradr\s+2x|leverage\s+shares)\b'
    r'|\b(?:psq|sqqq|tqqq|qid|qld|sds|spxu|spxs|spxl|upro|soxl|soxs|tsll|tslq|tsls|tsly|nvdl|nvds|nvdy|conl|cony|mstu|mstz|msty)\b'
    r'|\b(?:short\s+[A-Z]{2,5}\s+etf|short\s+etf|inverse\s+etf|ultrapro|ultrashort|'
    r'(?:growth\s*&\s*)?income\s+etf|option\s+income(?:\s+strategy)?\s+etf|covered\s+call\s+etf|'
    r'distribution\s+(?:target|tg)\s+\d+\s+etf|daily\s+(?:target|bull|bear|long|short)\b[^.;]{0,30}\betf)\b'
    r'|\b(?:-?[123](?:\.\d+)?x)\s+(?:long|short|bull|bear|daily|inverse)\b'
    r'|\b[23]x\s+(?:long|short|bull|bear|daily|[A-Z]{2,5}\b)'
    r')',
    re.I,
)


def strip_derivative_etf_spans(text: str) -> str:
    if not text:
        return ''
    return _DERIVATIVE_ETF_SPAN_RE.sub(' ', str(text))


def is_derivative_etf_headline(article_or_text, extracted_companies=None) -> bool:
    """Returns True when an article headline or extracted company set is about an inverse, leveraged,
    covered-call, or single-stock derivative ETF rather than a primary corporate equity issuer."""
    if isinstance(article_or_text, dict):
        title = str(article_or_text.get('title') or '')
        body = str(article_or_text.get('body') or '')
    else:
        title = str(article_or_text or '')
        body = ''
    if extracted_companies:
        co_list = [str(c).strip() for c in extracted_companies if str(c).strip()]
        if co_list and all(_DERIVATIVE_ETF_MARKER_RE.search(c) for c in co_list):
            return True
    if _DERIVATIVE_ETF_MARKER_RE.search(title):
        stripped_title = strip_derivative_etf_spans(title)
        # Allow through only if a separate non-derivative corporate ticker is explicitly exchange/cashtag-cited in title
        explicit_other = [
            m.upper()
            for m in re.findall(r'(?:\$|\b(?:NASDAQ|NYSE|AMEX)\s*:\s*)([A-Z][A-Z0-9.\-]{0,6})\b', stripped_title, flags=re.I)
            if m.upper() not in DERIVATIVE_OR_INVERSE_ETF_TICKERS
        ]
        if not explicit_other:
            return True
    if not title and body and _DERIVATIVE_ETF_MARKER_RE.search(body):
        return True
    return False

ANALYST_BANKS_AND_EXCHANGES = {
    'WFC', 'GS', 'JPM', 'MS', 'C', 'BAC', 'UBS', 'BCS', 'DB', 'HSBC', 'MFG', 'SMFG', 'MUFG',
    'RY', 'TD', 'BMO', 'BNS', 'CM', 'JEF', 'RJF', 'SF', 'PIPR', 'KEY', 'CFG', 'FITB', 'HBAN',
    'RF', 'MTB', 'ZION', 'CMA', 'NDAQ', 'ICE', 'CBOE', 'EVR', 'OPY'
}

_BANK_IDENTITY_PATTERNS = {
    'WFC': r'wells fargo',
    'GS': r'goldman sachs',
    'JPM': r'jp\s*morgan',
    'MS': r'morgan stanley',
    'C': r'citigroup|\bciti\b',
    'BAC': r'bank of america|\bbofa\b',
    'UBS': r'\bubs\b',
    'BCS': r'barclays',
    'DB': r'deutsche bank',
    'HSBC': r'\bhsbc\b',
    'MFG': r'mizuho',
    'SMFG': r'sumitomo mitsui',
    'MUFG': r'mitsubishi ufj|\bmufg\b',
    'RY': r'royal bank of canada|\brbc\b',
    'TD': r'toronto[- ]dominion|\btd bank\b|\btd cowen\b',
    'BMO': r'bank of montreal|\bbmo\b',
    'BNS': r'bank of nova scotia|scotiabank',
    'CM': r'canadian imperial|\bcibc\b',
    'JEF': r'jefferies',
    'RJF': r'raymond james',
    'SF': r'stifel',
    'PIPR': r'piper sandler',
    'KEY': r'keycorp|keybanc|keybank',
    'CFG': r'citizens financial',
    'FITB': r'fifth third',
    'HBAN': r'huntington bancshares',
    'RF': r'regions financial',
    'MTB': r'm\s*&\s*t bank',
    'ZION': r'zions bancorp',
    'CMA': r'comerica',
    'EVR': r'evercore',
    'OPY': r'oppenheimer',
}

PRIVATE_OR_NON_US_ENTITIES = {
    'openai', 'anthropic', 'spacex', 'stripe', 'databricks', 'xai', 'perplexity', 'bytedance', 'tiktok',
    'epic games', 'valve', 'discord', 'canva', 'figma', 'klarna', 'revolut', 'chime', 'plaid', 'rippling',
    'anduril', 'scale ai', 'mistral', 'cohere', 'huggingface', 'hugging face', 'midjourney', 'stability ai',
    'waymo', 'neuralink', 'fanduel', 'betmgm', 'fanatics', 'fanatics sportsbook', 'hard rock bet', 'betr',
    'binance', 'tether', 'kraken', 'ripple', 'consensys', 'metamask', 'uniswap', 'fidelity', 'vanguard',
    'pimco', 'bridgewater', 'citadel', 'point72', 'millennium', 'elliott', 'elliott management',
    'elliott investment management', 'pershing square', 'third point', 'starboard', 'starboard value',
    'hindenburg', 'hindenburg research', 'muddy waters', 'citron research', 'seaport', 'seaport global',
    'mizuho', 'jefferies', 'piper sandler', 'stifel', 'raymond james', 'keybanc', 'td cowen', 'wedbush',
    'needham', 'oppenheimer', 'bernstein', 'evercore', 'wolfe research', 'truist', 'rosenblatt', 'baird',
    'canaccord', 'berenberg', 'redburn', 'loop capital', 'da davidson', 'd.a. davidson', 'benchmark',
    'craig-hallum', 'btig', 'JMP securities', 'citizens', 'scotiabank', 'bmo capital', 'rbc capital',
    'bloomberg', 'reuters', 'associated press', 'ap news', 'wall street journal', 'wsj', 'financial times',
    'cnbc', 'marketwatch', 'benzinga', 'seeking alpha', 'motley fool', 'yahoo finance', 'investing.com',
    'barrons', "barron's", 'forbes', 'fortune', 'business insider', 'techcrunch', 'stock titan',
    'sk hynix', 'mediachip', 'mediatek', 'kioxia', 'ibiden', 'adlai nortye', 'auo', 's&p 500',
    'dow jones', 'dow jones industrial average'
}

KNOWN_COMPANY_TICKER_MAP = {
    'nvidia': 'NVDA', 'nvidia corp': 'NVDA', 'nvidia corporation': 'NVDA',
    'novo nordisk': 'NVO',
    'tesla': 'TSLA', 'tesla inc': 'TSLA',
    'apple': 'AAPL', 'apple inc': 'AAPL',
    'microsoft': 'MSFT', 'microsoft corp': 'MSFT', 'microsoft corporation': 'MSFT',
    'amazon': 'AMZN', 'amazon.com': 'AMZN', 'amazon web services': 'AMZN',
    'google': 'GOOGL', 'alphabet': 'GOOGL', 'alphabet inc': 'GOOGL',
    'meta': 'META', 'meta platforms': 'META',
    'warner bros': 'WBD', 'warner bros. discovery': 'WBD', 'warner bros discovery': 'WBD',
    'sofi': 'SOFI', 'sofi technologies': 'SOFI', 'social finance': 'SOFI',
    'robinhood': 'HOOD', 'robinhood markets': 'HOOD',
    'palantir': 'PLTR', 'palantir technologies': 'PLTR',
    'ford': 'F', 'ford motor': 'F', 'ford motor company': 'F',
    'paramount global': 'PSKY', 'paramount skydance': 'PSKY',
    'mattel': 'MAT', 'mattel inc': 'MAT',
    'qxo': 'QXO',
    'eli lilly': 'LLY', 'lilly': 'LLY',
    'broadcom': 'AVGO', 'broadcom inc': 'AVGO',
    'amd': 'AMD', 'advanced micro devices': 'AMD',
    'intel': 'INTC', 'intel corp': 'INTC', 'intel corporation': 'INTC',
    'marvell': 'MRVL', 'marvell technology': 'MRVL',
    'micron': 'MU', 'micron technology': 'MU',
    'qualcomm': 'QCOM',
    'taiwan semiconductor': 'TSM', 'tsmc': 'TSM',
    'asml': 'ASML', 'asml holding': 'ASML',
    'arm holdings': 'ARM',
    'super micro': 'SMCI', 'supermicro': 'SMCI', 'super micro computer': 'SMCI',
    'exxon': 'XOM', 'exxonmobil': 'XOM', 'exxon mobil': 'XOM',
    'chevron': 'CVX',
    'occidental petroleum': 'OXY', 'occidental': 'OXY',
    'devon energy': 'DVN',
    'verizon': 'VZ', 'verizon communications': 'VZ',
    'at&t': 'T',
    't-mobile': 'TMUS',
    'disney': 'DIS', 'walt disney': 'DIS',
    'netflix': 'NFLX',
    'trump media': 'DJT', 'trump media & technology': 'DJT',
    'uber': 'UBER', 'uber technologies': 'UBER',
    'lyft': 'LYFT',
    'international paper': 'IP',
    'boeing': 'BA',
    'lockheed': 'LMT', 'lockheed martin': 'LMT',
    'rtx': 'RTX', 'raytheon': 'RTX',
    'northrop grumman': 'NOC',
    'general dynamics': 'GD',
    'pfizer': 'PFE',
    'moderna': 'MRNA',
    'oklo': 'OKLO',
    'nuscale': 'SMR', 'nuscale power': 'SMR',
    'applied digital': 'APLD',
    'ionq': 'IONQ',
    'centrus': 'LEU', 'centrus energy': 'LEU',
    'nano nuclear': 'NNE',
    'usa rare earth': 'USAR',
    'intuitive machines': 'LUNR',
    'rocket lab': 'RKLB',
    'ast spacemobile': 'ASTS',
    'redwire': 'RDW',
    'corning': 'GLW',
    'crowdstrike': 'CRWD', 'crowdstrike holdings': 'CRWD',
    'palo alto networks': 'PANW', 'palo alto': 'PANW',
    'fortinet': 'FTNT',
    'zscaler': 'ZS',
    'cloudflare': 'NET',
    'confluent': 'CFLT',
    'frontier communications': 'FYBR',
    'keurig dr pepper': 'KDP',
    'constellation brands': 'STZ',
    'lamb weston': 'LW',
    'pepsico': 'PEP',
    'coca-cola': 'KO',
    'fastenal': 'FAST',
    'carnival': 'CCL',
    'norwegian cruise': 'NCLH',
    'royal caribbean': 'RCL',
    'nu holdings': 'NU', 'nubank': 'NU',
    'levi strauss': 'LEVI',
    'fubotv': 'FUBO',
    'braze': 'BRZE',
    'range resources': 'RRC',
    'lci industries': 'LCII',
    'novavax': 'NVAX',
    'edgewise': 'EWTX',
    'ventyx': 'VTYX',
    'terns pharmaceuticals': 'TERN',
    'spyre': 'SYRE',
    'aldeyra': 'ALDX',
    'biocryst': 'BCRX',
    'day one biopharmaceuticals': 'DAWN',
    'replimune': 'REPL',
    'abeona': 'ABEO',
    'fastly': 'FSLY',
    'clover health': 'CLOV',
    'mara holdings': 'MARA', 'marathon digital': 'MARA',
    'riot platforms': 'RIOT',
    'coinbase': 'COIN',
    'microstrategy': 'MSTR',
    'oracle': 'ORCL',
    'salesforce': 'CRM',
    'servicenow': 'NOW',
    'snowflake': 'SNOW',
    'datadog': 'DDOG',
    'adobe': 'ADBE',
    'cisco': 'CSCO',
    'arista networks': 'ANET',
    'ibm': 'IBM', 'international business machines': 'IBM',
    'dell technologies': 'DELL',
    'hewlett packard enterprise': 'HPE',
    'walmart': 'WMT',
    'costco': 'COST',
    'home depot': 'HD',
    'unitedhealth': 'UNH', 'unitedhealth group': 'UNH',
    'abbvie': 'ABBV',
    'merck': 'MRK',
    'amgen': 'AMGN',
    'gilead': 'GILD', 'gilead sciences': 'GILD',
    'vertex pharmaceuticals': 'VRTX',
    'regeneron': 'REGN',
    'astrazeneca': 'AZN',
    'caterpillar': 'CAT',
    'john deere': 'DE', 'deere & company': 'DE',
    'honeywell': 'HON',
    'general electric': 'GE', 'ge aerospace': 'GE', 'ge vernova': 'GEV',
    'general motors': 'GM', 'gm': 'GM',
    'rivian': 'RIVN',
    'lucid group': 'LCID',
    'delta air lines': 'DAL',
    'united airlines': 'UAL',
    'american airlines': 'AAL',
    'southwest airlines': 'LUV',
    'starbucks': 'SBUX',
    'mcdonald\'s': 'MCD', 'mcdonalds': 'MCD',
    'chipotle': 'CMG',
    'nike': 'NKE',
    'visa': 'V',
    'mastercard': 'MA',
    'american express': 'AXP',
    'paypal': 'PYPL',
    'affirm': 'AFRM', 'affirm holdings': 'AFRM',
    'shopify': 'SHOP',
    'spotify': 'SPOT',
    'airbnb': 'ABNB',
    'doordash': 'DASH',
    'alibaba': 'BABA',
    'baidu': 'BIDU',
    'jd.com': 'JD',
    'coupang': 'CPNG',
    'aar corp': 'AIR',
    'healthcare realty': 'HR',
    'gaming and leisure properties': 'GLPI',
    'kenvue': 'KVUE',
    'elme communities': 'ELME',
    'madison square garden sports': 'MSGS',
    'cbiz': 'CBZ',
    'schwab': 'SCHW', 'charles schwab': 'SCHW',
    'hilton': 'HLT', 'hilton worldwide': 'HLT',
    'sanofi': 'SNY',
    'flutter': 'FLUT', 'flutter entertainment': 'FLUT',
    'preferred bank': 'PFBC',
    'ryanair': 'RYAAY',
    'sata technology': 'SATA',
    'realty income': 'O',
    'ford motor': 'F',
    'at&t': 'T',
    'citigroup': 'C',
    'dominion energy': 'D',
    'bristol myers squibb': 'BMY',
    'bristol-myers squibb': 'BMY',
    'comcast': 'CMCSA',
    'occidental petroleum': 'OXY',
    'schlumberger': 'SLB',
    'iren': 'IREN', 'iris energy': 'IREN',
    'terawulf': 'WULF',
    'hims & hers': 'HIMS', 'hims and hers': 'HIMS',
    'roblox': 'RBLX', 'roblox corp': 'RBLX',
    'freeport-mcmoran': 'FCX', 'freeport mcmoran': 'FCX',
}

TICKER_TO_ALIASES = {}
for _co_alias, _tk in KNOWN_COMPANY_TICKER_MAP.items():
    TICKER_TO_ALIASES.setdefault(_tk, set()).add(_co_alias)

_SINGLE_LETTER_CANONICAL_NAMES = {
    'O': ('realty income',),
    'F': ('ford motor',),
    'T': ('at&t',),
    'C': ('citigroup',),
    'D': ('dominion energy',),
}

CORE_OPTION_LIQUID_ETFS = {
    'SPY', 'QQQ', 'IWM', 'SMH', 'XLF', 'XLE', 'XLK',
    'TLT', 'IEF', 'SHY', 'BND', 'AGG',
    'GLD', 'SLV', 'GDX', 'UNG', 'IBIT', 'XBI', 'KRE', 'ARKK',
    'EEM', 'EWZ', 'FXI',
}

KNOWN_TICKER_NAME_MAP = {
    'SPY': 'SPDR S&P 500 ETF Trust', 'QQQ': 'Invesco QQQ Trust',
    'IWM': 'iShares Russell 2000 ETF', 'SMH': 'VanEck Semiconductor ETF',
    'XLF': 'Financial Select Sector SPDR Fund', 'XLE': 'Energy Select Sector SPDR Fund',
    'XLK': 'Technology Select Sector SPDR Fund', 'TLT': 'iShares 20+ Year Treasury Bond ETF',
    'IEF': 'iShares 7-10 Year Treasury Bond ETF', 'SHY': 'iShares 1-3 Year Treasury Bond ETF',
    'BND': 'Vanguard Total Bond Market ETF', 'AGG': 'iShares Core U.S. Aggregate Bond ETF',
    'GLD': 'SPDR Gold Trust', 'SLV': 'iShares Silver Trust',
    'GDX': 'VanEck Gold Miners ETF', 'UNG': 'United States Natural Gas Fund, LP',
    'IBIT': 'iShares Bitcoin Trust ETF', 'XBI': 'SPDR S&P Biotech ETF',
    'KRE': 'SPDR S&P Regional Banking ETF', 'ARKK': 'ARK Innovation ETF',
    'EEM': 'iShares MSCI Emerging Markets ETF', 'EWZ': 'iShares MSCI Brazil ETF',
    'FXI': 'iShares China Large-Cap ETF',
    'XLP': 'Consumer Staples Select Sector SPDR Fund', 'XLU': 'Utilities Select Sector SPDR Fund',
    'EFA': 'iShares MSCI EAFE ETF', 'LQD': 'iShares iBoxx $ Investment Grade Corporate Bond ETF',
    'UUP': 'Invesco DB US Dollar Index Bullish Fund', 'VIXY': 'ProShares VIX Short-Term Futures ETF',
    'IREN': 'IREN Limited', 'WULF': 'TeraWulf Inc.', 'APLD': 'Applied Digital Corporation',
    'HOOD': 'Robinhood Markets, Inc.', 'NU': 'Nu Holdings Ltd.', 'RIOT': 'Riot Platforms, Inc.',
    'ASTS': 'AST SpaceMobile, Inc.', 'RKLB': 'Rocket Lab USA, Inc.', 'OKLO': 'Oklo Inc.',
    'HIMS': 'Hims & Hers Health, Inc.', 'BABA': 'Alibaba Group Holding Limited',
    'RBLX': 'Roblox Corporation', 'AAL': 'American Airlines Group Inc.',
    'DAL': 'Delta Air Lines, Inc.', 'RIVN': 'Rivian Automotive, Inc.',
    'GM': 'General Motors Company', 'FCX': 'Freeport-McMoRan Inc.',
    'WFC': 'Wells Fargo & Company', 'BAC': 'Bank of America Corporation',
    'NKE': 'NIKE, Inc.', 'INTC': 'Intel Corporation', 'NFLX': 'Netflix, Inc.',
    'SOFI': 'SoFi Technologies, Inc.', 'SMCI': 'Super Micro Computer, Inc.',
    'UBER': 'Uber Technologies, Inc.', 'MARA': 'MARA Holdings, Inc.', 'IONQ': 'IonQ, Inc.',
    'O': 'Realty Income Corporation', 'F': 'Ford Motor Company',
    'T': 'AT&T Inc.', 'C': 'Citigroup Inc.', 'D': 'Dominion Energy, Inc.',
    'ACLX': 'Arcellx, Inc.', 'ADTX': 'Aditxt, Inc.', 'AFBI': 'Affinity Bancshares, Inc.',
    'AHL': 'Aspen Insurance Holdings Limited', 'AHRT-A': 'American Healthcare REIT, Inc.',
    'AKO.A': 'Embotelladora Andina S.A.', 'AKO.B': 'Embotelladora Andina S.A.',
    'AL': 'Air Lease Corporation', 'ALE': 'ALLETE, Inc.', 'ALEX': 'Alexander & Baldwin, Inc.',
    'ANY': 'Sphere 3D Corp.', 'APGE': 'Apogee Therapeutics, Inc.', 'APLS': 'Apellis Pharmaceuticals, Inc.',
    'APLT': 'Applied Therapeutics, Inc.', 'ASRT': 'Assertio Holdings, Inc.', 'ATAI': 'ATAI Life Sciences N.V.',
    'ATKR': 'Atkore Inc.', 'ATXS': 'Astria Therapeutics, Inc.', 'AVB': 'AvalonBay Communities, Inc.',
    'AVNS': 'Avanos Medical, Inc.', 'BBU': 'Brookfield Business Partners L.P.',
    'BFIN': 'BankFinancial Corporation', 'BH.A': 'Biglari Holdings Inc.', 'BITF': 'Bitfarms Ltd.',
    'BLD': 'TopBuild Corp.', 'BLFS': 'BioLife Solutions, Inc.', 'BLFY': 'Blue Foundry Bancorp',
    'BNZI': 'Banzai International, Inc.', 'BRNS': 'Barinthus Biotherapeutics plc', 'BRY': 'Berry Corporation',
    'BTM': 'Bitcoin Depot Inc.', 'BZH': 'Beazer Homes USA, Inc.', 'CCRN': 'Cross Country Healthcare, Inc.',
    'CEP': 'Cantor Equity Partners, Inc.', 'CFLT': 'Confluent, Inc.', 'CIVI': 'Civitas Resources, Inc.',
    'CLCO': 'Cool Company Ltd.', 'CMA': 'Comerica Incorporated', 'CNTA': 'Centessa Pharmaceuticals plc',
    'COEP': 'Coeptis Therapeutics Holdings, Inc.', 'CPRX': 'Catalyst Pharmaceuticals, Inc.',
    'CRNX': 'Crinetics Pharmaceuticals, Inc.', 'CSGS': 'CSG Systems International, Inc.',
    'CTLP': 'Cantaloupe, Inc.', 'CTRA': 'Coterra Energy Inc.', 'CWAN': 'Clearwater Analytics Holdings, Inc.',
    'CYBR': 'CyberArk Software Ltd.', 'CYCN': 'Cyclerion Therapeutics, Inc.',
    'DAWN': 'Day One Biopharmaceuticals, Inc.', 'DAY': 'Dayforce, Inc.', 'DBRG': 'DigitalBridge Group, Inc.',
    'DENN': "Denny's Corporation", 'DHIL': 'Diamond Hill Investment Group, Inc.',
    'DVAX': 'Dynavax Technologies Corporation', 'EA': 'Electronic Arts Inc.', 'EB': 'Eventbrite, Inc.',
    'EEX': 'Emerald Holding, Inc.', 'EHAB': 'Enhabit, Inc.', 'EKSO': 'Ekso Bionics Holdings, Inc.',
    'ELP': 'Companhia Paranaense de Energia - COPEL', 'ELSE': 'Electro-Sensors, Inc.',
    'EMPG': 'Empro Group Inc.', 'ESPR': 'Esperion Therapeutics, Inc.', 'EWCZ': 'European Wax Center, Inc.',
    'EXAS': 'Exact Sciences Corporation', 'FARM': 'Farmer Bros. Co.', 'FBRX': 'Forte Biosciences, Inc.',
    'FFIC': 'Flushing Financial Corporation', 'FFWM': 'First Foundation Inc.', 'FGNX': 'FibroGen, Inc.',
    'FOLD': 'Amicus Therapeutics, Inc.', 'FONR': 'Fonar Corporation', 'FORA': 'Forian Inc.',
    'FSEA': 'First Seacoast Bancorp', 'FSFG': 'First Savings Financial Group, Inc.',
    'FYBR': 'Frontier Communications Parent, Inc.', 'GBTG': 'Global Business Travel Group, Inc.',
    'GDEN': 'Golden Entertainment, Inc.', 'GHLD': 'Guild Holdings Company',
    'GIFI': 'Gulf Island Fabrication, Inc.', 'GLDD': 'Great Lakes Dredge & Dock Corporation',
    'GMGI': 'Golden Matrix Group, Inc.', 'GTLS': 'Chart Industries, Inc.', 'HBI': 'Hanesbrands Inc.',
    'HCWC': 'Healthy Choice Wellness Corp.', 'HI': 'Hillenbrand, Inc.', 'HOLX': 'Hologic, Inc.',
    'HOUS': 'Anywhere Real Estate Inc.', 'HSII': 'Heidrick & Struggles International, Inc.',
    'HTBK': 'Heritage Commerce Corp', 'IAS': 'Integral Ad Science Holding Corp.', 'IMG': 'Imax Corporation',
    'INFA': 'Informatica Inc.', 'IPG': 'The Interpublic Group of Companies, Inc.', 'IROQ': 'IF Bancorp, Inc.',
    'JAMF': 'Jamf Holding Corp.', 'JFB': 'JFB Construction Holdings', 'JHG': 'Janus Henderson Group plc',
    'JMG': 'JMG Corp.', 'K': 'Kellanova', 'KALV': 'KalVista Pharmaceuticals, Inc.',
    'KORE': 'KORE Group Holdings, Inc.', 'KW': 'Kennedy-Wilson Holdings, Inc.',
    'KZR': 'Kezar Life Sciences, Inc.', 'LBRDA': 'Liberty Broadband Corporation',
    'LBRDK': 'Liberty Broadband Corporation', 'LEG': 'Leggett & Platt, Incorporated',
    'LMFA': 'LM Funding America, Inc.', 'LNKB': 'LINKBANCORP, Inc.', 'LPRO': 'Open Lending Corporation',
    'LPSN': 'LivePerson, Inc.', 'LRHC': 'La Rosa Holdings Corp.', 'LVTX': 'LAVA Therapeutics N.V.',
    'MASI': 'Masimo Corporation', 'MBCN': 'Middlefield Banc Corp.', 'MCW': 'Mister Car Wash, Inc.',
    'MDV': 'Modiv Industrial, Inc.', 'MESA': 'Mesa Air Group, Inc.', 'MGIC': 'Magic Software Enterprises Ltd.',
    'MOFG': 'MidWestOne Financial Group, Inc.', 'MPX': 'Marine Products Corporation',
    'MRCC': 'Monroe Capital Corporation', 'MRUS': 'Merus N.V.', 'MTSR': 'Metsera, Inc.',
    'MURA': 'Mural Oncology plc', 'NCLX': 'NuCana plc', 'NCSM': 'NCS Multistage Holdings, Inc.',
    'NFBK': 'Northfield Bancorp, Inc.', 'NGD': 'New Gold Inc.', 'NSA': 'National Storage Affiliates Trust',
    'NSTS': 'NSTS Bancorp, Inc.', 'NUTR': 'NusaTrip Incorporated', 'NUVL': 'Nuvalent, Inc.',
    'ODP': 'The ODP Corporation', 'ODV': 'Osisko Development Corp.', 'OLPX': 'Olaplex Holdings, Inc.',
    'ONTF': 'ON24, Inc.', 'ORGN': 'Origin Materials, Inc.', 'OS': 'OneStream, Inc.',
    'OTCM': 'OTC Markets Group Inc.', 'PBBK': 'PB Bankshares, Inc.', 'PCH': 'PotlatchDeltic Corporation',
    'PCSC': 'Perceptive Capital Solutions Corp', 'PGRE': 'Paramount Group, Inc.', 'PHGE': 'BiomX Inc.',
    'PINC': 'Premier, Inc.', 'PKST': 'Peakstone Realty Trust', 'PLYM': 'Plymouth Industrial REIT, Inc.',
    'PRA': 'ProAssurance Corporation', 'PRO': 'PROS Holdings, Inc.', 'PSTV': 'Plus Therapeutics, Inc.',
    'PTNM': 'Pitanium Limited', 'PVBC': 'Provident Bancorp, Inc.', 'QNCX': 'Quince Therapeutics, Inc.',
    'QRVO': 'Qorvo, Inc.', 'RMAX': 'RE/MAX Holdings, Inc.', 'RNAM': 'RNAimmune, Inc.',
    'RPTX': 'Repare Therapeutics Inc.', 'SEE': 'Sealed Air Corporation',
    'SEM': 'Select Medical Holdings Corporation', 'SEMR': 'Semrush Holdings, Inc.',
    'SHCO': 'Soho House & Co Inc.', 'SILA': 'Sila Realty Trust, Inc.', 'SKYT': 'SkyWater Technology, Inc.',
    'SLAI': 'Solai Limited', 'SLNO': 'Soleno Therapeutics, Inc.', 'SMLR': 'Semler Scientific, Inc.',
    'SNCY': 'Sun Country Airlines Holdings, Inc.', 'SNV': 'Synovus Financial Corp.',
    'SOHO': 'Sotherly Hotels Inc.', 'SOL': 'Emeren Group Ltd', 'SPR': 'Spirit AeroSystems Holdings, Inc.',
    'SSBI': 'Summit State Bank', 'STEL': 'Stellar Bancorp, Inc.', 'STKL': 'SunOpta Inc.',
    'SWKH': 'SWK Holdings Corporation', 'TALK': 'Talkspace, Inc.', 'TBH': 'Brag House Holdings, Inc.',
    'TBPH': 'Theravance Biopharma, Inc.', 'TBRG': 'TruBridge, Inc.', 'TERN': 'Terns Pharmaceuticals, Inc.',
    'TGNA': 'TEGNA Inc.', 'THR': 'Thermon Group Holdings, Inc.', 'THS': 'TreeHouse Foods, Inc.',
    'TMHC': 'Taylor Morrison Home Corporation', 'TPH': 'Tri Pointe Homes, Inc.', 'TRUE': 'TrueCar, Inc.',
    'TWO': 'Two Harbors Investment Corp.', 'TZUP': 'Thumzup Media Corporation',
    'UBFO': 'United Security Bancshares', 'UDMY': 'Udemy, Inc.', 'UHG': 'United Homes Group, Inc.',
    'VMEO': 'Vimeo, Inc.', 'VRE': 'Veris Residential, Inc.', 'VRME': 'VerifyMe, Inc.',
    'VSTA': 'Vasta Platform Limited', 'VTAK': 'Catheter Precision, Inc.', 'VTLE': 'Vital Energy, Inc.',
    'VTYX': 'Ventyx Biosciences, Inc.', 'VYNE': 'VYNE Therapeutics Inc.',
    'WBD': 'Warner Bros. Discovery, Inc.', 'WBS': 'Webster Financial Corporation',
    'WGRX': 'Wellgistics Health, Inc.', 'WHLM': 'Wilhelmina International, Inc.',
    'WOW': 'WideOpenWest, Inc.', 'WSR': 'Whitestone REIT', 'XOMA': 'XOMA Royalty Corporation',
    'ZEUS': 'Olympic Steel, Inc.', 'ZK': 'ZEEKR Intelligent Technology Holding Limited',
}
for _tk, _aliases in TICKER_TO_ALIASES.items():
    if _tk not in KNOWN_TICKER_NAME_MAP and _aliases:
        KNOWN_TICKER_NAME_MAP[_tk] = sorted(_aliases, key=len, reverse=True)[0].title()


def is_non_equity_instrument(name, symbol='', allow_etf=False):
    sym = str(symbol or '').strip().upper()
    if sym in DERIVATIVE_OR_INVERSE_ETF_TICKERS:
        return True
    if not allow_etf and sym in POLLUTED_ETF_OR_DERIVATIVE_TICKERS:
        return True
    if sym in CORE_OPTION_LIQUID_ETFS and allow_etf:
        return False
    if re.search(r'(?:[.\-]PR(?:[.\-][A-Z0-9]+)?|[.\-]P[A-Z]?)$', sym):
        return True
    if re.search(r'[.\-](?:WS|WT|W|RT|U)(?:[.\-][A-Z])?$', sym):
        return True
    if len(sym) == 5 and sym[-1] in ('W', 'R', 'U', 'Y', 'F', 'Q', 'P', 'Z', 'D', 'M', 'L') and sym not in KNOWN_COMPANY_TICKER_MAP.values() and sym not in KNOWN_TICKER_NAME_MAP:
        return True
    n_low = ' ' + re.sub(r'\s+', ' ', str(name or '').lower()).strip() + ' '
    if not n_low.strip():
        return False
    bad_markers = (
        ' 2x ', ' 3x ', ' -2x', ' -1x', ' -3x', ' 1.5x', ' 1.25x', ' daily target', ' daily bull', ' daily bear',
        ' daily etf', ' daily long', ' daily short', ' graniteshares', ' defiance ', ' direxion',
        ' proshares', ' yieldmax', ' roundhill', ' kurv ', ' rex shares', ' rex ', ' tradr ', ' t-rex ',
        ' leverage shares', ' themes etf', ' short etf', ' inverse etf', ' ultrapro', ' ultrashort',
        ' income etf', ' option income', ' covered call etf', ' distribution target', ' distribution tg ',
        ' weeklypay', ' buffer etf', ' ecosystem', ' warrant', ' warrants', ' right ',
        ' rights ', ' unsponsored', ' depositary receipt', ' depository receipt', ' depositary shares',
        ' depository shares', ' preferred', ' notes due', ' trust units', ' subversive ',
        ' cloud computing fund', ' alphadex fund', ' municipal income', ' municipal trust',
        ' municipal opportunity', ' investment grade municipals', ' senior income trust',
        ' currencyshares', ' grayscale ', ' ethereum trust'
    )
    if any(m in n_low for m in bad_markers):
        return True
    if sym not in CORE_OPTION_LIQUID_ETFS and any(
        m in n_low for m in (' index fund', ' bond fund', ' income fund', ' dividend fund', ' growth fund', ' value fund', ' bitcoin fund', ' gold trust')
    ):
        return True
    if not allow_etf and sym not in CORE_OPTION_LIQUID_ETFS and re.search(r'\b(etf|etn|adr|ads)\b', n_low):
        return True
    return False


def filter_analyst_and_exchange_symbols(symbols, article, extracted_companies=None):
    if not symbols:
        return []
    if is_derivative_etf_headline(article, extracted_companies):
        return []
    title = str((article or {}).get('title') or '')
    body = str((article or {}).get('body') or '')
    text = (title + ' ' + body).strip()
    text_low = text.lower()
    title_low = title.lower()
    allow_etf = bool(re.search(r'\betf[s]?\b', title, re.I)) and not bool(_DERIVATIVE_ETF_MARKER_RE.search(title))
    cleaned = [
        s for s in symbols
        if s and s not in DERIVATIVE_OR_INVERSE_ETF_TICKERS
        and (allow_etf or s not in POLLUTED_ETF_OR_DERIVATIVE_TICKERS)
        and not is_non_equity_instrument('', s, allow_etf=allow_etf)
    ]
    if not cleaned:
        return []
    is_analyst_note = bool(re.search(
        r'\b(price target|target raised|target cut|target lowered|target trim|upgrad(?:e|ed|es)|downgrad(?:e|ed|es)|'
        r'initiates? coverage|reiterates?|maintains?|maintained by|raised to|lowered to|cut to|'
        r'overweight|underweight|outperform|underperform|equal[- ]weight|sector perform|market perform|'
        r'buy rating|sell rating|hold rating|neutral rating|rating lowered|rating raised|rating cut|'
        r'analyst[s]?|research note|brokerage|top pick[s]?|preferred pick|franchise pick)\b',
        text, re.I
    ))
    non_bank_syms = [s for s in cleaned if s not in ANALYST_BANKS_AND_EXCHANGES]
    out = []
    for sym in cleaned:
        if sym == 'RBC' and re.search(r'\brbc\s+capital\b|\bmaintained\s+by\s+rbc\b|\brbc\s+(?:cuts?|raises?|trims?|lowers?|upgrades?|downgrades?|reiterates?|maintains?|initiates?|says?|sees?)\b', text_low):
            if not re.search(r'\brbc\s+bearings\b', text_low):
                continue
        if sym in ('NDAQ', 'ICE', 'CBOE'):
            if sym == 'NDAQ' and not re.search(r'\bnasdaq,?\s+inc\b|\$ndaq\b|\bnasdaq\s*:\s*ndaq\b|\bndaq\s*:\s*nasdaq\b', text_low):
                continue
            if sym == 'ICE' and not re.search(r'\bintercontinental exchange\b|\$ice\b|\bnyse\s*:\s*ice\b|\bice\s*:\s*nyse\b', text_low):
                continue
            if sym == 'CBOE' and not re.search(r'\bcboe global\b|\$cboe\b|\bcboe\s*:\s*cboe\b', text_low):
                continue
        elif sym in ANALYST_BANKS_AND_EXCHANGES:
            id_pat = _BANK_IDENTITY_PATTERNS.get(sym, '')
            explicit_tag = bool(re.search(rf'(?:\$|\b(?:NYSE|NASDAQ|AMEX|TSX)\s*:\s*){re.escape(sym)}\b|\b{re.escape(sym)}\s*:\s*(?:NYSE|NASDAQ|TSX)\b|\(\s*{re.escape(sym)}\s*\)', text, re.I))
            if id_pat and not explicit_tag and not re.search(id_pat, text_low):
                continue
            if sym == 'CFG' and 'first citizens' in text_low and 'citizens financial' not in text_low and not explicit_tag:
                continue
            if re.search(r'\b(?:etf|covered call|direct lending fund)\b', title_low) and not explicit_tag:
                continue
            # Check if the bank is acting as a sell-side commentator/analyst or third-party deal underwriter rather than the subject stock
            bank_commentator_re = re.compile(
                rf'(?:\b(?:by|at|from|according to)\s+(?:analysts?\s+at\s+)?(?:{id_pat or re.escape(sym.lower())})\b|'
                rf'\b(?:{id_pat or re.escape(sym.lower())})\s+(?:says?|sees?|forecasts?|expects?|warns?|cuts?|raises?|trims?|'
                rf'lowers?|maintains?|reiterates?|upgrades?|downgrades?|initiates?|names?|picks?|strategists?|economists?|analysts?|research)\b|'
                rf'\b(?:{id_pat or re.escape(sym.lower())})(?:\s+(?:and|&|,)\s+[a-z\s.&]+)?\s+(?:leads?|led|co-leads?|arranges?|arranged|'
                rf'underwrites?|underwrote|bookrunners?|backs?|backed|finances?|financed|provides?|provided)\b[^:.;]{{0,65}}'
                rf'\b(?:offering|ipo|debt|loan|credit|facility|financing|deal|buyout|notes)\s+for\b|'
                rf'[:\-–—]\s*(?:{id_pat or re.escape(sym.lower())})\s*$)',
                re.I
            )
            bank_self_corp_re = re.compile(
                rf'\b(?:{re.escape(sym)}|{id_pat or re.escape(sym)})\b'
                r'[^:.;]{0,40}\b(?:reports?|announces?|posts?|beats?|misses?|acquires?|appoints?|files?|'
                r'dividend|buyback|net interest income|nii\b|q[1-4]\s+(?:earnings|results|profit|revenue|sales)|'
                r'quarterly\s+(?:earnings|results|profit|revenue)|stock\s+(?:falls?|rises?|slides?|drops?|climbs?|surges?|sinks?)|'
                r'shares?\s+(?:fall|rise|slide|drop|climb|surge|sink|decline|bought|purchased|sold|acquired))\b',
                re.I
            )
            title_explicit_tag = bool(re.search(rf'(?:\$|\b(?:NYSE|NASDAQ|TSX)\s*:\s*){re.escape(sym)}\b|\(\s*{re.escape(sym)}\s*\)', title, re.I))
            if non_bank_syms or is_analyst_note:
                if non_bank_syms and is_analyst_note and not title_explicit_tag:
                    continue
                if not (title_explicit_tag or bank_self_corp_re.search(title)):
                    continue
            elif bank_commentator_re.search(title) and not (title_explicit_tag or bank_self_corp_re.search(title)):
                continue
        out.append(sym)
    return sorted(dict.fromkeys(out))


def resolve_company_to_symbol(name, store=None, broker=None, article=None, sec_directory=None, universe_map=None):
    """Deterministically resolves an extracted company/entity name to its primary US equity symbol."""
    from .osint_worker import vendor_matches_issuer
    raw = str(name or '').strip()
    if not raw or len(raw) < 2:
        return None
    title_text = str((article or {}).get('title') or '')
    allow_etf = bool(re.search(r'\betf[s]?\b', raw + ' ' + title_text, re.I))
    # Reject foreign exchange tickers like (CORS.TO), (XYZ.L), (XYZ.NS), (TSX: XYZ)
    if re.search(r'\(\s*(?:TSX|TSXV|TSE|LSE|LON|ASX|NSE|BSE|HKG|HKEX|TYO|FRA|ETR|EPA|SWX|KRX|SGX)\s*:', raw, re.I):
        return None
    if re.search(r'\(\s*[A-Z0-9]+\.(?:TO|V|CN|L|AX|NS|BO|HK|T|F|DE|PA|AS|MI|MC|SW|KS|KQ|TW|SI|SA|MX)\s*\)', raw, re.I):
        return None

    if sec_directory is None and store is not None:
        try:
            sec_directory = store.get('sec_directory', {}) or {}
        except Exception:
            sec_directory = {}
    sec_directory = sec_directory or {}

    if universe_map is None and store is not None:
        try:
            universe_map = {r['symbol']: r for r in store.universe(max_age_days=365)}
        except Exception:
            universe_map = {}
    universe_map = universe_map or {}

    clean_name = re.sub(r'\s*\([^)]*\)\s*', ' ', raw).strip(' ,.-')
    norm_co = re.sub(
        r'\b(incorporated|inc|corp|corporation|company|co|limited|ltd|holdings|holding|group|plc|sa|nv|ag|common stock|ordinary shares|class [a-c])\b\.?',
        '',
        clean_name,
        flags=re.I
    ).strip(' ,.-').lower()
    norm_co = re.sub(r'\s+', ' ', norm_co)

    if norm_co in PRIVATE_OR_NON_US_ENTITIES or raw.lower().strip() in PRIVATE_OR_NON_US_ENTITIES:
        return None

    # 1. Check explicit parenthetical US exchange or ticker: e.g. (NASDAQ: CRWD), (NYSE: WBD), ($SOFI), (INTC)
    us_exch_m = re.search(r'\(\s*(?:NASDAQ|NYSE|NYSEAMERICAN|AMEX)\s*:\s*\$?([A-Z][A-Z0-9.\-]{0,6})\s*\)', raw, re.I)
    if us_exch_m:
        cand = us_exch_m.group(1).upper()
        if not is_non_equity_instrument(clean_name, cand, allow_etf=allow_etf):
            sec_entry = sec_directory.get(cand) or {}
            uni_entry = universe_map.get(cand) or {}
            resolved_name = sec_entry.get('title') or uni_entry.get('name') or clean_name or cand
            if not is_non_equity_instrument(resolved_name, cand, allow_etf=allow_etf):
                return cand, resolved_name, uni_entry.get('instrument_id', '')

    bare_paren_m = re.search(r'\(\s*\$?([A-Z]{1,5})\s*\)', raw)
    if bare_paren_m:
        cand = bare_paren_m.group(1).upper()
        if not is_non_equity_instrument(clean_name, cand, allow_etf=allow_etf):
            if KNOWN_COMPANY_TICKER_MAP.get(norm_co) == cand or KNOWN_COMPANY_TICKER_MAP.get(clean_name.lower()) == cand:
                sec_entry = sec_directory.get(cand) or {}
                uni_entry = universe_map.get(cand) or {}
                return cand, sec_entry.get('title') or uni_entry.get('name') or clean_name, uni_entry.get('instrument_id', '')
            sec_entry = sec_directory.get(cand) or {}
            uni_entry = universe_map.get(cand) or {}
            ref_title = sec_entry.get('title') or uni_entry.get('name') or ''
            if ref_title and not is_non_equity_instrument(ref_title, cand, allow_etf=allow_etf):
                if not clean_name or vendor_matches_issuer(clean_name, ref_title) or (norm_co and len(norm_co) >= 3 and norm_co in ref_title.lower()):
                    return cand, ref_title, uni_entry.get('instrument_id', '')

    # 2. Check KNOWN_COMPANY_TICKER_MAP
    for key_cand in (raw.lower().strip(), clean_name.lower().strip(), norm_co):
        if key_cand in KNOWN_COMPANY_TICKER_MAP:
            sym = KNOWN_COMPANY_TICKER_MAP[key_cand]
            sec_entry = sec_directory.get(sym) or {}
            uni_entry = universe_map.get(sym) or {}
            resolved_name = sec_entry.get('title') or uni_entry.get('name') or clean_name or sym
            return sym, resolved_name, uni_entry.get('instrument_id', '')

    # 3. Check universe and sec_directory using fast first-token index + vendor_matches_issuer
    if len(norm_co) >= 3 and norm_co not in AMBIGUOUS_SINGLE_NAMES:
        from .osint_worker import _LEGAL_SUFFIX_TOKENS, _VENDOR_ISSUER_ALIASES
        v_tokens = [t for t in re.findall(r'[a-z0-9]+', clean_name.lower()) if t and t not in _LEGAL_SUFFIX_TOKENS]
        if v_tokens:
            first_toks = {v_tokens[0]}
            v_key = ' '.join(v_tokens)
            for al in _VENDOR_ISSUER_ALIASES.get(v_key, ()):
                if al:
                    first_toks.add(al[0])
            cache_key = (id(sec_directory), len(sec_directory), id(universe_map), len(universe_map))
            idx_pair = getattr(resolve_company_to_symbol, '_idx_cache', None)
            if not idx_pair or idx_pair[0] != cache_key:
                uni_idx = {}
                for sym, u_row in universe_map.items():
                    u_name = u_row.get('name') or (sec_directory.get(sym) or {}).get('title') or ''
                    if not u_name:
                        continue
                    c_toks = [t for t in re.findall(r'[a-z0-9]+', u_name.lower()) if t and t not in _LEGAL_SUFFIX_TOKENS]
                    if c_toks:
                        uni_idx.setdefault(c_toks[0], []).append((sym, u_name, u_row.get('instrument_id', '')))
                sec_idx = {}
                for sym, s_row in sec_directory.items():
                    s_title = s_row.get('title') or ''
                    if not s_title:
                        continue
                    c_toks = [t for t in re.findall(r'[a-z0-9]+', s_title.lower()) if t and t not in _LEGAL_SUFFIX_TOKENS]
                    if c_toks:
                        sec_idx.setdefault(c_toks[0], []).append((sym, s_title))
                resolve_company_to_symbol._idx_cache = (cache_key, uni_idx, sec_idx)
            else:
                _, uni_idx, sec_idx = idx_pair
            for ftok in first_toks:
                for sym, u_name, u_inst in uni_idx.get(ftok, ()):
                    if not is_non_equity_instrument(u_name, sym, allow_etf=allow_etf) and vendor_matches_issuer(clean_name, u_name):
                        return sym, u_name, u_inst
            sec_matches = []
            for ftok in first_toks:
                for sym, s_title in sec_idx.get(ftok, ()):
                    if not is_non_equity_instrument(s_title, sym, allow_etf=allow_etf) and vendor_matches_issuer(clean_name, s_title):
                        sec_matches.append((sym, s_title))
            if sec_matches:
                sec_matches.sort(key=lambda item: (item[0] not in universe_map, len(item[0]), item[0]))
                best_sym, best_title = sec_matches[0]
                return best_sym, best_title, (universe_map.get(best_sym) or {}).get('instrument_id', '')

    # 4. Fallback to broker search with strict ETF/derivative filtering and issuer matching
    if broker is not None and clean_name and len(norm_co) >= 3:
        try:
            matches = broker.call('search', {'query': clean_name, 'asset_type': 'instrument', 'limit': 5}).get('results', []) or []
            valid_matches = []
            for row in matches:
                r_sym = str(row.get('symbol') or '').strip().upper()
                r_name = str(row.get('name') or '').strip()
                if not r_sym or not r_name:
                    continue
                if is_non_equity_instrument(r_name, r_sym, allow_etf=allow_etf):
                    continue
                if sec_directory and r_sym not in sec_directory and r_sym not in universe_map:
                    continue
                if vendor_matches_issuer(clean_name, r_name) or (len( matches) == 1 and norm_co in r_name.lower()):
                    valid_matches.append(row)
            if valid_matches:
                best = valid_matches[0]
                return best['symbol'], best['name'], best.get('instrument_id', '')
        except Exception:
            pass
    return None


def _matches_single_letter_ticker(text: str, sym: str, company_name: str = '') -> bool:
    """Strict entity matching for single-letter tickers (`O`, `F`, `T`, `C`, `D`):
    requires exact case-sensitive cashtag (`$O`), complete exchange tag (`NYSE:O` or `(NYSE: O)`),
    or full company name (`Realty Income`), rejecting `'I.P.O.'`, `'Data I/O'`, `$O'Reilly`,
    preferred suffixes (`NYSE:O-PR-A`), and truncated `(NASDAQ:O`."""
    if not text or len(sym) != 1:
        return False
    # Exact cashtag ($O not preceded by letter/digit/dot/slash and not followed by letter/digit/apostrophe/hyphen/slash or .ALNUM like $O.US)
    if re.search(rf"(?<![A-Za-z0-9./])\${re.escape(sym)}(?![A-Za-z0-9'’\-/]|(?:\.[A-Za-z0-9]))", text):
        return True
    # Explicit exchange tag: parenthesized must be closed with `)` so truncated `(NASDAQ:O` or preferred `NYSE:O-PR-A` / `NYSE:O.PR` never match
    if re.search(
        rf"(?:\(\s*(?:NASDAQ|NYSE|NYSEAMERICAN|AMEX)\s*:\s*{re.escape(sym)}\s*\)|(?<!\()\b(?:NASDAQ|NYSE|NYSEAMERICAN|AMEX)\s*:\s*{re.escape(sym)}(?![A-Za-z0-9'’\-/]|(?:\.[A-Za-z0-9])))",
        text,
    ):
        return True
    text_low = text.lower()
    if sym in _SINGLE_LETTER_CANONICAL_NAMES:
        co_candidates = [str(company_name or ''), str(KNOWN_TICKER_NAME_MAP.get(sym, '') or '')] + list(_SINGLE_LETTER_CANONICAL_NAMES.get(sym, ()))
    else:
        co_candidates = [str(company_name or ''), str(KNOWN_TICKER_NAME_MAP.get(sym, '') or '')] + list(TICKER_TO_ALIASES.get(sym, ()))
    for cand_name in co_candidates:
        clean_co = re.sub(
            r'\b(incorporated|inc|corp|corporation|company|co|limited|ltd|holdings|group|plc|sa|nv|ag|common stock|class [a-c])\b\.?',
            '',
            cand_name,
            flags=re.I,
        ).strip(' ,.-').lower()
        if len(clean_co) >= 4 and clean_co not in AMBIGUOUS_SINGLE_NAMES and re.search(rf'(?<!\w){re.escape(clean_co)}(?!\w)', text_low):
            return True
    return False


def article_mentions_symbol(article, symbol, company_name=''):
    if is_derivative_etf_headline(article):
        return False
    raw_text = (article.get('title', '') + ' ' + article.get('body', '')).strip()
    text = strip_derivative_etf_spans(raw_text).strip()
    if not text:
        return False
    sym = str(symbol or '').strip().upper()
    if sym in DERIVATIVE_OR_INVERSE_ETF_TICKERS:
        return False
    if len(sym) == 1:
        return _matches_single_letter_ticker(text, sym, company_name=company_name)
    if sym and re.search(rf'(?:\$|\b(?:NASDAQ|NYSE|AMEX)\s*:\s*|\(){re.escape(sym)}\b', text, flags=re.I):
        return True
    if (len(sym) >= 3 or sym in ('GM', 'GE', 'BA', 'KO', 'PG', 'VZ', 'HD', 'GS', 'MS')) and sym not in AMBIGUOUS_PROSE_TICKERS and re.search(rf'(?<!\w){re.escape(sym)}(?!\w)', text):
        return True
    co_candidates = [str(company_name or '')] + list(TICKER_TO_ALIASES.get(sym, ()))
    for cand_name in co_candidates:
        clean_co = re.sub(
            r'\b(incorporated|inc|corp|corporation|company|co|limited|ltd|holdings|group|plc|sa|nv|ag|common stock|class [a-c])\b\.?',
            '',
            cand_name,
            flags=re.I
        ).strip(' ,.-').lower()
        if len(clean_co) >= 4 and clean_co not in AMBIGUOUS_SINGLE_NAMES and re.search(rf'(?<!\w){re.escape(clean_co)}(?!\w)', text.lower()):
            return True
        tokens = [t for t in re.split(r'[\s,&.-]+', clean_co) if len(t) >= 4 and t not in AMBIGUOUS_SINGLE_NAMES]
        if tokens and re.search(rf'(?<!\w){re.escape(tokens[0])}(?!\w)', text.lower()):
            return True
    return False


def symbol_index(universe):
    """Compile entity patterns once per batch, avoiding the regex cache thrash."""
    names={};tickers=set()
    for row in universe:
        sym=row['symbol']
        raw_name=row.get('name') or ''
        if is_non_equity_instrument(raw_name, sym):
            continue
        if len(sym) == 1 and sym in _SINGLE_LETTER_CANONICAL_NAMES:
            candidate_names = [raw_name] + list(_SINGLE_LETTER_CANONICAL_NAMES.get(sym, ()))
        else:
            candidate_names = [raw_name] + list(TICKER_TO_ALIASES.get(sym, ()))
        for cname in candidate_names:
            name = re.sub(r'\b(incorporated|inc|corp|corporation|company|co|limited|ltd|holdings|common stock)\b\.?', '', cname, flags=re.I).strip(' ,.-').lower()
            if len(name) >= 4 and name not in AMBIGUOUS_SINGLE_NAMES:
                names.setdefault(name, set()).add(sym)
        if len(sym)>=3 and sym not in AMBIGUOUS_PROSE_TICKERS:tickers.add(sym)
    def pattern(values,flags=0):
        return re.compile(r'(?<!\w)(?:'+'|'.join(re.escape(v) for v in sorted(values,key=len,reverse=True))+r')(?!\w)',flags) if values else None
    return names,pattern(names,re.I),pattern(tickers)


def article_symbols(article, universe, index=None):
    if is_derivative_etf_headline(article):
        return []
    raw_text=article['title']+' '+article.get('body','')
    text=strip_derivative_etf_spans(raw_text)
    explicit=set()
    for s in re.findall(r'(?:\$|\b(?:NASDAQ|NYSE|AMEX)\s*:\s*)([A-Z][A-Z0-9.\-]{0,9})\b',text):
        if is_non_equity_instrument('', s):
            continue
        if len(s) == 1 and not _matches_single_letter_ticker(text, s):
            continue
        explicit.add(s)
    names,company_pattern,ticker_pattern=index or symbol_index(universe)
    if company_pattern:
        for match in company_pattern.finditer(text):explicit.update(names[match.group().lower()])
    if ticker_pattern:explicit.update(match.group() for match in ticker_pattern.finditer(text))
    return filter_analyst_and_exchange_symbols(sorted(explicit), article)


_SEVERE_DILUTION_OR_INSOLVENCY_RE = re.compile(
    r'\b(?:public|secondary|equity|stock|share|common|note|notes|debt|convertible|shelf|follow-on|underwritten|registered direct|direct|at-the-market|atm|pipe|upsized|discounted|proposed)\s+offering\b|'
    r'\boffering\s+of\s+(?:\$|\d|common|ordinary|shares|stock|notes|convertible|units|securities)\b|'
    r'\bprices?\s+(?:\$[\d.]+\s*(?:million|billion|[mb])\s+)?(?:public|upsized|secondary|equity|stock|share|direct|convertible)?\s*offering\b|'
    r'(?<!non-)(?<!non )(?<!no )\bdilut(?:ion|ive)\b|\bbankruptcy\b|\bchapter\s+(?:7|11)\b|'
    r'\b(?:debt|loan|credit|bond|note|notes|payment|covenant|mortgage|sovereign)\s+default(?:s|ed|ing)?\b|'
    r'\bdefault(?:s|ed|ing)?\s+on\s+(?:its\s+|their\s+)?(?:debt|loan|loans|bond|bonds|note|notes|interest|payment|payments|obligations|credit)\b|'
    r'\bgoing\s+concern\b'
)

_SEVERE_REGULATORY_RE = re.compile(
    r'\bfraud\b|\brestatement\b|\bcyberattack\b|\bdata\s+breach\b|\brecall\b|'
    r'\binvestigat(?:e|es|ed|ing|ion)\b|\bsubpoena\b|\bantitrust\b|\bsec\s+probe\b|'
    r'\bdoj\s+probe\b|\bouster\b|\bousted\b|\blawsuit\b|\bindict(?:ed|ment)\b|\bclass[- ]action\b|'
    r'\bbankruptcy\b|\bchapter\s+(?:7|11)\b|(?<!non-)(?<!non )(?<!no )\bdilut(?:ion|ive)\b|\bgoing\s+concern\b|'
    r'\b(?:public|secondary|equity|stock|share|common|note|notes|debt|convertible|shelf|follow-on|underwritten|registered direct|direct|at-the-market|atm|pipe|upsized|discounted|proposed)\s+offering\b|'
    r'\boffering\s+of\s+(?:\$|\d|common|ordinary|shares|stock|notes|convertible|units|securities)\b'
)

_NEGATIVE_FDA_OR_CLINICAL_RE = re.compile(
    r'complete response letter|\bcrl\b|fda\s+(?:reject(?:s|ed|ion)?|warning|warn(?:s|ed)?|delay(?:s|ed)?|halt(?:s|ed)?|suspend(?:s|ed)?|ban(?:s|ned)?|action|probe)|'
    r'\bfda\b.{0,45}\b(?:warning\s+letter|warning|delay(?:s|ed)?|halt(?:s|ed)?|reject(?:s|ed|ion)?)\b|'
    r'\b(?:warning\s+letter|delay(?:s|ed)?|halt(?:s|ed)?)\b.{0,45}\bfda\b|'
    r'refusal to file|clinical hold|trial\s+(?:fail(?:s|ed|ure)?|halt(?:s|ed)?|suspend(?:s|ed)?|delay(?:s|ed)?)'
)


def _classify_clause(text: str):
    if re.search(r'\b(?:stock|shares?)\s+(?:acquired|bought|purchased|sold)\s+by\b',text):
        return 'news',0.0
    # Negative FDA/clinical, dilution/bankruptcy/going-concern, and severe regulatory/legal risk ALWAYS precede positive patterns
    if _NEGATIVE_FDA_OR_CLINICAL_RE.search(text):
        return 'approval',-0.7
    if _SEVERE_DILUTION_OR_INSOLVENCY_RE.search(text):
        return 'capital',-0.7
    if _SEVERE_REGULATORY_RE.search(text):
        return 'risk',-0.7
    if re.search(r'\btrading\s+halted\b|\bshares?\s+halted\b|\bhalted\s+trading\b|\bhalted\b|\bprofit\s+warning\b|\brevenue\s+warning\b|\bguidance\s+warning\b|\bwarning\s+letter\b',text):
        return 'risk',-0.55
    if re.search(r'\bshort\s+seller\b|\bshort\s+report\b|\blayoffs\b|\bjob\s+cuts\b|\bworkforce\s+reduction\b|\btariff\b|\bmargin\s+compression\b|\bweak\s+demand\b|\bplunges?\b|\bslumps?\b|\btumbles?\b|\bturns?\s+lower\b|\bturned\s+lower\b|\bunder\s+pressure\b|\bselloff\b|\bsell-off\b|\bcrash(?:es|ed)?\b|\bplummets?\b|\bsinks?\b|\bsank\b',text):
        return 'risk',-0.55
    if re.search(r'cuts guidance|lowers guidance|misses estimates|earnings miss|widens loss|slashes guidance|revenue miss|missed expectations|guidance cut',text):
        return 'earnings',-0.5
    if re.search(r'\bdowngrad(?:e|ed|es)\b|cuts price target|price target cut|price target lowered|underperform|sell rating',text):
        return 'analyst',-0.55
    if re.search(r'\bwarning\b|\bdelay(?:s|ed)?\b',text) and not re.search(r'\bno\s+(?:warning|delay)\b|\bwithout\s+delay\b',text):
        return 'risk',-0.45
    if re.search(r'beats estimates|raises guidance|record revenue|profit jumps|earnings beat|tops estimates|exceeds expectations',text):
        return 'earnings',0.4
    if re.search(r'\bupgrad(?:e|ed|es)\b|raises price target|price target raised|outperform|buy rating|strong buy',text):
        return 'analyst',0.50
    if re.search(r'share buyback|stock repurchase|buyback program|dividend hike|special dividend',text):
        return 'capital',0.45
    patterns=[('earnings',r'revenue surge|revenue soar|revenue jump|record profit|record quarter|strong demand|backlog surge|bookings surge|guidance raise|raises outlook|raised outlook|accelerating growth|margin expansion',0.45),
              ('earnings',r'revenue drop|revenue decline|profit plunge|profit drop|weak guidance|soft guidance|lowered outlook|lowers outlook',-0.45),
              ('approval',r'fda|approved|approval|phase [123]|phase iii|clinical trial|fast track|breakthrough therapy|nda accepted|bla accepted|pdufa|pivotal trial|positive topline',0.6),
              ('contract',r'contract|partnership|award|supply agreement|multi-year deal|commercial agreement|selected by',0.5),
              ('hype_catalyst',r'hyperscaler|data center deal|ai infrastructure|gpu cluster|mega-deal|landmark deal|exclusive partnership|strategic alliance|defense contract|pentagon contract|doe loan|department of energy|short squeeze|gamma squeeze|breakout|all-time high|52-week high|unusual call|blockbuster',0.55),
              ('merger',r'acquisition|acquire|merger|takeover|buyout|strategic review',0.45),
              ('momentum_hype',r'\bsurge[sd]?\b|\bsoar[sed]*\b|\brall(?:y|ies|ied)\b|\bjump[sed]*\b|\bspike[sd]?\b|\bgain[sed]*\b|\boutperform[sed]*\b|\bbullish\b|\bbreakthrough\b|\baccelerate[sd]?\b|\brecord high\b|\btop pick\b|\bconviction buy\b|\bmomentum\b',0.45),
              ('growth_catalyst',r'\blaunch(?:es|ed)?\b|\bunveil[sed]*\b|\bexpand[sed]*\b|\bexpansion\b|\bdeployment\b|\bnext-gen\b|\bcommercializ(?:e|ation)\b|\bproduction ramp\b|\bbacklog\b|\bnew chip\b|\bai model\b|\brobotaxi\b|\bautonomous\b|\bquantum\b|\bnuclear\b',0.40),
              ('risk',r'\bheadwind[s]?\b|\bdownside\b',-0.45),
              ('earnings',r'earnings|revenue|guidance|profit forecast',0.0)]
    for kind,pattern,direction in patterns:
        if re.search(pattern,text):return kind,direction
    return 'news',0.0


def classify(article):
    title_low = str(article.get('title') or '').lower().strip()
    body_low = str(article.get('body') or '').lower().strip()
    full_text = (title_low + ' ' + body_low).strip()
    if re.search(r'\b(?:stock|shares?)\s+(?:acquired|bought|purchased|sold)\s+by\b', full_text):
        return 'news', 0.0
    # Explicit "despite" clause handling: prioritize the main price-action/event clause over the concessive clause,
    # using true clause boundaries (never splitting on mid-word hyphens like 'post-earnings' or 'sell-off'),
    # while never letting routine PR launch/expansion verbs mask severe regulatory/legal probes.
    if re.search(r'\bdespite\b', title_low):
        m_start = re.match(r'^despite\b((?:(?!\s+-\s+)[^,;:—–])*)(?:[,;:—–]|\s+-\s+)\s*(.+)$', title_low)
        if m_start:
            concessive_clause = m_start.group(1).strip()
            main_clause = m_start.group(2).strip()
        else:
            parts = re.split(r'\bdespite\b', title_low, maxsplit=1)
            main_clause = parts[0].strip()
            concessive_clause = parts[1].strip() if len(parts) > 1 else ''
        if main_clause:
            k_main, d_main = _classify_clause(main_clause)
            if abs(d_main) > 0.01:
                if (
                    d_main > 0.0
                    and k_main in ('growth_catalyst', 'contract', 'merger')
                    and concessive_clause
                    and _SEVERE_REGULATORY_RE.search(concessive_clause)
                ):
                    return 'risk', -0.7
                return k_main, d_main
    # Prioritize title classification when title carries a clear directional signal before body noise
    if title_low:
        k_t, d_t = _classify_clause(title_low)
        if abs(d_t) > 0.01:
            return k_t, d_t
    return _classify_clause(full_text)


def parse_json_payload_with_retry(raw_payload, retry_fn=None):
    """
    Safely parses JSON payloads (including markdown-fenced or LLM_ERROR-contaminated responses)
    with an optional single retry callback before raising ValueError.
    """
    for attempt in range(2):
        text = raw_payload.decode('utf-8', errors='replace') if isinstance(raw_payload, (bytes, bytearray)) else str(raw_payload or '')
        cleaned = text.strip()
        if cleaned.startswith('```'):
            cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', cleaned, flags=re.I | re.S).strip()
        if cleaned and 'LLM_ERROR' not in cleaned[:64]:
            try:
                parsed = json.loads(cleaned)
                if isinstance(parsed, dict) and str(parsed.get('status') or '').lower() == 'error' and 'LLM_ERROR' in str(parsed.get('error') or ''):
                    raise ValueError('Upstream LLM_ERROR payload')
                return parsed
            except ValueError:
                start_idx = cleaned.find('{')
                end_idx = cleaned.rfind('}')
                if start_idx >= 0 and end_idx > start_idx:
                    try:
                        return json.loads(cleaned[start_idx:end_idx + 1])
                    except ValueError:
                        pass
        if attempt == 0 and callable(retry_fn):
            raw_payload = retry_fn()
            continue
        break
    raise ValueError('Invalid or LLM_ERROR JSON payload')


class NewsWorker(Worker):
    role='news'
    @staticmethod
    def _extract_quote_spot(q_obj):
        import math
        if not isinstance(q_obj, dict) or q_obj.get('synthetic'):
            return 0.0
        bid_v = float(q_obj.get('bid') or q_obj.get('bid_price') or 0.0)
        ask_v = float(q_obj.get('ask') or q_obj.get('ask_price') or 0.0)
        if bid_v > 0.0 and ask_v >= bid_v and math.isfinite(bid_v) and math.isfinite(ask_v):
            return 0.5 * (bid_v + ask_v)
        for k in ('mid', 'last', 'last_trade_price', 'price', 'bid', 'ask'):
            raw = q_obj.get(k)
            if raw is not None:
                try:
                    val = float(raw)
                    if math.isfinite(val) and val > 0.0:
                        return val
                except (TypeError, ValueError):
                    continue
        return 0.0

    def _preload_spot_cache(self):
        import math, sqlite3
        from contextlib import closing
        cache = {}
        # 1. Base fallback layer: yesterday/prior settled daily bar close
        try:
            with self.store.connect() as conn:
                for sym, px in conn.execute("SELECT symbol, close FROM bars WHERE close > 0 GROUP BY symbol HAVING as_of = MAX(as_of)").fetchall():
                    if sym and px is not None and math.isfinite(float(px)) and float(px) > 0:
                        cache[str(sym).upper()] = float(px)
                # 2. Fresh scanner research quotes from discovery.db:equity_research (within 24h)
                cutoff_24h = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
                for sym, payload_raw in conn.execute(
                    "SELECT symbol, payload FROM equity_research WHERE updated_at >= ?", (cutoff_24h,)
                ).fetchall():
                    if not sym or not payload_raw:
                        continue
                    try:
                        p_doc = json.loads(payload_raw)
                        sc = (p_doc.get('scanner') or {}) if isinstance(p_doc, dict) else {}
                        for sc_k in ('Last', 'Ask Price', 'Price', 'Close'):
                            if sc.get(sc_k) is not None:
                                v_sc = float(sc[sc_k])
                                if math.isfinite(v_sc) and v_sc > 0.0:
                                    cache[str(sym).upper()] = v_sc
                                    break
                    except Exception:
                        continue
        except Exception:
            pass
        # 3. Intraday Q-Lab / live_positions layer from trading_memory.db
        try:
            mem_db = self.root / 'database/trading_memory.db'
            if mem_db.exists():
                with closing(sqlite3.connect(f'file:{mem_db.as_posix()}?mode=ro', uri=True, timeout=2.0)) as conn:
                    for query in (
                        "SELECT symbol, current_price FROM qlab_advanced_physics WHERE current_price > 0",
                        "SELECT symbol, current_price FROM qlab_signals WHERE current_price > 0",
                        "SELECT symbol, current_price FROM live_positions WHERE current_price > 0",
                    ):
                        try:
                            for sym, px in conn.execute(query).fetchall():
                                if sym and px is not None and math.isfinite(float(px)) and float(px) > 0:
                                    cache[str(sym).upper()] = float(px)
                        except Exception:
                            continue
        except Exception:
            pass
        # 4. Fresh observed Robinhood quotes JSONL layer (today / latest session)
        try:
            now_utc = datetime.now(timezone.utc)
            for d_off in (1, 0):
                day_d = now_utc.date() - timedelta(days=d_off)
                key_d = day_d.isoformat()
                for q_cand in (
                    self.root / 'database/observed/quotes' / day_d.strftime('%Y-%m') / f'{key_d}.jsonl',
                    self.root / 'database/observed/quotes' / f'{key_d}.jsonl',
                ):
                    if q_cand.exists():
                        with open(q_cand, encoding='utf-8', errors='replace') as qf:
                            for line in qf:
                                if not line.strip():
                                    continue
                                try:
                                    row_q = json.loads(line)
                                except ValueError:
                                    continue
                                if not isinstance(row_q, dict) or row_q.get('synthetic') or row_q.get('source', 'robinhood') != 'robinhood':
                                    continue
                                s_q = str(row_q.get('symbol') or '').upper()
                                px_q = self._extract_quote_spot(row_q)
                                if s_q and px_q > 0.0:
                                    cache[s_q] = px_q
                        break
        except Exception:
            pass
        # 5. Highest-priority live 8s broker quotes & positions from control.db:state['account']
        try:
            ledger_obj = getattr(self, 'ledger', None)
            acct = ledger_obj.get('account', {}) if ledger_obj is not None else {}
            if isinstance(acct, dict):
                for sym_p, pos_d in (acct.get('positions') or {}).items():
                    if isinstance(pos_d, dict):
                        lp = self._extract_quote_spot(pos_d)
                        if sym_p and lp > 0.0:
                            cache[str(sym_p).upper()] = lp
                for sym_q, q_d in (acct.get('quotes') or {}).items():
                    px_live = self._extract_quote_spot(q_d)
                    if sym_q and px_live > 0.0:
                        cache[str(sym_q).upper()] = px_live
        except Exception:
            pass
        return cache

    def _resolve_spot_price(self, symbol, spot_cache=None):
        import math
        sym_u = str(symbol or '').upper()
        if spot_cache is not None and sym_u in spot_cache:
            return spot_cache[sym_u]
        if spot_cache is not None and symbol in spot_cache:
            return spot_cache[symbol]
        price = 0.0
        # 1. Check live control.db account quotes first
        try:
            ledger_obj = getattr(self, 'ledger', None)
            acct = ledger_obj.get('account', {}) if ledger_obj is not None else {}
            if isinstance(acct, dict):
                q_live = (acct.get('quotes') or {}).get(sym_u) or (acct.get('quotes') or {}).get(symbol)
                price = self._extract_quote_spot(q_live)
        except Exception:
            price = 0.0
        # 2. Check live trading_memory.db tables
        if price <= 0.0:
            try:
                import sqlite3
                from contextlib import closing
                mem_db = self.root / 'database/trading_memory.db'
                if mem_db.exists():
                    with closing(sqlite3.connect(f'file:{mem_db.as_posix()}?mode=ro', uri=True, timeout=2.0)) as conn:
                        for query in (
                            "SELECT current_price FROM live_positions WHERE symbol = ? AND current_price > 0 LIMIT 1",
                            "SELECT current_price FROM qlab_signals WHERE symbol = ? AND current_price > 0 LIMIT 1",
                            "SELECT current_price FROM qlab_advanced_physics WHERE symbol = ? AND current_price > 0 LIMIT 1",
                        ):
                            try:
                                row = conn.execute(query, (sym_u,)).fetchone()
                                if row and row[0] is not None and math.isfinite(float(row[0])) and float(row[0]) > 0:
                                    price = float(row[0])
                                    break
                            except Exception:
                                continue
            except Exception:
                pass
        # 3. Fall back to prior daily bar close last
        if price <= 0.0:
            try:
                bars = self.store.history(sym_u, limit=1)
                if bars and bars[-1].get('close') is not None:
                    c_val = float(bars[-1]['close'])
                    if math.isfinite(c_val) and c_val > 0:
                        price = c_val
            except Exception:
                pass
        resolved = price if price > 0.0 else 0.0
        if spot_cache is not None and resolved > 0.0:
            spot_cache[sym_u] = resolved
        return resolved

    def headlinefeed(self, symbols, catalyst_keyword=None):
        backoff=self.store.get('headlinefeed_backoff_until')
        streak=int(self.store.get('headlinefeed_429_streak',0) or 0)
        if backoff and parse_timestamp(backoff)>datetime.now(timezone.utc):
            return [],{'status':{'status':'provider_backoff','auxiliary':True,'streak':streak,'resume_at':backoff}},None
        path=self.root/'Options_Trading_Campaign/headlinefeed_client.py'
        spec=importlib.util.spec_from_file_location('discovery_headlinefeed',path)
        mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
        quota=mod.HeadlineFeedQuotaManager(max_daily_budget=self.cfg['headlinefeed_daily_cap'])
        client=mod.HeadlineFeedClient(quota_manager=quota,offline_mode=False)
        rows=[];statuses={}
        now_utc=datetime.now(timezone.utc)
        today=now_utc.date()
        start_iso=(today-timedelta(days=1)).isoformat()
        end_iso=today.isoformat()
        from .calendar import market_session
        sess=market_session(now_utc, include_extended=True)
        m_hours=sess.get('market_hours') or 'closed'
        rem_budget=quota.remaining_budget()
        used_budget=quota.max_daily_budget-rem_budget
        # Session-aware pro-rata quota pacing so overnight/weekend cycles never starve regular trading hours
        if m_hours=='regular_hours':
            active_symbols=list(symbols)
            allow_cat_kw=(rem_budget>=60)
        elif m_hours=='extended_hours':
            # Reserve at least 360 queries before 14:30 UTC on weekdays for regular_hours
            if now_utc.weekday()<5 and now_utc.hour<15 and rem_budget<=360:
                active_symbols=list(symbols[:1]) if rem_budget>=220 else []
                allow_cat_kw=False
            else:
                active_symbols=list(symbols[:2])
                allow_cat_kw=(rem_budget>=420)
        else:
            # Overnight (all_day_hours / closed) or weekend_recess: 1 symbol per cycle within pro-rata envelope
            pro_rata_cap=int(quota.max_daily_budget*((now_utc.hour+1)/24.0)*0.75)
            rth_reserve=360 if (now_utc.weekday()<5 and now_utc.hour<15) else 40
            if rem_budget<=rth_reserve or used_budget>pro_rata_cap:
                active_symbols=[]
                allow_cat_kw=False
            else:
                active_symbols=list(symbols[:1])
                allow_cat_kw=False
        queries=[]
        for symbol in active_symbols:
            terms=mod.TICKER_SEARCH_TERMS.get(symbol,[symbol])
            query_term=terms[-1] if len(terms)>1 else symbol
            if len(str(symbol)) == 1 and str(query_term).upper() == str(symbol).upper():
                sym_u1 = str(symbol).upper()
                _display_single = {'O': 'Realty Income', 'F': 'Ford Motor', 'T': 'AT&T', 'C': 'Citigroup', 'D': 'Dominion Energy'}
                if sym_u1 in _display_single:
                    query_term = _display_single[sym_u1]
                elif KNOWN_TICKER_NAME_MAP.get(sym_u1):
                    query_term = KNOWN_TICKER_NAME_MAP[sym_u1]
            queries.append((symbol, query_term, [symbol]))
        if catalyst_keyword and allow_cat_kw:
            queries.append(('CATALYST:'+catalyst_keyword, catalyst_keyword, []))
        if not queries:
            statuses['quota_pacer']={'status':'quota_conserved','market_hours':m_hours,'remaining_budget':rem_budget}
            return rows,statuses,rem_budget
        any_ok=False
        for label, query_term, seed_symbols in queries:
            if not quota.can_query(1):
                statuses[label]={'status':'quota_conserved','reason':'daily_quota_reached','remaining_budget':quota.remaining_budget()}
                break
            # Use the existing local credential without copying it to configuration or logs.
            body={'title':query_term,'startDate':start_iso,'endDate':end_iso}
            quota.throttle();quota.record_query(label,1,caller='discovery_news')
            try:
                try:
                    raw_hf=fetch(mod.SEARCH_ENDPOINT,body=body,headers={'Authorization':'Bearer '+client.token},timeout=12)
                except TimeoutError:
                    raw_hf=fetch(mod.SEARCH_ENDPOINT,body=body,headers={'Authorization':'Bearer '+client.token},timeout=18)
                data=parse_json_payload_with_retry(
                    raw_hf,
                    retry_fn=lambda: fetch(mod.SEARCH_ENDPOINT,body=body,headers={'Authorization':'Bearer '+client.token},timeout=18),
                )
                items=data.get('headlines',[])
                if not isinstance(items,list):raise ValueError('HeadlineFeed payload missing list')
                any_ok=True
                if streak>0:
                    streak=0
                    self.store.set('headlinefeed_429_streak',0)
                statuses[label]={'status':'ok','query':query_term,'received':len(items)}
                for item in items:
                    title=clean_text(item.get('title',''))
                    published=published_time(item.get('publishedAt') or item.get('published_at') or item.get('pubDate') or item.get('date'))
                    if not title or not published:continue
                    if not -180<=(datetime.now(timezone.utc)-parse_timestamp(published)).total_seconds()<=86400:continue
                    item_url=item.get('url') or item.get('link','')
                    raw_slug=item.get('source') or ''
                    norm_src=mod.normalize_headlinefeed_source(raw_slug,url=item_url) if (raw_slug or item_url) else 'headlinefeed'
                    cand_row={'source':norm_src or 'headlinefeed','title':title,'body':clean_text(item.get('description','')),
                        'url':item_url,'published_at':published,'received_at':utcnow()}
                    verified_seeds = [
                        s for s in seed_symbols
                        if len(str(s)) > 1 or article_mentions_symbol(cand_row, s, KNOWN_TICKER_NAME_MAP.get(str(s).upper(), ''))
                    ]
                    cand_row['symbols'] = verified_seeds
                    rows.append(cand_row)
            except Exception as exc:
                if getattr(exc,'code',None)==429:
                    try:
                        retry_after=max(300.0,float(exc.headers.get('Retry-After',3600) if getattr(exc,'headers',None) else 3600))
                    except (TypeError,ValueError):
                        retry_after=3600.0
                    new_streak=(1 if any_ok else (streak+1))
                    # Exponential auxiliary backoff on repeated 0-success 429s: 1h -> 6h -> 24h
                    exp_floor=3600.0 if new_streak<=1 else (21600.0 if new_streak==2 else 86400.0)
                    seconds=max(retry_after,exp_floor)
                    resume_iso=(datetime.now(timezone.utc)+timedelta(seconds=seconds)).isoformat()
                    self.store.set('headlinefeed_429_streak',new_streak)
                    self.store.set('headlinefeed_backoff_until',resume_iso)
                    statuses[label]={
                        'status':'auxiliary_backoff',
                        'provider_status':'provider_backoff',
                        'auxiliary':True,
                        'streak':new_streak,
                        'resume_at':resume_iso,
                        'error':type(exc).__name__+': '+str(exc)[:120],
                    }
                    break
                statuses[label]={'status':'error','error':type(exc).__name__+': '+str(exc)[:120]}
        return rows,statuses,quota.remaining_budget()

    def _point_in_time_spot_detail(
        self,
        sym,
        ingested_iso,
        h_hrs=24.0,
        now_dt=None,
        spot_cache=None,
        pit_quote_days=None,
        max_quote_lag_seconds=None,
    ):
        """Returns {'spot': float, 'quote_ts': iso_utc, 'price_source': str} strictly within horizon tolerance, or None."""
        try:
            sym_u = str(sym or '').upper().strip()
            if not sym_u:
                return None
            h_val = float(h_hrs if h_hrs is not None else 24.0)
            now_utc = (now_dt or datetime.now(timezone.utc)).astimezone(timezone.utc)
            ing_dt = ingested_iso if isinstance(ingested_iso, datetime) else parse_timestamp(str(ingested_iso))
            ing_dt = ing_dt.astimezone(timezone.utc)
            target_utc = (ing_dt + timedelta(hours=h_val)).astimezone(timezone.utc)
            if now_utc < target_utc:
                return None
            quote_cache = pit_quote_days if isinstance(pit_quote_days, dict) else {}

            def _load_day_quotes(day_d):
                key_d = day_d.isoformat()
                if key_d in quote_cache:
                    return quote_cache[key_d]
                by_sym = {}
                candidates = [
                    self.root / 'database/observed/quotes' / day_d.strftime('%Y-%m') / f'{key_d}.jsonl',
                    self.root / 'database/observed/quotes' / f'{key_d}.jsonl',
                ]
                q_path = next((p for p in candidates if p.exists()), None)
                if q_path is not None:
                    try:
                        with open(q_path, encoding='utf-8', errors='replace') as qf:
                            for line in qf:
                                if not line.strip():
                                    continue
                                try:
                                    row_q = json.loads(line)
                                except ValueError:
                                    continue
                                if not isinstance(row_q, dict) or row_q.get('synthetic') or row_q.get('source', 'robinhood') != 'robinhood':
                                    continue
                                s_q = str(row_q.get('symbol') or '').upper()
                                obs_q_raw = row_q.get('observed_at')
                                rec_q_raw = row_q.get('received_at')
                                ts_q = obs_q_raw or rec_q_raw
                                if not s_q or not ts_q:
                                    continue
                                obs_dt = parse_timestamp(str(ts_q)).astimezone(timezone.utc)
                                if obs_q_raw and rec_q_raw:
                                    rec_dt = parse_timestamp(str(rec_q_raw)).astimezone(timezone.utc)
                                    transport_lag = (rec_dt - obs_dt).total_seconds()
                                    if transport_lag < -5.0 or transport_lag > 120.0:
                                        continue
                                    eff_dt = max(obs_dt, rec_dt)
                                else:
                                    rec_dt = obs_dt
                                    eff_dt = obs_dt
                                b_q = float(row_q.get('bid') or 0.0)
                                a_q = float(row_q.get('ask') or 0.0)
                                if b_q > 0.0 and a_q > 0.0 and a_q < b_q:
                                    continue  # Skip crossed quotes
                                px_q = float(row_q.get('last') or row_q.get('last_trade_price') or 0.0)
                                if px_q <= 0.0 and b_q > 0.0 and a_q >= b_q:
                                    px_q = 0.5 * (b_q + a_q)
                                if px_q > 0.0:
                                    by_sym.setdefault(s_q, []).append((eff_dt, obs_dt, rec_dt, px_q))
                        for s_q in by_sym:
                            by_sym[s_q].sort(key=lambda t: t[0])
                    except Exception as exc_qday:
                        logging.getLogger('trading_control.news_worker').debug('PIT quote log parse skipped for %s: %s', q_path, exc_qday)
                        by_sym = {}
                quote_cache[key_d] = by_sym
                return by_sym

            if max_quote_lag_seconds is not None:
                tol_sec = float(max_quote_lag_seconds)
            elif h_val <= 1.0:
                tol_sec = 1800.0
            elif h_val <= 4.0:
                tol_sec = 3600.0
            else:
                tol_sec = 7200.0
            max_quote_dt = min(now_utc, target_utc + timedelta(seconds=tol_sec))
            for day_off in (0, 1):
                day_cand = target_utc.date() + timedelta(days=day_off)
                if day_cand > max_quote_dt.date():
                    break
                day_map = _load_day_quotes(day_cand)
                for q_eff_dt, q_obs_dt, q_rec_dt, q_px in day_map.get(sym_u, ()):
                    if q_eff_dt >= target_utc:
                        # Finding #12: NEVER return a quote observed OR received AFTER now_utc (evaluated_at)!
                        if q_obs_dt <= now_utc and q_rec_dt <= now_utc and q_eff_dt <= max_quote_dt and q_px > 0:
                            return {
                                'spot': float(q_px),
                                'quote_ts': q_obs_dt.isoformat(),
                                'receipt_ts': q_rec_dt.isoformat(),
                                'outcome_receipt_ts': q_rec_dt.isoformat(),
                                'price_source': 'observed_quote_jsonl',
                            }
                        break

            import zoneinfo
            from datetime import time as dt_time
            from .calendar import get_nyse_early_close_time, is_nyse_holiday
            from .discovery_store import validate_bar_ohlc
            et_tz = zoneinfo.ZoneInfo('America/New_York')
            target_et = target_utc.astimezone(et_tz)
            et_day = target_et.date()
            close_et_time = get_nyse_early_close_time(et_day) or dt_time(16, 0)
            session_has_close_after_target = (
                et_day.weekday() < 5
                and not is_nyse_holiday(et_day)
                and target_et <= datetime.combine(et_day, close_et_time, tzinfo=et_tz)
            )
            min_bar_day = (
                et_day.isoformat()
                if session_has_close_after_target
                else (et_day + timedelta(days=1)).isoformat()
            )
            with self.store.connect() as c_pit:
                b_cols = {r[1] for r in c_pit.execute('PRAGMA table_info(bars)').fetchall()}
                sel_b = ['as_of', 'close']
                for opt_c in ('open', 'high', 'low', 'received_at', 'first_seen_at', 'bar_quality_ok'):
                    if opt_c in b_cols:
                        sel_b.append(opt_c)
                b_pit = c_pit.execute(
                    f"SELECT {','.join(sel_b)} FROM bars WHERE symbol=? AND as_of>=? AND close>0 ORDER BY as_of ASC LIMIT 1",
                    (sym_u, min_bar_day)
                ).fetchone()
                if b_pit and b_pit['close'] and float(b_pit['close']) > 0:
                    b_dict = dict(b_pit)
                    q_ok_stored = int(b_dict.get('bar_quality_ok') if b_dict.get('bar_quality_ok') is not None else 1)
                    q_ok_dyn, _ = validate_bar_ohlc(b_dict.get('open'), b_dict.get('high'), b_dict.get('low'), b_dict.get('close'))
                    if q_ok_stored == 1 and q_ok_dyn == 1:
                        b_day = datetime.fromisoformat(str(b_dict['as_of'])[:10]).date()
                        b_close_et = get_nyse_early_close_time(b_day) or dt_time(16, 0)
                        b_close_utc = datetime.combine(b_day, b_close_et, tzinfo=et_tz).astimezone(timezone.utc)
                        bar_rec_raw = str(b_dict.get('first_seen_at') or b_dict.get('received_at') or '').strip()
                        bar_rec_dt = parse_timestamp(bar_rec_raw).astimezone(timezone.utc) if bar_rec_raw else b_close_utc
                        if b_close_utc <= now_utc and bar_rec_dt <= now_utc and (b_close_utc - target_utc).total_seconds() <= 120.0 * 3600.0:
                            return {
                                'spot': float(b_dict['close']),
                                'quote_ts': b_close_utc.isoformat(),
                                'receipt_ts': bar_rec_dt.isoformat(),
                                'outcome_receipt_ts': bar_rec_dt.isoformat(),
                                'price_source': 'daily_bar_close',
                            }

            if h_val < 4.0 and 0.0 <= (now_utc - target_utc).total_seconds() <= min(tol_sec, 1800.0):
                live_px = self._resolve_spot_price(sym_u, spot_cache if isinstance(spot_cache, dict) else {})
                if live_px and float(live_px) > 0.0:
                    return {
                        'spot': float(live_px),
                        'quote_ts': now_utc.isoformat(),
                        'receipt_ts': now_utc.isoformat(),
                        'outcome_receipt_ts': now_utc.isoformat(),
                        'price_source': 'spot_cache_live',
                    }
        except Exception as exc_pit:
            logging.getLogger('trading_control.news_worker').debug('_point_in_time_spot_detail failed for %s: %s', sym, exc_pit)
            return None
        return None

    def _point_in_time_spot(self, sym, ingested_iso, h_hrs=24.0, now_dt=None, spot_cache=None, pit_quote_days=None):
        detail = self._point_in_time_spot_detail(
            sym,
            ingested_iso,
            h_hrs=h_hrs,
            now_dt=now_dt,
            spot_cache=spot_cache,
            pit_quote_days=pit_quote_days,
        )
        return float(detail['spot']) if isinstance(detail, dict) and detail.get('spot') else None

    @staticmethod
    def _normalize_fallback_domain(feed):
        explicit = str((feed or {}).get('domain') or '').strip().lower()
        if explicit:
            return explicit
        host = (urlparse(str((feed or {}).get('url') or '')).hostname or '').lower()
        for pfx in ('www.', 'feeds.', 'rss.', 'search.', 'moxie.', 'feed.'):
            if host.startswith(pfx):
                host = host[len(pfx):]
        if host == 'content.dowjones.io':
            fname = str((feed or {}).get('name') or '').lower()
            return 'wsj.com' if 'wsj' in fname or 'wall street' in fname else 'marketwatch.com'
        return {'online.wsj.com': 'wsj.com', 'huffingtonpost.com': 'huffpost.com'}.get(host, host)

    def cycle(self):
        feeds=json.loads((self.root/'feeds_config.json').read_text(encoding='utf-8-sig')).get('feeds',[])
        rows=[];sources={}
        sec_ua=str(self.cfg.get('sec_user_agent') or 'RHTradingResearch/2.0')
        gnews_lock=threading.Lock()
        gnews_last_ts=[0.0]
        gnews_min_interval=max(0.0, float(self.cfg.get('google_news_min_interval_seconds', 0.35)))
        rss_retries=max(0, int(self.cfg.get('rss_transient_retries', 3)))
        rss_backoff_base=max(0.0, float(self.cfg.get('rss_retry_backoff_seconds', 0.75)))
        retryable_http_codes={429, 500, 502, 503, 504}

        def _fetch_rss_url(u, *, headers=None, timeout=8):
            host=(urlparse(str(u or '')).hostname or '').lower()
            is_gnews=(host=='news.google.com')
            last_exc=None
            for attempt in range(rss_retries + 1):
                try:
                    if is_gnews:
                        with gnews_lock:
                            if gnews_min_interval > 0.0 and gnews_last_ts[0] > 0.0:
                                wait_s=gnews_min_interval - (time.monotonic() - gnews_last_ts[0])
                                if wait_s > 0.0:
                                    time.sleep(wait_s)
                            gnews_last_ts[0]=time.monotonic()
                            return fetch(u, headers=headers, timeout=timeout)
                    return fetch(u, headers=headers, timeout=timeout)
                except urllib.error.HTTPError as exc_h:
                    last_exc=exc_h
                    code=getattr(exc_h, 'code', None)
                    if code not in retryable_http_codes or attempt >= rss_retries:
                        raise
                    delay_s=rss_backoff_base * (2 ** attempt)
                    try:
                        ra_hdr=exc_h.headers.get('Retry-After') if getattr(exc_h, 'headers', None) else None
                        if ra_hdr is not None and str(ra_hdr).strip().isdigit():
                            delay_s=min(4.0, max(delay_s, float(str(ra_hdr).strip())))
                    except Exception:
                        pass
                    if delay_s > 0.0:
                        time.sleep(delay_s)
                except (urllib.error.URLError, TimeoutError, OSError) as exc_n:
                    last_exc=exc_n
                    if attempt >= rss_retries:
                        raise
                    delay_s=rss_backoff_base * (2 ** attempt)
                    if delay_s > 0.0:
                        time.sleep(delay_s)
            if last_exc is not None:
                raise last_exc
            raise RuntimeError('RSS fetch failed')

        def _fetch_feed(f_obj):
            u=str(f_obj.get('url') or '')
            host=(urlparse(u).hostname or '').lower()
            hdrs={'User-Agent': sec_ua} if host.endswith('sec.gov') else None
            return _fetch_rss_url(u, headers=hdrs)
        max_rss_workers=max(4,int(self.cfg.get('rss_workers') or 4))
        with ThreadPoolExecutor(max_workers=max_rss_workers) as pool:
            jobs={pool.submit(_fetch_feed,f):f for f in feeds}
            for job in as_completed(jobs):
                feed=jobs[job];name=feed['name']
                try:
                    default_src=str(feed.get('domain') or urlparse(feed['url']).hostname or name)
                    items=parse_feed(job.result(),default_src)
                    rows.extend(items);sources[name]={'status':'ok','fresh_articles':len(items)}
                except urllib.error.HTTPError as exc_h:
                    sources[name]={'status':'error','error':f"HTTPError({getattr(exc_h, 'code', '?')})"}
                except Exception as exc:sources[name]={'status':'error','error':type(exc).__name__}
        # Recover publisher coverage through its public Google News RSS index when
        # an old publisher RSS endpoint is broken or carries no current articles.
        fallback_feeds=[]
        for f in feeds:
            st_f=sources[f['name']]
            host_f=(urlparse(str(f.get('url') or '')).hostname or '').lower()
            if st_f['status']!='ok':
                if host_f!='news.google.com':
                    fallback_feeds.append(f)
            elif not st_f.get('fresh_articles'):
                # Skip fallback on weekend-quiet regulatory Atom feeds (SEC/FDA) or feeds already queried via Google News
                if host_f!='news.google.com' and not host_f.endswith(('sec.gov','fda.gov')):
                    fallback_feeds.append(f)
        if fallback_feeds:
            with ThreadPoolExecutor(max_workers=max_rss_workers) as pool:
                jobs={}
                for feed in fallback_feeds:
                    domain=self._normalize_fallback_domain(feed)
                    if not domain or domain=='news.google.com':
                        continue
                    query='site:'+domain+' (business OR earnings OR stock OR economy) when:1d'
                    url='https://news.google.com/rss/search?q='+quote_plus(query)+'&hl=en-US&gl=US&ceid=US:en'
                    jobs[pool.submit(_fetch_rss_url,url)]=(feed,domain)
                for job in as_completed(jobs):
                    feed,domain=jobs[job];name=feed['name']
                    try:
                        items=parse_feed(job.result(),'news.google.com')
                        rows.extend(items)
                        sources[name]={'status':'fallback','publisher_domain':domain,'primary_status':sources[name],
                                       'via':'Public Google News RSS index','fresh_articles':len(items)}
                    except Exception as exc:sources[name]['fallback_error']=type(exc).__name__
        universe=self.store.universe()
        acct_state=self.ledger.get('account',{}) or {}
        held_eq=[str(s).upper().strip() for s in (acct_state.get('positions') or {}).keys() if s]
        held_opt=[str(p.get('symbol')).upper().strip() for p in (acct_state.get('option_positions') or {}).values() if isinstance(p,dict) and p.get('symbol')]
        opt_core_news=[str(s).upper().strip() for s in (self.control.get('options_core_universe') or []) if s]
        opt_hlth=self.ledger.get('options_health',{}) or self.store.get('options_health',{}) or {}
        dyn_news=[str(s).upper().strip() for s in (opt_hlth.get('dynamic_discovery_symbols') or []) if s]
        # Pin per-ticker RSS rotation strictly to held + 36 core + 3 dynamic (~39 symbols, 6/cycle -> ~13m cadence)
        core_tradable_symbols=list(dict.fromkeys(held_eq+held_opt+opt_core_news+dyn_news))
        if not core_tradable_symbols:
            core_tradable_symbols=list(dict.fromkeys(list(self.control.get('symbols') or [])+[r['symbol'] for r in universe[:40]]))
        hf_selected=self.rotation(core_tradable_symbols,int(self.cfg.get('headlinefeed_symbols_per_cycle') or 3),key='headlinefeed_cursor')
        rss_ticker_batch=int(self.cfg.get('ticker_rss_symbols_per_cycle') or 6)
        rss_selected=self.rotation(core_tradable_symbols,rss_ticker_batch,key='news_cursor')
        catalyst_keywords=['FDA approval','Phase 3','raises guidance','beats estimates','contract award','acquisition','buyback','upgrade','downgrade','cuts guidance','misses estimates']
        cat_cursor=int(self.store.get('headlinefeed_catalyst_cursor',0) or 0)
        cat_kw=catalyst_keywords[cat_cursor%len(catalyst_keywords)]
        self.store.set('headlinefeed_catalyst_cursor',cat_cursor+1)
        hf,hf_status,budget=self.headlinefeed(hf_selected,catalyst_keyword=cat_kw);rows.extend(hf)
        # Concurrent per-ticker RSS (Yahoo Finance + Google News) across 6 core/dynamic symbols per cycle
        names={r['symbol']:r['name'] for r in universe}
        def _fetch_ticker_rss(symbol):
            co_name=names.get(symbol) or KNOWN_TICKER_NAME_MAP.get(str(symbol).upper()) or ''
            query=co_name or symbol
            gn_url='https://news.google.com/rss/search?q='+quote_plus(query+' stock when:1d')+'&hl=en-US&gl=US&ceid=US:en'
            yf_url='https://feeds.finance.yahoo.com/rss/2.0/headline?s='+quote_plus(symbol)+'&region=US&lang=en-US'
            collected=[];ok_any=False;errs=[]
            for src_label, t_url, default_src in (('yahoo', yf_url, 'finance.yahoo.com'), ('google', gn_url, 'news.google.com')):
                try:
                    items=parse_feed(_fetch_rss_url(t_url,timeout=8),default_src)
                    ok_any=True
                    for row in items:
                        if article_mentions_symbol(row, symbol, co_name):
                            row['symbols']=[symbol]
                    collected.extend(items)
                except Exception as exc_t:
                    errs.append(f"{src_label}:{type(exc_t).__name__}")
            return symbol, collected, ok_any, errs
        if rss_selected:
            with ThreadPoolExecutor(max_workers=max(6, max_rss_workers)) as t_pool:
                t_jobs={t_pool.submit(_fetch_ticker_rss, sym): sym for sym in rss_selected}
                for t_job in as_completed(t_jobs):
                    sym_t=t_jobs[t_job]
                    try:
                        _, t_items, ok_any, t_errs=t_job.result()
                        rows.extend(t_items)
                        if ok_any:
                            sources['Ticker RSS '+sym_t]={'status':'ok','fresh_articles':len(t_items)}
                        else:
                            sources['Ticker RSS '+sym_t]={'status':'error','error':'; '.join(t_errs)[:100]}
                    except Exception as exc:
                        sources['Ticker RSS '+sym_t]={'status':'error','error':type(exc).__name__}
        added=0;linked=0;index=symbol_index(universe)
        calibrator=None
        try:
            import math
            sed_path=self.root/'Options_Trading_Campaign/feed_sediment_calibrator.py'
            if sed_path.exists():
                sed_spec=importlib.util.spec_from_file_location('discovery_sediment_calibrator',sed_path)
                sed_mod=importlib.util.module_from_spec(sed_spec);sys.modules[sed_spec.name]=sed_mod;sed_spec.loader.exec_module(sed_mod)
                try:
                    calibrator=sed_mod.FeedSedimentCalibrator(auto_sync_mirror=False)
                except TypeError:
                    calibrator=sed_mod.FeedSedimentCalibrator()
        except Exception:
            calibrator=None
        now_dt=datetime.now(timezone.utc)
        spot_cache=self._preload_spot_cache()
        for row in rows:
            row['symbols']=filter_analyst_and_exchange_symbols(sorted(set(row.get('symbols',[]))|set(article_symbols(row,universe,index))),row)
            key,new=self.store.add_article(row);added+=int(new)
            if not new:continue
            kind,direction=classify(row)
            pub_dt=parse_timestamp(row['published_at']).astimezone(timezone.utc)
            rec_iso=str(row.get('received_at') or now_dt.isoformat())
            rec_dt=parse_timestamp(rec_iso).astimezone(timezone.utc)
            extracted_dt=datetime.now(timezone.utc)
            extracted_iso=extracted_dt.isoformat()
            usable_dt=max(rec_dt, extracted_dt)
            usable_iso=usable_dt.isoformat()
            age_hours=max(0.0,(now_dt-pub_dt).total_seconds()/3600.0)
            recency_decay=math.exp(-age_hours/16.0)
            horizon_tag='BREAKING' if age_hours<1.0 else ('FRESH' if age_hours<4.0 else ('INTRADAY' if age_hours<24.0 else 'MATURED'))
            raw_source=row.get('source') or 'unknown'
            source_domain=str(raw_source).strip().lower()
            if source_domain in ('headlinefeed','unknown','news.google.com','google.com','') and row.get('url'):
                url_host=(urlparse(str(row['url'])).hostname or '').lower()
                if url_host and 'news.google.com' not in url_host:
                    source_domain=url_host
            for pfx in ('www.','feeds.','rss.','search.','feed.','news.','finance.','moxie.','ca.finance.','uk.finance.'):
                if source_domain.startswith(pfx) and source_domain!='news.google.com':
                    source_domain=source_domain[len(pfx):]
            w_source=1.0
            if calibrator is not None:
                try:
                    if hasattr(calibrator,'extract_source_domain'):
                        source_domain=calibrator.extract_source_domain(source_domain)
                    w_source=float(calibrator.get_calibrated_source_weight(source_domain))
                except Exception:
                    w_source=1.0
            trust_weight_vintage={
                'weight':round(w_source,3),
                'as_of':extracted_iso,
                'source_domain':source_domain,
                'calibrator_active':calibrator is not None,
            }
            urgency_boost=1.30 if horizon_tag=='BREAKING' else (1.12 if horizon_tag=='FRESH' else 1.0)
            eff_score=round(min(2.5,max(0.10,0.5*w_source*recency_decay*urgency_boost)),4)
            for symbol in row['symbols']:
                linked+=1
                expiry=(pub_dt+timedelta(hours=24)).isoformat()
                self.store.catalyst(symbol,kind,direction,eff_score,{
                    'article_id':key,
                    'producer_kind':'keyword',
                    'source':row['source'],
                    'source_domain':source_domain,
                    'title':row['title'],
                    'url':row['url'],
                    'method':'keyword_event_tag',
                    'direction_is_heuristic':True,
                    'w_source':round(w_source,3),
                    'trust_weight_vintage':trust_weight_vintage,
                    'recency_decay':round(recency_decay,4),
                    'horizon':horizon_tag,
                    'published_at':pub_dt.isoformat(),
                    'received_at':rec_dt.isoformat(),
                    'extracted_at':extracted_iso,
                    'usable_at':usable_iso,
                },expiry,key='news:'+key+':'+symbol,observed_at=usable_iso)
                if calibrator is not None and direction!=0.0:
                    try:
                        spot_px=self._resolve_spot_price(symbol,spot_cache)
                        if spot_px>0.0:
                            try:
                                calibrator.record_feed_item(
                                    ticker=symbol,
                                    source=source_domain,
                                    headline=row['title'][:240],
                                    sentiment_score=float(direction),
                                    spot_price=spot_px,
                                    published_at=row.get('published_at'),
                                    initial_confidence=min(0.95,max(0.20,eff_score)),
                                    baseline_quote_ts=usable_iso,
                                    baseline_receipt_ts=usable_iso,
                                    price_source='spot_cache',
                                )
                            except TypeError:
                                try:
                                    calibrator.record_feed_item(
                                        ticker=symbol,
                                        source=source_domain,
                                        headline=row['title'][:240],
                                        sentiment_score=float(direction),
                                        spot_price=spot_px,
                                        published_at=row.get('published_at'),
                                        initial_confidence=min(0.95,max(0.20,eff_score)),
                                        baseline_quote_ts=usable_iso,
                                        price_source='spot_cache',
                                    )
                                except TypeError:
                                    calibrator.record_feed_item(
                                        ticker=symbol,
                                        source=source_domain,
                                        headline=row['title'][:240],
                                        sentiment_score=float(direction),
                                        spot_price=spot_px,
                                        published_at=row.get('published_at'),
                                        initial_confidence=min(0.95,max(0.20,eff_score)),
                                    )
                    except Exception:
                        pass
        if calibrator is not None:
            _pit_quote_days = {}
            eval_now_dt = max(now_dt, datetime.now(timezone.utc))
            try:
                calibrator.retroactively_assess_outcomes(
                    horizon_hours=24,
                    quote_lookup_func=lambda s, ts, h: self._point_in_time_spot_detail(
                        s, ts, h, now_dt=eval_now_dt, spot_cache=spot_cache, pit_quote_days=_pit_quote_days
                    ),
                    now_utc_dt=eval_now_dt,
                )
            except TypeError:
                try:
                    calibrator.retroactively_assess_outcomes(
                        horizon_hours=24,
                        quote_lookup_func=lambda s, ts, h: self._point_in_time_spot_detail(
                            s, ts, h, now_dt=eval_now_dt, spot_cache=spot_cache, pit_quote_days=_pit_quote_days
                        ),
                    )
                except Exception:
                    pass
            except Exception:
                pass
            try:
                calibrator.calibrate_source_weights()
            except Exception:
                pass
            try:
                if hasattr(calibrator, 'sync_mirror'):
                    calibrator.sync_mirror()
            except Exception:
                pass
        # Preserve the legacy article knowledgebase for existing reports and tools.
        import sqlite3
        from contextlib import closing
        legacy=self.root/'database/trading_memory.db'
        if legacy.exists():
            with closing(sqlite3.connect(legacy,timeout=15)) as c,c:
                for row in rows:
                    key=hashlib.sha256((row['source']+row['title']+row['url']).encode()).hexdigest()
                    c.execute('INSERT OR IGNORE INTO articles (id,feed_name,category,title,description,link,pub_date,discovered_at) VALUES (?,?,?,?,?,?,?,?)',
                        (key,row['source'],'discovery_news',row['title'],row.get('body',''),row['url'],row['published_at'],row['received_at']))
        successful=sum(v['status'] in ('ok','fallback') for v in sources.values())
        hf_available=bool(hf_status) and all(isinstance(v,dict) and v.get('status') in ('ok','quota_conserved') for v in hf_status.values())
        hf_ok_or_aux_backoff=(not hf_status) or all(
            isinstance(v,dict) and v.get('status') in ('ok','quota_conserved','provider_backoff','auxiliary_backoff')
            for v in hf_status.values()
        )
        return self.health(status='healthy' if len(sources)>0 and successful==len(sources) and hf_ok_or_aux_backoff else 'partial',
            configured_feeds=len(feeds),source_responses=len(sources),successful_feeds=successful,
            fresh_feeds=sum(v.get('fresh_articles',0)>0 for v in sources.values()),
            headlinefeed_available=hf_available,headlinefeed_auxiliary_backoff=(not hf_available and hf_ok_or_aux_backoff),
            ticker_rss_symbols=rss_selected,new_articles=added,linked_events=linked,
            sources=sources,headlinefeed=hf_status,headlinefeed_remaining_budget=budget,
            sediment_calibrator_active=calibrator is not None,
            article_count=self._count())

    def _count(self):
        with self.store.connect() as c:return c.execute('SELECT COUNT(*) FROM articles').fetchone()[0]

