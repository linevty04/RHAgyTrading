"""One-time migration of observed bars and recent articles into discovery storage."""
import json
import sqlite3
from pathlib import Path
from contextlib import closing
from datetime import datetime,timezone,timedelta
from .discovery_store import DiscoveryStore
from .ledger import Ledger
from .types import utcnow


def seed(root):
    root=Path(root);store=DiscoveryStore(root/'database/discovery.db');ledger=Ledger(root/'database/control.db')
    already=bool(store.get('initial_seed_complete'))
    cfg=json.loads((root/'trading_control/config.json').read_text(encoding='utf-8-sig'))
    for symbol in set(cfg['symbols'])|set(ledger.get('account',{}).get('positions',{})):
        store.add_symbol(symbol,'configured_or_held')
    bars=0
    for path in ([] if already else sorted((root/'database/observed/bars').glob('*/*.jsonl'))):
        with open(path,encoding='utf-8') as f,store.transaction() as c:
            for line in f:
                row=json.loads(line)
                if row.get('source')!='robinhood' or row.get('synthetic'):continue
                c.execute(
                    'INSERT OR IGNORE INTO bars (symbol,as_of,close,volume,received_at,open,high,low) VALUES (?,?,?,?,?,?,?,?)',
                    (
                        row['symbol'],
                        row['as_of'],
                        row['close'],
                        row.get('volume',0),
                        row.get('received_at',utcnow()),
                        row.get('open', row['close']),
                        row.get('high', row['close']),
                        row.get('low', row['close']),
                    )
                );bars+=1
    articles=0
    legacy=root/'database/trading_memory.db'
    if legacy.exists() and not store.get('legacy_news_migrated'):
        from .news_worker import published_time,clean_text
        from urllib.parse import urlparse
        with closing(sqlite3.connect('file:'+legacy.as_posix()+'?mode=ro',uri=True,timeout=30.0)) as c:
            c.execute('PRAGMA busy_timeout=30000;')
            c.row_factory=sqlite3.Row
            rows=c.execute('SELECT * FROM articles ORDER BY discovered_at DESC LIMIT 20000').fetchall()
        for row in rows:
            published=published_time(row['pub_date']);received=published_time(row['discovered_at'])
            if not published or not received:continue
            _,new=store.add_article({'title':clean_text(row['title']),'body':clean_text(row['description']),
                'url':row['link'] or '', 'source':urlparse(row['link'] or '').hostname or row['feed_name'],
                'published_at':published,'received_at':received,'symbols':[]})
            articles+=int(new)
        store.set('legacy_news_migrated',{'at':utcnow(),'articles':articles})
    if not already:store.set('initial_seed_complete',{'at':utcnow(),'observed_bars':bars})
    return {'seeded_bars':bars,'seeded_legacy_articles':articles}


if __name__=='__main__':print(json.dumps(seed(Path(__file__).resolve().parents[1])))
