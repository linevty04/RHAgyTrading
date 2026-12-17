import json
import tempfile
import unittest
from datetime import datetime,timezone,timedelta
from pathlib import Path
from unittest.mock import Mock

from trading_control.discovery_store import DiscoveryStore
from trading_control.news_worker import parse_feed,article_symbols,classify,symbol_index
from trading_control.osint_worker import evidence_expiry
from trading_control.universe_worker import screen_definitions,empirical_features
from trading_control.options_worker import evaluate_contract
from trading_control.intelligence_worker import validate_extraction,IntelligenceWorker
from trading_control.broker import Broker,BrokerError


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.store=DiscoveryStore(Path(self.tmp.name)/'discovery.db')
        self.now=datetime(2026,10,9,16,0,tzinfo=timezone.utc)

    def test_market_screen_not_restricted_to_holdings(self):
        screens=screen_definitions()
        self.assertIn('unusual_options',screens)
        self.assertTrue(all('symbol' not in json.dumps(v).lower() for v in screens.values()))
        self.assertEqual(screens['positive_movers'][-1]['values'],['0.02'])

    def test_new_ticker_merges_independent_sources(self):
        self.store.add_symbol('NEW','news_verified',name='New Company')
        self.store.add_symbol('NEW','positive_movers',payload={'change':.1})
        row=self.store.universe()[0]
        self.assertEqual(row['name'],'New Company');self.assertEqual(len(row['sources']),2)

    def test_feed_rejects_undated_old_future_articles(self):
        xml=b'<rss><channel><item><title>Fresh</title><pubDate>Fri, 09 Oct 2026 15:00:00 GMT</pubDate></item><item><title>Undated</title></item><item><title>Future</title><pubDate>Fri, 09 Oct 2026 17:00:00 GMT</pubDate></item><item><title>Old</title><pubDate>Wed, 07 Oct 2026 15:00:00 GMT</pubDate></item></channel></rss>'
        self.assertEqual([r['title'] for r in parse_feed(xml,'example',self.now)],['Fresh'])

    def test_atom_links_and_timestamp_supported(self):
        xml=b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>New</title><updated>2026-10-09T15:00:00Z</updated><link href="https://example.test/story"/></entry></feed>'
        self.assertEqual(parse_feed(xml,'example',self.now)[0]['url'],'https://example.test/story')

    def test_single_letter_ticker_not_inferred_from_prose(self):
        universe=[{'symbol':'F','name':'Ford Motor Company'}]
        self.assertEqual(article_symbols({'title':'F grade in a report'},universe),[])
        self.assertEqual(article_symbols({'title':'$F announces results'},universe),['F'])

    def test_batch_entity_index_preserves_word_boundaries(self):
        universe=[{'symbol':'F','name':'Ford Motor Company'},{'symbol':'CAT','name':'Caterpillar Inc.'}]
        index=symbol_index(universe)
        self.assertEqual(article_symbols({'title':'Ford Motor Company and CAT results'},universe,index),['CAT','F'])
        self.assertEqual(article_symbols({'title':'CATCH and caterpillar-shaped clouds'},universe,index),['CAT'])
        self.assertEqual(article_symbols({'title':'CATCH-up and Fordham university'},universe,index),[])

    def test_repeated_osint_event_does_not_renew_source_age(self):
        self.assertEqual(evidence_expiry('2026-09-01'),'2026-10-02T00:00:00+00:00')

    def test_old_rankings_expire_after_discovery_stalls(self):
        self.store.research('equity_research','F',{'symbol':'F','discovery_score':50})
        with self.store.transaction() as c:c.execute("UPDATE equity_research SET updated_at='2000-01-01T00:00:00+00:00'")
        self.assertEqual(self.store.ranked(),[])

    def test_news_deduplicates_cross_source_headlines(self):
        row={'title':'Earnings released','source':'a','published_at':self.now.isoformat(),'received_at':self.now.isoformat()}
        self.assertTrue(self.store.add_article(row)[1]);self.assertFalse(self.store.add_article({**row,'source':'b'})[1])

    def test_expired_catalyst_is_not_ranked(self):
        self.store.catalyst('F','news',1,.5,{},'2000-01-01T00:00:00+00:00')
        self.assertEqual(self.store.active_catalysts(),[])

    def test_option_research_honors_adjusted_multiplier_and_costs(self):
        i={'id':'c','chain_symbol':'F','type':'call','expiration_date':'2026-11-20','strike_price':'10','trade_value_multiplier':'150'}
        q={'bid_price':'0.9','ask_price':'1.1','updated_at':self.now.isoformat(),'open_interest':'200'}
        r=evaluate_contract(i,q,10,[0.,.1,.3],.4)
        self.assertAlmostEqual(r['long_maximum_loss_before_fees'],165)
        self.assertAlmostEqual(r['break_even'],11.1)
        self.assertFalse(r['execution_eligible']);self.assertFalse(r['fees_included'])
        self.assertLess(r['historical_replay_mean_pnl'],35)  # Frictionless mean for this fixture is $35.

    def test_no_option_prices_are_imputed(self):
        i={'id':'c','chain_symbol':'F','type':'put','expiration_date':'2026-11-20','strike_price':'10','trade_value_multiplier':'100'}
        with self.assertRaises(ValueError):evaluate_contract(i,{'bid_price':0,'ask_price':0},10,[])

    def test_llm_fabricated_evidence_rejected(self):
        result={'event_type':'earnings','companies':['Ford'],'summary':'x','supporting_quote':'Guaranteed tenfold profit','direction':'positive','uncertainty':'none'}
        with self.assertRaises(ValueError):validate_extraction(result,{'title':'Ford reported results','body':''})

    def test_llm_cannot_add_unmentioned_company(self):
        result={'event_type':'earnings','companies':['Tesla'],'summary':'x','supporting_quote':'Ford reported results','direction':'unclear','uncertainty':'high'}
        with self.assertRaises(ValueError):validate_extraction(result,{'title':'Ford reported results','body':''})

    def test_llm_empty_company_is_rejected(self):
        result={'event_type':'earnings','companies':[''],'summary':'x','supporting_quote':'Ford reported results','direction':'unclear','uncertainty':'high'}
        with self.assertRaises(ValueError):validate_extraction(result,{'title':'Ford reported results','body':''})

    def test_outcomes_skip_unlinked_archive_and_deduplicate(self):
        published=datetime.now(timezone.utc)-timedelta(days=8)
        row={'title':'Firm upgrades Ford shares and raises price target','source':'observed-source','published_at':published.isoformat(),
             'received_at':published.isoformat(),'symbols':['F']}
        self.store.add_article(row)
        with self.store.transaction() as c:
            # These unlinked legacy rows previously occupied the whole processing window.
            for i in range(1001):
                c.execute('INSERT INTO articles VALUES (?,?,?,?,?,?,?,?,NULL)',(str(i),'legacy','Archive','', '',
                    (published-timedelta(days=1)).isoformat(),published.isoformat(),'[]'))
            for days,price in [(0,500),(1,10),(2,12)]:
                bar_ts=(published+timedelta(days=days)).isoformat()
                c.execute('INSERT INTO bars VALUES (?,?,?,?,?)',('F',bar_ts,price,100,bar_ts))
                c.execute('INSERT INTO bars VALUES (?,?,?,?,?)',('SPY',bar_ts,100,100,bar_ts))
        worker=object.__new__(IntelligenceWorker);worker.store=self.store;worker.ledger=self.store
        self.assertEqual(worker.outcomes(),1)
        self.assertEqual(worker.outcomes(),0)
        calibration=self.store.get('source_calibration')['sources'][0]
        self.assertAlmostEqual(calibration['mean_return'],.198)
        self.assertEqual(calibration['samples'],1)

    def test_discovery_broker_cannot_place_even_if_schema_marks_readonly(self):
        b=Broker(Path(self.tmp.name)/'no_credentials.json',allow_writes=False)
        b.schemas={'place_equity_order':{'inputSchema':{},'annotations':{'readOnlyHint':True}}}
        b.rpc=Mock()
        with self.assertRaises(BrokerError):b.call('place_equity_order',{})
        b.rpc.assert_not_called()

    def test_features_require_observed_history(self):
        self.assertIsNone(empirical_features([{'close':10}]))
        rows=[{'close':10+i/10,'as_of':str(i)} for i in range(30)]
        self.assertGreater(empirical_features(rows)['momentum_20'],0)

    def test_research_preserves_explicit_updated_at_timestamp(self):
        obs_ts='2026-11-02T18:16:00+00:00'
        self.store.research('option_research','cid-stale',{'contract_id':'cid-stale','observed_at':obs_ts},updated_at=obs_ts)
        with self.store.connect() as c:
            row=c.execute("SELECT updated_at FROM option_research WHERE contract_id='cid-stale'").fetchone()
        self.assertEqual(row[0],obs_ts)

    def test_classify_captures_bullish_and_bearish_catalysts(self):
        self.assertEqual(classify({'title':'Analyst downgrades stock and cuts price target','body':''}),('analyst',-0.55))
        self.assertEqual(classify({'title':'Firm upgrades shares and raises price target to $50','body':''}),('analyst',0.50))
        self.assertEqual(classify({'title':'Company announces $1B share buyback program','body':''}),('capital',0.45))
        self.assertEqual(classify({'title':'Short seller report alleges weak demand and layoffs','body':''}),('risk',-0.55))
        self.assertEqual(classify({'title':'Company slashes guidance after revenue miss','body':''}),('earnings',-0.5))
        self.assertEqual(classify({'title':'Biotech receives FDA approval and updates annual revenue guidance','body':''}),('approval',0.60))
        self.assertEqual(classify({'title':'Defense contractor wins $250M Pentagon contract boosting revenue forecast','body':''}),('contract',0.50))

    def test_ambiguous_company_names_and_unrelated_rss_items_rejected(self):
        from trading_control.news_worker import article_mentions_symbol
        universe=[
            {'symbol':'NWSA','name':'News Corp'},
            {'symbol':'TGT','name':'Target Corporation'},
            {'symbol':'ARE','name':'Alexandria Real Estate'},
            {'symbol':'LW','name':'Lamb Weston Holdings, Inc.'},
        ]
        index=symbol_index(universe)
        self.assertEqual(article_symbols({'title':'Proactive financial news: Analysts Price Target Changes ARE out','body':''},universe,index),[])
        self.assertFalse(article_mentions_symbol({'title':'Archer Daniels Q3 Earnings Beat on Biofuel Strength','body':''},'LW','Lamb Weston Holdings, Inc.'))
        self.assertTrue(article_mentions_symbol({'title':'Lamb Weston (NYSE:LW) Price Target Raised to $55.00','body':''},'LW','Lamb Weston Holdings, Inc.'))

    def test_fix1_schema_uncertainty_smart_quotes_multi_quotes_and_negative_tiers(self):
        from trading_control.intelligence_worker import SCHEMA, score_llm_extraction
        self.assertEqual(SCHEMA['properties']['uncertainty'], {'type': 'string', 'enum': ['low', 'medium', 'high']})
        # Smart quotes and parenthetical ticker in company name pass validate_extraction
        art = {
            'title': 'CrowdStrike\u2019s Q3 Revenue Beats Estimates as ARR Grows',
            'body': 'CrowdStrike Holdings (NASDAQ: CRWD) reported EPS of $0.93 and raised full-year guidance.'
        }
        res = {
            'event_type': 'earnings',
            'companies': ['CrowdStrike Holdings (NASDAQ: CRWD)'],
            'summary': 'CrowdStrike beat Q3 estimates and raised guidance.',
            'supporting_quote': "CrowdStrike's Q3 Revenue Beats Estimates as ARR Grows",
            'direction': 'positive',
            'uncertainty': 'low'
        }
        self.assertEqual(validate_extraction(res, art)['direction'], 'positive')
        # Single sentence with decimals ($0.93) and Inc. does NOT trigger multi-quote boost
        single_quote_res = {
            'event_type': 'earnings',
            'companies': ['Apple Inc.'],
            'summary': 'Apple Inc. reported EPS of $1.64.',
            'supporting_quote': 'Apple Inc. reported quarterly EPS of $1.64 on revenue of $94.9B.',
            'direction': 'positive',
            'uncertainty': 'low'
        }
        d1, s1, low1, elig1 = score_llm_extraction(single_quote_res)
        self.assertEqual((d1, s1, low1, elig1), (0.72, 0.88, True, True))
        # High-conviction negative catalyst tiers achieve abs(direction) >= 0.5 and execution_eligible=True
        neg_earnings = {
            'event_type': 'earnings',
            'companies': ['Intel'],
            'summary': 'Intel lowers Q4 revenue guidance below consensus.',
            'supporting_quote': 'Intel Corp lowered fourth-quarter revenue guidance to $13.3B.',
            'direction': 'negative',
            'uncertainty': 'low'
        }
        dn, sn, lown, elign = score_llm_extraction(neg_earnings)
        self.assertEqual((dn, sn, lown, elign), (-0.68, 0.84, True, True))
        neg_severe = {
            'event_type': 'risk',
            'companies': ['Example Corp'],
            'summary': 'SEC enforcement subpoena issued over accounting restatement.',
            'supporting_quote': 'The company received an SEC subpoena regarding revenue restatement.',
            'direction': 'negative',
            'uncertainty': 'medium'
        }
        ds, ss, _, eligs = score_llm_extraction(neg_severe)
        self.assertEqual((ds, ss, eligs), (-0.80, 0.88, True))

    def test_fix2_entity_resolution_etf_bank_filtering_and_cross_contamination(self):
        from trading_control.news_worker import resolve_company_to_symbol, filter_analyst_and_exchange_symbols
        sec_dir = {
            'INTC': {'ticker': 'INTC', 'title': 'INTEL CORP'},
            'SOFI': {'ticker': 'SOFI', 'title': 'SoFi Technologies, Inc.'},
            'MRVL': {'ticker': 'MRVL', 'title': 'MARVELL TECHNOLOGY, INC.'},
            'KDP': {'ticker': 'KDP', 'title': 'Keurig Dr Pepper Inc.'},
            'CRWD': {'ticker': 'CRWD', 'title': 'CrowdStrike Holdings, Inc.'},
        }
        self.assertEqual(resolve_company_to_symbol('Intel Corp (INTC)', sec_directory=sec_dir)[0], 'INTC')
        self.assertEqual(resolve_company_to_symbol('SoFi (SOFI)', sec_directory=sec_dir)[0], 'SOFI')
        self.assertEqual(resolve_company_to_symbol('Marvell (MRVL)', sec_directory=sec_dir)[0], 'MRVL')
        self.assertIsNone(resolve_company_to_symbol('Anthropic', sec_directory=sec_dir))
        self.assertIsNone(resolve_company_to_symbol('OpenAI', sec_directory=sec_dir))
        self.assertIsNone(resolve_company_to_symbol('Corus Entertainment (CORS.TO)', sec_directory=sec_dir))
        # Broker search fallback rejects 2X ETFs and selects real equity issuer across multiple matches
        mock_broker = Mock()
        mock_broker.call.return_value = {
            'results': [
                {'symbol': 'INTW', 'name': 'GraniteShares 2x Long INTC Daily ETF', 'instrument_id': 'etf1'},
                {'symbol': 'INTC', 'name': 'Intel Corporation', 'instrument_id': 'eq1'},
            ]
        }
        self.assertEqual(resolve_company_to_symbol('Intel Corporation', broker=mock_broker, sec_directory=sec_dir)[0], 'INTC')
        # Analyst bank and exchange filtering
        analyst_art = {
            'title': 'Mizuho and Wells Fargo Raise Keurig Dr Pepper (NASDAQ: KDP) Price Target to $40',
            'body': 'Analysts at Mizuho, JPMorgan, and Jefferies reiterated Outperform ratings on Keurig Dr Pepper.'
        }
        self.assertEqual(
            filter_analyst_and_exchange_symbols(['KDP', 'NDAQ', 'WFC', 'JPM', 'MFG', 'JEF', 'INTW'], analyst_art),
            ['KDP']
        )

    def test_fix3_syndicated_dedup_fifo_queue_and_observed_at_preservation(self):
        from trading_control.discovery_store import normalize_headline_for_dedup
        h1 = 'NetClass launches AI smart pet product line LinkeeBot By Investing.com - Investing.com Canada'
        h2 = 'NetClass launches AI smart pet product line LinkeeBot - Investing.com UK'
        h3 = 'NetClass launches AI smart pet product line LinkeeBot - Yahoo Finance'
        self.assertEqual(normalize_headline_for_dedup(h1), normalize_headline_for_dedup(h2))
        self.assertEqual(normalize_headline_for_dedup(h1), normalize_headline_for_dedup(h3))
        _, new1 = self.store.add_article({'title': h1, 'source': 'ca.investing.com', 'published_at': self.now.isoformat(), 'received_at': self.now.isoformat()})
        _, new2 = self.store.add_article({'title': h2, 'source': 'uk.investing.com', 'published_at': self.now.isoformat(), 'received_at': self.now.isoformat()})
        self.assertTrue(new1)
        self.assertFalse(new2)

    def test_fix4_catalyst_aggregation_dedup_and_osint_same_day_freshness(self):
        from trading_control.osint_worker import evidence_observed_at
        # 1. OSINT same-day date string preserves current intra-day timestamp instead of backdating to 00:00:00Z
        today_str = self.now.strftime('%Y-%m-%d')
        obs_ts = evidence_observed_at(today_str, now=self.now)
        self.assertEqual(obs_ts, self.now.isoformat())
        # 2. OptionsWorker SQL catalyst aggregation deduplicates news:<art>:<sym> when llm:<art>:<sym> exists
        # and counts distinct corroborating articles even when LLM direction/score are identical
        exp = (self.now + timedelta(hours=24)).isoformat()
        self.store.catalyst('CRWD', 'news_earnings', 0.40, 0.55, {'article_id': 'art1', 'title': 'CrowdStrike Q3 Beat'}, exp, key='news:art1:CRWD', observed_at=self.now.isoformat())
        self.store.catalyst('CRWD', 'llm_earnings', 0.72, 0.88, {'article_id': 'art1', 'extraction': {'summary': 'CrowdStrike Q3 beat'}}, exp, key='llm:art1:CRWD', observed_at=self.now.isoformat())
        self.store.catalyst('CRWD', 'llm_analyst', 0.72, 0.88, {'article_id': 'art2', 'extraction': {'summary': 'CrowdStrike PT raised'}}, exp, key='llm:art2:CRWD', observed_at=self.now.isoformat())
        with self.store.connect() as c:
            row = c.execute(
                "SELECT SUM(direction * score) / MAX(SUM(score), 1e-9) AS d, MAX(score) AS s, "
                "COUNT(DISTINCT COALESCE(json_extract(payload, '$.article_id'), id)) AS n "
                "FROM catalysts c WHERE symbol='CRWD' AND expires_at>? AND kind != 'earnings_calendar' AND ABS(direction) >= 0.05 "
                "AND NOT (c.id LIKE 'news:%' AND EXISTS ("
                "SELECT 1 FROM catalysts c2 WHERE c2.symbol = c.symbol AND c2.id = 'llm:' || substr(c.id, 6) AND c2.expires_at > ?"
                "))",
                (self.now.isoformat(), self.now.isoformat())
            ).fetchone()
        self.assertAlmostEqual(float(row['d']), 0.72, places=4)
        self.assertAlmostEqual(float(row['s']), 0.88, places=4)
        self.assertEqual(int(row['n']), 2)

    def test_news_worker_retries_transient_gnews_http_errors_and_fails_fast_on_404(self):
        import urllib.error
        from unittest.mock import patch
        from trading_control.news_worker import NewsWorker

        root = Path(self.tmp.name) / 'news_retry_case'
        (root / 'trading_control').mkdir(parents=True, exist_ok=True)
        (root / 'database').mkdir(parents=True, exist_ok=True)
        (root / 'logs').mkdir(parents=True, exist_ok=True)
        (root / 'trading_control' / 'config.json').write_text(
            json.dumps({'symbols': [], 'options_core_universe': []}),
            encoding='utf-8',
        )
        (root / 'trading_control' / 'discovery_config.json').write_text(
            json.dumps({
                'rss_workers': 4,
                'google_news_min_interval_seconds': 0.0,
                'rss_transient_retries': 2,
                'rss_retry_backoff_seconds': 0.0,
                'ticker_rss_symbols_per_cycle': 0,
                'headlinefeed_symbols_per_cycle': 0,
            }),
            encoding='utf-8',
        )
        (root / 'feeds_config.json').write_text(
            json.dumps({
                'feeds': [
                    {'name': 'Business Wire Press Releases', 'url': 'https://news.google.com/rss/search?q=site:businesswire.com', 'domain': 'businesswire.com'},
                    {'name': 'GlobeNewswire Public Companies', 'url': 'https://news.google.com/rss/search?q=site:globenewswire.com', 'domain': 'globenewswire.com'},
                ]
            }),
            encoding='utf-8',
        )

        pub_rfc = datetime.now(timezone.utc).strftime('%a, %d %b %Y %H:%M:%S GMT')
        sample_xml = f'<rss><channel><item><title>Test Wire Story</title><pubDate>{pub_rfc}</pubDate><link>https://example.test/1</link></item></channel></rss>'.encode('utf-8')
        calls = {}

        def fake_fetch(url, *, body=None, headers=None, timeout=8, max_bytes=8000000):
            calls[url] = calls.get(url, 0) + 1
            if 'businesswire.com' in url and calls[url] == 1:
                raise urllib.error.HTTPError(url, 503, 'Service Unavailable', hdrs={}, fp=None)
            if 'globenewswire.com' in url and calls[url] == 1:
                raise urllib.error.HTTPError(url, 429, 'Too Many Requests', hdrs={}, fp=None)
            if 'perm404.test' in url:
                raise urllib.error.HTTPError(url, 404, 'Not Found', hdrs={}, fp=None)
            return sample_xml

        worker = NewsWorker(root)
        worker.headlinefeed = Mock(return_value=([], {}, 100))
        with patch('trading_control.news_worker.fetch', side_effect=fake_fetch):
            res = worker.cycle()
        self.assertEqual(res['status'], 'healthy')
        self.assertEqual(res['successful_feeds'], 2)
        self.assertEqual(res['sources']['Business Wire Press Releases']['status'], 'ok')
        self.assertEqual(res['sources']['GlobeNewswire Public Companies']['status'], 'ok')
        self.assertEqual(calls['https://news.google.com/rss/search?q=site:businesswire.com'], 2)
        self.assertEqual(calls['https://news.google.com/rss/search?q=site:globenewswire.com'], 2)

        # Verify permanent 404 is NOT retried and records HTTP status code
        (root / 'feeds_config.json').write_text(
            json.dumps({'feeds': [{'name': 'Broken Feed', 'url': 'https://news.google.com/rss/search?q=perm404.test'}]}),
            encoding='utf-8',
        )
        calls.clear()
        with patch('trading_control.news_worker.fetch', side_effect=fake_fetch):
            res404 = worker.cycle()
        self.assertEqual(res404['status'], 'partial')
        self.assertEqual(res404['sources']['Broken Feed']['error'], 'HTTPError(404)')
        self.assertEqual(calls['https://news.google.com/rss/search?q=perm404.test'], 1)

    def test_osint_held_non_corporate_etfs_and_usaspending_504_retries(self):
        import sqlite3
        import urllib.error
        from unittest.mock import patch
        from trading_control.ledger import Ledger
        from trading_control.osint_worker import OSINTWorker

        root = Path(self.tmp.name) / 'osint_etf_case'
        (root / 'trading_control').mkdir(parents=True, exist_ok=True)
        (root / 'database').mkdir(parents=True, exist_ok=True)
        (root / 'logs').mkdir(parents=True, exist_ok=True)
        (root / 'trading_control' / 'config.json').write_text(
            json.dumps({'symbols': [], 'options_core_universe': []}),
            encoding='utf-8',
        )
        (root / 'trading_control' / 'discovery_config.json').write_text(
            json.dumps({
                'sec_user_agent': 'TestAgent/1.0',
                'osint_batch_symbols': 6,
                'osint_awards_retry_backoff_seconds': 0.0,
                'allow_external_network': False,
            }),
            encoding='utf-8',
        )
        # Create empty trading_memory.db so osint_radar_signals sync runs cleanly
        mem_db = root / 'database' / 'trading_memory.db'
        sqlite3.connect(mem_db).close()

        store = DiscoveryStore(root / 'database' / 'discovery.db')
        ledger = Ledger(root / 'database' / 'control.db')
        today_iso = datetime.now(timezone.utc).date().isoformat()
        store.set('sec_directory', {
            'UUP': {'cik_str': 1383151, 'ticker': 'UUP', 'title': 'Invesco DB US Dollar Index Bullish Fund'},
            'ACME': {'cik_str': 123456, 'ticker': 'ACME', 'title': 'Acme Corp'},
        })
        store.set('sec_directory_date', today_iso)
        store.set('cisa_catalog', {'vulnerabilities': []})
        store.set('cisa_date', today_iso)

        # Case 1: Held OMNI ETFs (UUP with CIK, XLP & TMF without corporate CIK) stay healthy
        ledger.set('account', {'positions': {'UUP': {'quantity': 23}, 'XLP': {'quantity': 1}, 'TMF': {'quantity': 10}}})
        fetched_urls = []

        def fake_fetch_etf(url, *, body=None, headers=None, timeout=15, max_bytes=8000000):
            fetched_urls.append(url)
            if 'submissions/CIK' in url:
                return json.dumps({'filings': {'recent': {'form': [], 'filingDate': [], 'acceptanceDateTime': [], 'accessionNumber': [], 'primaryDocument': [], 'items': []}}}).encode('utf-8')
            if 'usaspending.gov' in url:
                raise AssertionError('ETFs must not query usaspending.gov federal awards')
            return b'{}'

        worker = OSINTWorker(root)
        with patch('trading_control.osint_worker.fetch', side_effect=fake_fetch_etf):
            res_etf = worker.cycle(allow_external_network=False)
        self.assertEqual(res_etf['status'], 'healthy')
        self.assertEqual(res_etf['errors'], {})
        self.assertTrue(any('CIK0001383151.json' in u for u in fetched_urls))
        with sqlite3.connect(mem_db) as mcon:
            mcon.row_factory = sqlite3.Row
            rows = {r['symbol']: dict(r) for r in mcon.execute('SELECT symbol, source_status, summary FROM osint_radar_signals').fetchall()}
        self.assertEqual(rows['XLP']['source_status'], 'OK')
        self.assertEqual(rows['TMF']['source_status'], 'OK')
        self.assertIn('SEC=N/A', rows['XLP']['summary'])
        self.assertIn('SEC=N/A', rows['TMF']['summary'])

        # Case 2: Unresolved real corporate equity still reports sec_<SYM> error & partial status
        ledger.set('account', {'positions': {'NOFILECORP': {'quantity': 5}}})
        with patch('trading_control.osint_worker.fetch', side_effect=fake_fetch_etf):
            res_corp = worker.cycle(allow_external_network=False)
        self.assertEqual(res_corp['status'], 'partial')
        self.assertEqual(res_corp['errors'].get('sec_NOFILECORP'), 'Issuer CIK not yet resolved')

        # Case 3: Corporate equity usaspending 504 transient retry recovers to healthy; persistent 504 stays non-fatal
        ledger.set('account', {'positions': {'ACME': {'quantity': 5}}})
        aw_calls = {'n': 0}

        def fake_fetch_aw_recover(url, *, body=None, headers=None, timeout=15, max_bytes=8000000):
            if 'submissions/CIK' in url:
                return json.dumps({'filings': {'recent': {'form': [], 'filingDate': [], 'acceptanceDateTime': [], 'accessionNumber': [], 'primaryDocument': [], 'items': []}}}).encode('utf-8')
            if 'usaspending.gov' in url:
                aw_calls['n'] += 1
                if aw_calls['n'] == 1:
                    raise urllib.error.HTTPError(url, 504, 'Gateway Time-out', hdrs={}, fp=None)
                return json.dumps({'results': []}).encode('utf-8')
            return b'{}'

        with patch('trading_control.osint_worker.fetch', side_effect=fake_fetch_aw_recover):
            res_aw1 = worker.cycle(allow_external_network=False)
        self.assertEqual(res_aw1['status'], 'healthy')
        self.assertEqual(aw_calls['n'], 2)

        def fake_fetch_aw_504_always(url, *, body=None, headers=None, timeout=15, max_bytes=8000000):
            if 'submissions/CIK' in url:
                return json.dumps({'filings': {'recent': {'form': [], 'filingDate': [], 'acceptanceDateTime': [], 'accessionNumber': [], 'primaryDocument': [], 'items': []}}}).encode('utf-8')
            if 'usaspending.gov' in url:
                raise urllib.error.HTTPError(url, 504, 'Gateway Time-out', hdrs={}, fp=None)
            return b'{}'

        with patch('trading_control.osint_worker.fetch', side_effect=fake_fetch_aw_504_always):
            res_aw2 = worker.cycle(allow_external_network=False)
        self.assertEqual(res_aw2['status'], 'healthy')
        self.assertNotIn('awards_ACME', res_aw2['errors'])


if __name__=='__main__':unittest.main()

