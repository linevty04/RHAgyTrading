import importlib.util
import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path

from trading_control.ledger import Ledger
from trading_control.shadow import ShadowBook
from trading_control.research import promotion_check, predict
from trading_control.locking import exclusive
from trading_control.types import age_seconds


class ForwardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ledger = Ledger(Path(self.tmp.name)/'control.db')
        self.cfg = json.loads((Path(__file__).parent/'fixtures.json').read_text())
        self.model = {'version':'unit-test-model', 'weights':[0.], 'intercept':2., 'mean':[0.], 'scale':[1.]}
        self.book = ShadowBook(self.ledger, self.cfg)

    def cycle(self, day, price=10., stale=False):
        now = datetime.fromisoformat(day+'T15:00:00+00:00')
        quote_at = now-timedelta(seconds=10) if stale else now
        q = {'bid':price, 'ask':price+0.02, 'observed_at':quote_at.isoformat(),
             'received_at':now.isoformat(), 'source':'robinhood', 'synthetic':False}
        return self.book.cycle(self.model, {'F':{'observed_at':(now-timedelta(days=1)).isoformat(),'features':[0.]}},
                               {'F':q}, {'open':True,'session':day}, 1000, now)

    def test_shadow_restart_no_duplicate_and_cash_constrained(self):
        self.cycle('2026-10-01')
        self.book=ShadowBook(Ledger(self.ledger.path),self.cfg)
        status=self.cycle('2026-10-01')
        self.assertEqual(status['open_paper_positions'],1)
        self.assertGreaterEqual(status['cash'],50)
        self.assertEqual(self.ledger.pending(),[])

    def test_shadow_exits_after_five_sessions_and_counts_costs(self):
        for day in ('01','02','05','06','07','08'):
            status=self.cycle('2026-10-'+day)
        self.assertEqual(status['completed_paper_trades'],1)
        self.assertLess(status['net_realized_paper_pnl'],0)
        self.cycle('2026-10-08')
        with self.ledger.connect() as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM events WHERE kind='paper_outcome'").fetchone()[0],1)

    def test_stale_quote_does_not_create_shadow_session(self):
        self.cycle('2026-10-01',stale=True)
        self.assertIsNone(self.ledger.get('shadow_book:unit-test-model'))

    def test_real_fills_deduplicate_across_reconciliation_and_restart(self):
        order={'id':'o1','state':'partially_filled','symbol':'F','executions':[{'id':'f1','quantity':'2','price':'10'}]}
        self.ledger.broker_order('equity',order)
        self.ledger=Ledger(self.ledger.path)
        self.ledger.broker_order('equity',order)
        order['executions'].append({'id':'f2','quantity':'1','price':'10.1'})
        self.ledger.broker_order('equity',order)
        with self.ledger.connect() as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM events WHERE kind='broker_fill'").fetchone()[0],2)

    def test_database_connections_are_closed(self):
        with self.ledger.connect() as c:
            c.execute('SELECT 1')
        with self.assertRaises(sqlite3.ProgrammingError):
            c.execute('SELECT 1')

    def test_lock_prevents_competing_worker(self):
        path=Path(self.tmp.name)/'lock'
        with exclusive(path):
            with self.assertRaises((OSError,RuntimeError)):
                with exclusive(path):
                    self.fail('Second worker entered')

    def test_nonfinite_promotion_outcomes_rejected(self):
        self.assertFalse(promotion_check({'out_of_sample_net_pnl':[float('nan')]*100})['eligible_for_pilot'])

    def test_nonfinite_inference_rejected(self):
        with self.assertRaises(ValueError):
            predict(self.model,[float('nan')])

    def test_broker_nanosecond_timestamp_is_accepted(self):
        now=datetime.fromisoformat('2026-10-09T15:43:01+00:00')
        self.assertAlmostEqual(age_seconds('2026-10-09T15:43:00.91175923Z',now),0.088241,places=6)

    def test_fill_without_ref_id_reconciles_known_broker_id(self):
        from trading_control.types import OrderIntent,RiskDecision
        i=OrderIntent('ref','acct','option','F','buy',1,1,'open','test')
        self.ledger.reserve(i,RiskDecision(True,'test',100,100))
        self.ledger.update_intent('ref','confirmed','broker-id')
        self.ledger.broker_order('option',{'id':'broker-id','state':'filled'})
        self.assertEqual(self.ledger.intent('ref')['cash'],0)
        self.assertEqual(self.ledger.intent('ref')['state'],'filled')


@unittest.skipUnless(importlib.util.find_spec('exchange_calendars'), 'Calendar dependency verified in dedicated Windows runtime')
class CalendarTests(unittest.TestCase):
    def check(self,iso):
        from trading_control.calendar import market_session
        return market_session(datetime.fromisoformat(iso))

    def test_thanksgiving_closed(self):
        self.assertFalse(self.check('2026-11-26T16:00:00+00:00')['open'])

    def test_early_close(self):
        session=self.check('2026-11-27T17:59:00+00:00')
        self.assertTrue(session['open'])
        self.assertEqual(session['close'],'2026-11-27T18:00:00+00:00')
        self.assertFalse(self.check('2026-11-27T18:01:00+00:00')['open'])

    def test_daylight_saving_open_changes_in_utc(self):
        self.assertFalse(self.check('2026-03-06T13:45:00+00:00')['open'])
        self.assertTrue(self.check('2026-03-09T13:45:00+00:00')['open'])


if __name__=='__main__':unittest.main()
