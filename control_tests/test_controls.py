import json
import tempfile
import unittest
from pathlib import Path
from datetime import datetime, timezone, timedelta
from dataclasses import replace

from trading_control.types import OrderIntent, utcnow
from trading_control.discovery_store import DiscoveryStore
from trading_control.ledger import Ledger
from trading_control.risk import RiskManager, validate_quote
from trading_control.execution import ExecutionService
from trading_control.broker import decode_response, BrokerError, UnknownSubmission
from trading_control.research import promotion_check, chronological_folds, news_event, DataStore


class FakeBroker:
    def __init__(self, failure=None, review=None):
        self.calls=[]
        self.failure=failure
        self.review={'order_checks':{}} if review is None else review
    def call(self,name,args):
        self.calls.append((name,args))
        if name.startswith('review'):
            return self.review
        if self.failure:
            raise self.failure
        return {'order':{'id':'broker-1','ref_id':args['ref_id'],'state':'confirmed',
                         'quantity':args['quantity'],'cumulative_quantity':'0','average_price':None}}


class RiskAndExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        DiscoveryStore(Path(self.tmp.name)/'discovery.db').set('news_health',{'status':'healthy','observed_at':utcnow()})
        self.ledger=Ledger(Path(self.tmp.name)/'ledger.db')
        self.cfg=json.loads((Path(__file__).parent/'fixtures.json').read_text())
        self.cfg['mode']='live'
        self.ledger.register_model('tested','pilot',{'walk_forward_mean':0.03,'walk_forward_signals':50})
        now=datetime.now(timezone.utc)
        self.q={'symbol':'F','bid':9.99,'ask':10.,'observed_at':now.isoformat(),
                'received_at':now.isoformat(),'source':'robinhood','synthetic':False}
        self.intent=OrderIntent('ref-1',self.cfg['account_number'],'equity','F','buy',5,10,'open',
            'momentum','tested',planned_loss=5,expected_net_profit=2,stop_price=9,
            expires_at=(now+timedelta(minutes=5)).isoformat(),quote=self.q)
        self.account={'complete':True,'observed_at':now.isoformat(),'equity':1000,'buying_power':500,
                      'positions':{},'orders':[],'planned_risk':0,'option_level':'option_level_2'}
        self.risk=RiskManager(self.cfg,self.ledger)
    def test_valid_pilot(self):
        self.assertTrue(self.risk.evaluate(self.intent,self.account).allowed)
    def test_untrained_model_blocked(self):
        self.assertFalse(self.risk.evaluate(replace(self.intent,model_version='random'),self.account).allowed)
    def test_legacy_model_blocked(self):
        self.assertFalse(self.risk.evaluate(replace(self.intent,strategy_id='legacy-fast'),self.account).allowed)
    def test_synthetic_quote_blocked(self):
        self.assertFalse(self.risk.evaluate(replace(self.intent,quote={**self.q,'synthetic':True}),self.account).allowed)
    def test_stale_quote_blocked(self):
        q={**self.q,'observed_at':(datetime.now(timezone.utc)-timedelta(seconds=10)).isoformat()}
        self.assertFalse(self.risk.evaluate(replace(self.intent,quote=q),self.account).allowed)
    def test_future_quote_blocked(self):
        q={**self.q,'observed_at':(datetime.now(timezone.utc)+timedelta(seconds=10)).isoformat()}
        self.assertFalse(self.risk.evaluate(replace(self.intent,quote=q),self.account).allowed)
    def test_zero_bp_not_replaced_with_cash(self):
        self.assertFalse(self.risk.evaluate(self.intent,{**self.account,'buying_power':0,'cash':1000}).allowed)
    def test_missing_balance_blocks(self):
        a=dict(self.account);del a['buying_power']
        self.assertFalse(self.risk.evaluate(self.intent,a).allowed)
    def test_reserve_enforced(self):
        self.assertFalse(self.risk.evaluate(self.intent,{**self.account,'buying_power':99}).allowed)
    def test_unknown_aggregate_risk_blocks(self):
        a=dict(self.account);del a['planned_risk']
        self.assertFalse(self.risk.evaluate(self.intent,a).allowed)
    def test_planned_loss_not_trusted(self):
        self.assertFalse(self.risk.evaluate(replace(self.intent,quantity=20,planned_loss=0.01),self.account).allowed)
    def test_halt_blocks_new_exposure(self):
        self.ledger.set('halt',{'reason':'daily loss'})
        self.assertFalse(self.risk.evaluate(self.intent,self.account).allowed)
    def test_close_allowed_during_risk_halt(self):
        self.ledger.set('halt',{'reason':'daily loss'})
        a={**self.account,'positions':{'F':{'quantity':5}}}
        close=replace(self.intent,side='sell',effect='close')
        self.assertTrue(self.risk.evaluate(close,a).allowed)
    def test_no_oversell_with_pending_order(self):
        a={**self.account,'positions':{'F':{'quantity':5}},'orders':[
            {'symbol':'F','side':'sell','quantity':4,'cumulative_quantity':0,'state':'confirmed'}]}
        self.assertFalse(self.risk.evaluate(replace(self.intent,side='sell',effect='close'),a).allowed)
    def test_covered_shares_reserved(self):
        a={**self.account,'positions':{'F':{'quantity':105}},'covered_shares':{'F':100}}
        self.assertFalse(self.risk.evaluate(replace(self.intent,quantity=6,side='sell',effect='close'),a).allowed)
    def test_order_ref_idempotent(self):
        broker=FakeBroker();svc=ExecutionService(self.cfg,self.ledger,broker)
        first=svc.submit(self.intent,self.account)
        second=svc.submit(self.intent,self.account)
        self.assertEqual(first['state'],'confirmed')
        self.assertTrue(second['duplicate'])
        self.assertEqual(sum(n.startswith('place') for n,a in broker.calls),1)
    def test_timeout_retains_reservation(self):
        svc=ExecutionService(self.cfg,self.ledger,FakeBroker(UnknownSubmission('timeout')))
        with self.assertRaises(UnknownSubmission):svc.submit(self.intent,self.account)
        row=self.ledger.intent('ref-1')
        self.assertEqual(row['state'],'unknown')
        self.assertEqual(row['cash'],50)
        self.assertFalse(self.risk.evaluate(replace(self.intent,ref_id='ref-2'),self.account).allowed)
    def test_missing_review_blocks(self):
        broker=FakeBroker(review={});svc=ExecutionService(self.cfg,self.ledger,broker)
        self.assertEqual(svc.submit(self.intent,self.account)['state'],'blocked')
        self.assertEqual(len(broker.calls),1)
    def test_warning_review_blocks(self):
        broker=FakeBroker(review={'order_checks':{'alertType':'UNKNOWN_WARNING'}})
        svc=ExecutionService(self.cfg,self.ledger,broker)
        self.assertEqual(svc.submit(self.intent,self.account)['state'],'blocked')
    def test_partial_fill_keeps_risk(self):
        decision=self.risk.evaluate(self.intent,self.account);self.ledger.reserve(self.intent,decision)
        self.ledger.broker_order('equity',{'id':'b1','ref_id':'ref-1','state':'partially_filled',
                                         'quantity':'5','cumulative_quantity':'2'})
        self.assertEqual(self.ledger.intent('ref-1')['cash'],50)
    def test_cancel_pending_keeps_risk(self):
        self.ledger.reserve(self.intent,self.risk.evaluate(self.intent,self.account))
        self.ledger.update_intent('ref-1','pending_cancelled')
        self.assertEqual(self.ledger.intent('ref-1')['risk'],5)
    def test_confirmed_cancel_releases_reservation(self):
        self.ledger.reserve(self.intent,self.risk.evaluate(self.intent,self.account))
        self.ledger.update_intent('ref-1','cancelled')
        self.assertEqual(self.ledger.intent('ref-1')['cash'],0)
    def test_restart_preserves_unknown_intent(self):
        self.ledger.reserve(self.intent,self.risk.evaluate(self.intent,self.account))
        self.ledger.update_intent('ref-1','unknown')
        restored=Ledger(self.ledger.path)
        self.assertEqual(restored.unresolved()[0]['ref_id'],'ref-1')
    def test_shadow_never_places_close(self):
        self.cfg['mode']='shadow';broker=FakeBroker()
        a={**self.account,'positions':{'F':{'quantity':5}}}
        result=ExecutionService(self.cfg,self.ledger,broker).submit(replace(self.intent,side='sell',effect='close'),a)
        self.assertEqual(result['state'],'shadow');self.assertFalse(broker.calls)
    def test_long_option_uses_entire_premium(self):
        q={**self.q,'instrument_id':'option-1'}
        o=replace(self.intent,asset='option',quantity=1,limit_price=1,quote=q,planned_loss=1,
                  legs=({'option_id':'option-1','side':'buy','position_effect':'open','ratio_quantity':1},))
        self.assertFalse(self.risk.evaluate(o,self.account).allowed)
    def test_short_option_disabled_until_validated(self):
        o=replace(self.intent,asset='option',side='sell',quantity=1,quote={**self.q,'instrument_id':'option-1'},
                  legs=({'option_id':'option-1','side':'sell','position_effect':'open','ratio_quantity':1},))
        self.assertFalse(self.risk.evaluate(o,self.account).allowed)
    def test_systemic_quant_veto_blocks_open_entry(self):
        self.ledger.set('systemic_veto', {'reason': 'Ising critical avalanche transition'})
        res = self.risk.evaluate(self.intent, self.account)
        self.assertFalse(res.allowed)
        self.assertIn('Systemic quant veto', res.reason)
    def test_systemic_quant_veto_allows_closing_protection(self):
        self.ledger.set('systemic_veto', {'reason': 'Ising critical avalanche transition'})
        a = {**self.account, 'positions': {'F': {'quantity': 5, 'sellable': 5}}}
        close_intent = replace(self.intent, side='sell', effect='close', quantity=5)
        res = self.risk.evaluate(close_intent, a)
        self.assertTrue(res.allowed)
        self.assertIn('reduction of equity exposure', res.reason)


class ResearchTests(unittest.TestCase):
    def test_small_winning_sample_is_not_promoted(self):
        self.assertFalse(promotion_check({'out_of_sample_net_pnl':[1]*5})['eligible_for_pilot'])
    def test_high_win_rate_negative_ev_not_promoted(self):
        r={k:True for k in ('real_observed_data','untouched_holdout','costs_included','execution_tests_passed',
                            'accounting_reconciled','baseline_comparison_passed','leakage_checks_passed')}
        r.update(out_of_sample_net_pnl=[1]*80+[-5]*20,shadow_session_dates=[str(x) for x in range(20)],max_drawdown_fraction=.1)
        self.assertFalse(promotion_check(r)['eligible_for_pilot'])
    def test_old_news_expires(self):
        now=datetime.now(timezone.utc)
        a={'published_at':(now-timedelta(days=2)).isoformat(),'received_at':now.isoformat(),'title':'Old headline'}
        self.assertIsNone(news_event(a,now))
    def test_duplicate_headlines_same_event(self):
        now=utcnow();a={'published_at':now,'received_at':now,'title':'Company Reports EARNINGS'}
        b={**a,'title':'company   reports earnings'}
        self.assertEqual(news_event(a)['event_id'],news_event(b)['event_id'])
    def test_overlapping_labels_are_purged(self):
        rows=[{'as_of':i,'label_end':i+10} for i in range(200)]
        for train,test in chronological_folds(rows):
            self.assertLess(max(r['label_end'] for r in train),min(r['as_of'] for r in test))
    def test_synthetic_store_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):DataStore(tmp).append('bars',[{'source':'robinhood','synthetic':True}])
    def test_sse_multiple_messages(self):
        raw=b'data: {"jsonrpc":"2.0","method":"ping"}\n\ndata: {"jsonrpc":"2.0","id":4,"result":{}}\n\n'
        self.assertEqual(decode_response(raw,4)['id'],4)
    def test_wrong_response_id_fails(self):
        with self.assertRaises(BrokerError):decode_response(b'{"id":3,"result":{}}',4)


if __name__=='__main__':unittest.main()
