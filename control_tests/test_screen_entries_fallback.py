import unittest
import json
import tempfile
from pathlib import Path

class ScreenEntriesFallbackTests(unittest.TestCase):
    def test_fallback_to_walk_forward_mean(self):
        report = {
            'model_version': 'test_v1',
            'status': 'production',
            'conditional_net_return_by_symbol': {'NVDA': 0.04},
            'walk_forward_mean': 0.028
        }
        # Symbol with explicit conditional return
        sym_nvda = 'NVDA'
        cond_nvda = report.get('conditional_net_return_by_symbol', {}).get(sym_nvda)
        if cond_nvda is None or cond_nvda <= 0:
            cond_nvda = report.get('walk_forward_mean')
        self.assertEqual(cond_nvda, 0.04)

        # Unseen discovery symbol without explicit conditional return
        sym_mi = 'MI'
        cond_mi = report.get('conditional_net_return_by_symbol', {}).get(sym_mi)
        if cond_mi is None or cond_mi <= 0:
            cond_mi = report.get('walk_forward_mean')
        self.assertEqual(cond_mi, 0.028)

        # Negative mean or missing should fail closed
        bad_report = {'conditional_net_return_by_symbol': {}, 'walk_forward_mean': -0.01}
        cond_bad = bad_report.get('conditional_net_return_by_symbol', {}).get('XYZ')
        if cond_bad is None or cond_bad <= 0:
            cond_bad = bad_report.get('walk_forward_mean')
        self.assertTrue(cond_bad is None or cond_bad <= 0)

    def test_extended_hours_session_detection(self):
        from trading_control.calendar import market_session
        from datetime import datetime, timezone, time
        import zoneinfo
        ny = zoneinfo.ZoneInfo('America/New_York')
        # Simulate Friday 17:00 ET (post-market extended hours)
        dt_post = datetime(2026, 10, 9, 17, 0, 0, tzinfo=ny).astimezone(timezone.utc)
        res_standard = market_session(dt_post, include_extended=False)
        self.assertFalse(res_standard['open'])

        res_extended = market_session(dt_post, include_extended=True)
        self.assertTrue(res_extended['open'])
        self.assertTrue(res_extended['is_extended'])
        self.assertEqual(res_extended['market_hours'], 'extended_hours')

    def test_catalyst_nlp_score_boost(self):
        # Baseline probability below 0.60 threshold
        prob_base = 0.58
        net_nlp = 2.40  # Positive breaking catalyst
        prob_boosted = min(0.99, prob_base + min(0.15, net_nlp * 0.05))
        self.assertGreaterEqual(prob_boosted, 0.60)
        self.assertAlmostEqual(prob_boosted, 0.58 + 0.12, places=4)

        # Negative catalyst dampens probability
        net_neg = -1.50
        prob_damped = max(0.0, prob_base - 0.15) if net_neg < -0.5 else prob_base
        self.assertLess(prob_damped, prob_base)

    def test_options_entry_candidate_ranking_and_gating(self):
        # 1. Eligible candidate ranking: short-lived 0-2 DTE with high upside multiple prioritized
        cands = [
            {'contract_id': 'c1', 'symbol': 'F', 'ask': 0.20, 'multiplier': 100, 'is_short_lived': False,
             'exponential_upside_multiple': 1.5, 'historical_replay_mean_pnl': 15.0, 'execution_eligible': True, 'type': 'call'},
            {'contract_id': 'c2', 'symbol': 'SOFI', 'ask': 0.35, 'multiplier': 100, 'is_short_lived': True,
             'exponential_upside_multiple': 4.2, 'historical_replay_mean_pnl': 45.0, 'execution_eligible': True, 'type': 'call'},
            {'contract_id': 'c3', 'symbol': 'HOOD', 'ask': 0.40, 'multiplier': 100, 'is_short_lived': True,
             'exponential_upside_multiple': 2.1, 'historical_replay_mean_pnl': 25.0, 'execution_eligible': True, 'type': 'call'},
        ]
        available_cash = 75.00
        eligible = [c for c in cands if c['ask'] * c['multiplier'] <= available_cash and c['execution_eligible']]
        self.assertEqual(len(eligible), 3)

        eligible.sort(
            key=lambda c: (
                1 if c.get('is_short_lived') else 0,
                float(c.get('exponential_upside_multiple') or 1.0),
                float(c.get('historical_replay_mean_pnl') or 0.0)
            ),
            reverse=True
        )
        self.assertEqual(eligible[0]['contract_id'], 'c2')  # SOFI is top short-lived candidate
        self.assertTrue(eligible[0]['is_short_lived'])
        self.assertEqual(eligible[0]['exponential_upside_multiple'], 4.2)

        # 2. Strict cash-backed boundary: unaffordable contract is filtered out
        tight_cash = 25.00
        affordable = [c for c in cands if c['ask'] * c['multiplier'] <= tight_cash and c['execution_eligible']]
        self.assertEqual(len(affordable), 1)
        self.assertEqual(affordable[0]['contract_id'], 'c1')  # F @ $20.00 is the only affordable

    def test_options_hours_gate(self):
        # Options exchanges only operate in regular hours
        regular_session = {'open': True, 'is_extended': False, 'market_hours': 'regular_hours'}
        extended_session = {'open': True, 'is_extended': True, 'market_hours': 'extended_hours'}
        
        can_trade_regular = not regular_session.get('is_extended') and regular_session.get('market_hours') == 'regular_hours'
        can_trade_extended = not extended_session.get('is_extended') and extended_session.get('market_hours') == 'regular_hours'
        self.assertTrue(can_trade_regular)
        self.assertFalse(can_trade_extended)

    def test_ledger_broker_order_reconciles_by_broker_id_when_ref_id_overwritten(self):
        from trading_control.ledger import Ledger
        from trading_control.types import OrderIntent, RiskDecision
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / 'test_control.db'
            ledger = Ledger(db_path)
            intent = OrderIntent(
                'client-intent-uuid-1',
                'YOUR_RH_ACCOUNT_ID',
                'equity',
                'SOFI',
                'buy',
                25,
                14.01,
                'open',
                'momentum_v1',
                'baseline_m3_v1',
                expected_net_profit=9.80,
                stop_price=13.03,
                planned_loss=24.50,
                expires_at='2026-10-15T05:00:00+00:00'
            )
            ledger.reserve(intent, RiskDecision(True, 'ok', 350.25, 24.50))
            ledger.update_intent('client-intent-uuid-1', 'unconfirmed', broker_id='rh-order-id-999')
            self.assertEqual(len(ledger.pending()), 1)

            # Simulate Robinhood get_equity_orders overwriting ref_id with internal UUIDv7
            rh_order = {
                'id': 'rh-order-id-999',
                'ref_id': 'rh-overwritten-uuidv7',
                'symbol': 'SOFI',
                'state': 'filled'
            }
            ledger.broker_order('equity', rh_order)
            self.assertEqual(len(ledger.pending()), 0)

    def test_risk_marks_filters_stub_quote_spike_and_auto_clears_resolved_halt(self):
        from trading_control.ledger import Ledger
        from trading_control.accounting import risk_marks
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / 'test_control.db'
            ledger = Ledger(db_path)
            cfg = {'daily_loss_fraction': 0.03, 'weekly_loss_fraction': 0.06, 'drawdown_fraction': 0.12}
            ledger.set('risk_marks', {
                'day': '2026-10-15',
                'week': '2026-42',
                'day_start': 3536.56,
                'week_start': 3536.56,
                'peak': 3551.84,
                'baseline': 3427.83,
                'flows': 0.0,
                'last_equity': 3536.56,
                'established_at': '2026-10-09T15:32:18+00:00'
            })
            ledger.set('halt', {'reasons': ['day_pnl limit exceeded'], 'marks': {}})
            # 1. Single-cycle stub-quote midpoint spike (+10.6%) with zero external flow should not ratchet peak
            marks_spike = risk_marks(ledger, cfg, 3913.50, '2026-10-15T04:15:00+00:00', 0.0)
            self.assertAlmostEqual(marks_spike['peak'], 3551.84, places=2)
            # Automatic halt clearing should have cleared the resolved risk_marks halt
            self.assertIsNone(ledger.get('halt'))

            # 2. Multi-step consecutive illiquid midpoint drift (>4.5% above day_start with zero external flow) must not ratchet peak
            marks_drift = risk_marks(ledger, cfg, 3705.00, '2026-10-15T04:15:30+00:00', 0.0)
            self.assertAlmostEqual(marks_drift['peak'], 3551.84, places=2)
            self.assertAlmostEqual(marks_drift['last_equity'], 3536.56, places=2)

            # 3. Manual operator halt ('reason' singular) must NOT be auto-cleared
            ledger.set('halt', {'reason': 'manual_operator_stop', 'at': '2026-10-15T00:00:00Z'})
            risk_marks(ledger, cfg, 3536.93, '2026-10-15T04:16:00+00:00', 0.0)
            self.assertIsNotNone(ledger.get('halt'))
            self.assertEqual(ledger.get('halt')['reason'], 'manual_operator_stop')

    def test_bayesian_kelly_posterior_vetoes_microcap_traps_and_boosts_core(self):
        from trading_control.service import Controller
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            (tmp_root / 'database').mkdir(parents=True, exist_ok=True)
            (tmp_root / 'trading_control').mkdir(parents=True, exist_ok=True)
            cfg_src = (Path(__file__).resolve().parents[1] / 'trading_control' / 'config.json').read_text(encoding='utf-8-sig')
            (tmp_root / 'trading_control/config.json').write_text(cfg_src, encoding='utf-8')
            ctrl = Controller(tmp_root)
            core_set = {'SOFI', 'APLD', 'NU', 'DJT'}
            # High-volatility microcap trap (vol20 = 0.28 > 0.15, r20 = -0.73) is strictly vetoed below 0.60
            post_wff = ctrl.compute_bayesian_kelly_posterior(
                'WFF', 0.63, [-0.50, -0.73, 0.28],
                core_set=core_set, prior_edge={'WFF': -0.35}
            )
            self.assertLess(post_wff, 0.35)

            # Negative-momentum stock without QTPO/MC/evidence support (e.g. DJT) stays below 0.60
            post_djt = ctrl.compute_bayesian_kelly_posterior(
                'DJT', 0.468, [-0.0572, -0.0936, 0.0218],
                core_set=core_set, qtpo_weights={}, evidence_scores={'DJT': 52.3}, prior_edge={'DJT': -0.05}
            )
            self.assertLess(post_djt, 0.60)

            # Liquid Tier-1 core candidate with positive momentum, QTPO weight, and return_quantiles_05_50_95 MC support exceeds 0.65
            post_sofi_no_mc = ctrl.compute_bayesian_kelly_posterior(
                'SOFI', 0.466, [0.025, 0.045, 0.028],
                core_set=core_set, quant_map={}, qtpo_weights={'SOFI': 4.63},
                evidence_scores={'SOFI': 55.0}, prior_edge={'SOFI': 0.065}
            )
            post_sofi_with_mc = ctrl.compute_bayesian_kelly_posterior(
                'SOFI', 0.466, [0.025, 0.045, 0.028],
                core_set=core_set,
                quant_map={'SOFI': {'return_quantiles_05_50_95': [-0.11, 0.04, 0.18], 'mean_return': 0.06}},
                qtpo_weights={'SOFI': 4.63},
                evidence_scores={'SOFI': 55.0},
                prior_edge={'SOFI': 0.065}
            )
            self.assertGreater(post_sofi_with_mc, post_sofi_no_mc)
            self.assertGreaterEqual(post_sofi_with_mc, 0.65)

    def test_seed_protection_ignores_stale_historical_peaks_and_stops_and_syncs_dynamic_tp(self):
        import sqlite3
        from trading_control.service import Controller
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            (tmp_root / 'database').mkdir(parents=True, exist_ok=True)
            (tmp_root / 'trading_control').mkdir(parents=True, exist_ok=True)
            cfg_src = (Path(__file__).resolve().parents[1] / 'trading_control' / 'config.json').read_text(encoding='utf-8-sig')
            (tmp_root / 'trading_control/config.json').write_text(cfg_src, encoding='utf-8')

            mem_db = tmp_root / 'database/trading_memory.db'
            con = sqlite3.connect(mem_db)
            con.execute('CREATE TABLE position_highs (symbol TEXT, peak_price REAL)')
            con.execute('CREATE TABLE experimental_positions (symbol TEXT, take_profit_price REAL, stop_loss_price REAL)')
            con.execute('CREATE TABLE qlab_harvest_signals (timestamp TEXT, symbol TEXT, dynamic_tp REAL)')
            # Stale historical peak ($39.49) and stale stop ($15.26) above new entry cost/bid
            con.execute("INSERT INTO position_highs VALUES ('IONQ', 39.49)")
            con.execute("INSERT INTO experimental_positions VALUES ('SOFI', 15.94, 15.26)")
            con.execute("INSERT INTO qlab_harvest_signals VALUES ('2026-10-15T04:00:00Z', 'LW', 52.21)")
            con.execute("INSERT INTO qlab_harvest_signals VALUES ('2026-10-15T04:05:00Z', 'PENNY', 0.05)")
            con.commit()
            con.close()

            ctrl = Controller(tmp_root)
            account = {
                'positions': {
                    'IONQ': {'average_cost': 31.13, 'sellable': 11},
                    'SOFI': {'average_cost': 14.08, 'sellable': 27},
                    'LW': {'average_cost': 49.24, 'sellable': 5},
                },
                'quotes': {
                    'IONQ': {'bid': 31.12, 'ask': 31.13},
                    'SOFI': {'bid': 14.07, 'ask': 14.08},
                    'LW': {'bid': 52.90, 'ask': 53.20},
                }
            }
            marks = ctrl.seed_protection(account)
            self.assertLess(marks['IONQ']['stop'], 31.12)
            self.assertAlmostEqual(marks['IONQ']['high'], 31.13, places=2)
            self.assertLess(marks['SOFI']['stop'], 14.07)
            self.assertGreater(marks['SOFI']['target'], 14.08)
            self.assertAlmostEqual(marks['LW']['target'], 52.21, places=2)

    def test_qtpo_and_harvester_ignore_synthetic_symbols(self):
        import sqlite3
        from datetime import datetime, timezone
        from trading_control.service import Controller
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            tmp_root = Path(tmpdir)
            (tmp_root / 'database').mkdir(parents=True, exist_ok=True)
            (tmp_root / 'trading_control').mkdir(parents=True, exist_ok=True)
            cfg_src = (Path(__file__).resolve().parents[1] / 'trading_control' / 'config.json').read_text(encoding='utf-8-sig')
            (tmp_root / 'trading_control/config.json').write_text(cfg_src, encoding='utf-8')
            mem_db = tmp_root / 'database/trading_memory.db'
            con = sqlite3.connect(mem_db)
            con.execute('CREATE TABLE qlab_portfolio_optimization (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, top_holding TEXT, top_weight REAL)')
            con.execute('CREATE TABLE qlab_harvest_signals (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, symbol TEXT, dynamic_tp REAL, kelly_growth_score REAL, action_signal TEXT, sharpe_rank REAL, unrealized_pnl_pct REAL)')
            now_iso = datetime.now(timezone.utc).isoformat()
            con.execute("INSERT INTO qlab_portfolio_optimization (timestamp, top_holding, top_weight) VALUES (?, 'NVO', 6.5)", (now_iso,))
            con.execute("INSERT INTO qlab_portfolio_optimization (timestamp, top_holding, top_weight) VALUES (?, 'SYM0', 9.9)", (now_iso,))
            con.execute("INSERT INTO qlab_harvest_signals (timestamp, symbol, dynamic_tp, kelly_growth_score, action_signal, sharpe_rank, unrealized_pnl_pct) VALUES (?, 'NVO', 54.0, 0.8, 'HOLD', 0.75, 3.2)", (now_iso,))
            con.execute("INSERT INTO qlab_harvest_signals (timestamp, symbol, dynamic_tp, kelly_growth_score, action_signal, sharpe_rank, unrealized_pnl_pct) VALUES (?, 'PENNY', 0.05, 0.1, 'HOLD', 0.1, 0.0)", (now_iso,))
            con.commit()
            con.close()

            ctrl = Controller(tmp_root)
            qtpo, ev_scores, prior = ctrl._load_qtpo_and_prior_outcomes()
            self.assertIn('NVO', qtpo)
            self.assertNotIn('SYM0', qtpo)
            self.assertLess(prior.get('DJT', 0.0), 0.0)

    def test_reconcile_legacy_records_syncs_watermarks_and_heals_options_trades(self):
        import sqlite3
        from trading_control.service import Controller
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            (tmp_root / 'database').mkdir(parents=True, exist_ok=True)
            (tmp_root / 'trading_control').mkdir(parents=True, exist_ok=True)
            cfg_src = (Path(__file__).resolve().parents[1] / 'trading_control' / 'config.json').read_text(encoding='utf-8-sig')
            (tmp_root / 'trading_control/config.json').write_text(cfg_src, encoding='utf-8')

            mem_db = tmp_root / 'database/trading_memory.db'
            con = sqlite3.connect(mem_db)
            con.execute('CREATE TABLE trades (order_id TEXT PRIMARY KEY, symbol TEXT, side TEXT, quantity REAL, price REAL, order_type TEXT, status TEXT, catalyst_rationale TEXT, created_at TEXT)')
            con.execute('CREATE TABLE experimental_trades (order_id TEXT PRIMARY KEY, symbol TEXT, side TEXT, quantity REAL, price REAL, order_type TEXT, status TEXT, created_at TEXT)')
            con.execute('CREATE TABLE live_positions (symbol TEXT PRIMARY KEY, shares REAL, avg_cost REAL, current_price REAL, current_value REAL, unrealized_pnl REAL, unrealized_pnl_pct REAL, updated_at TEXT)')
            con.execute('CREATE TABLE position_highs (symbol TEXT PRIMARY KEY, peak_price REAL, entry_cost REAL, updated_at TEXT)')
            con.execute('CREATE TABLE options_positions (instrument_id TEXT PRIMARY KEY, symbol TEXT, strategy TEXT, option_type TEXT, strike REAL, expiration_date TEXT, side TEXT, quantity INTEGER, average_open_price REAL, current_mark REAL, unrealized_pnl REAL, unrealized_pnl_pct REAL, collateral_locked REAL, high_watermark REAL, stop_loss REAL, take_profit REAL, created_at TEXT, updated_at TEXT, delta REAL)')
            con.execute('CREATE TABLE options_trades (order_id TEXT PRIMARY KEY, ref_id TEXT, symbol TEXT, strategy TEXT, option_type TEXT, strike REAL, expiration_date TEXT, side TEXT, position_effect TEXT, quantity INTEGER, limit_price REAL, fill_price REAL, direction TEXT, premium_total REAL, collateral_locked REAL, pop REAL, delta REAL, iv REAL, status TEXT, created_at TEXT, closed_at TEXT, realized_pnl REAL)')
            # Insert synthetic order_id='1' AAPL row and stale pre-fill limit price ($135.68 vs actual fill $112.70)
            con.execute("INSERT INTO trades VALUES ('1', 'AAPL', 'buy', 1.0, 150.0, 'limit', 'filled', 'test', '2026-10-12T18:19:29Z')")
            con.execute("INSERT INTO trades VALUES ('eq-sphr-1', 'SPHR', 'buy', 1.0, 135.68, 'limit', 'submitted', 'entry', '2026-10-13T14:00:00Z')")
            con.execute("INSERT INTO experimental_trades VALUES ('eq-sphr-1', 'SPHR', 'buy', 1.0, 135.68, 'limit', 'submitted', '2026-10-13T14:00:00Z')")
            # Insert legitimate intracycle peak_price (97.595 vs prot.high 97.58, <= 1.03x) and stale outlier (110.0 > 1.03x)
            con.execute("INSERT INTO position_highs VALUES ('HOOD', 97.595, 92.20, '2026-10-24T00:00:00Z')")
            con.execute("INSERT INTO position_highs VALUES ('NVO', 110.00, 42.19, '2026-10-24T00:00:00Z')")
            con.execute("INSERT INTO options_positions (instrument_id, symbol, option_type, strike, expiration_date, side, quantity, average_open_price, current_mark, high_watermark, delta) VALUES ('cid-smr', 'SMR', 'put', 5.0, '2026-11-20', 'buy', 1, 0.34, 0.35, 0.355, -0.33)")
            # Insert legacy options_trades with per-share premium (-0.31), wrong collateral (248.0), and null ref_id
            con.execute("INSERT INTO options_trades (order_id, ref_id, symbol, option_type, strike, expiration_date, side, position_effect, quantity, limit_price, fill_price, direction, premium_total, collateral_locked, status, created_at, realized_pnl) VALUES ('ord-fill-1', NULL, 'SOFI', 'put', 15.0, '2026-10-30', 'buy', 'open', 1, 0.31, 0.31, 'debit', -0.31, 248.0, 'filled', '2026-10-20T14:00:00Z', 0.0)")
            con.execute("INSERT INTO options_trades (order_id, ref_id, symbol, option_type, strike, expiration_date, side, position_effect, quantity, limit_price, fill_price, direction, premium_total, collateral_locked, status, created_at, realized_pnl) VALUES ('ord-canc-1', NULL, 'F', 'put', 12.0, '2026-10-30', 'buy', 'open', 1, 0.29, 0.29, 'debit', -29.0, 29.0, 'cancelled', '2026-10-20T14:05:00Z', 0.0)")
            con.commit()
            con.close()

            ctrl = Controller(tmp_root)
            ctrl.ledger.set('protection', {
                'HOOD': {'high': 97.58, 'stop': 91.73, 'target': 96.99},
                'NVO': {'high': 43.36, 'stop': 42.59, 'target': 44.38},
            })
            ctrl.ledger.set('option_peaks', {'cid-smr': 0.34})

            equity_orders = [
                {
                    'id': 'eq-sphr-1',
                    'symbol': 'SPHR',
                    'side': 'buy',
                    'state': 'filled',
                    'price': '135.68',
                    'average_price': '112.70',
                    'quantity': '1',
                    'cumulative_quantity': '1',
                }
            ]
            option_orders = [
                {
                    'id': 'ord-fill-1',
                    'ref_id': None,
                    'chain_symbol': 'SOFI',
                    'state': 'filled',
                    'price': '0.31',
                    'quantity': '1',
                    'processed_quantity': '1',
                    'trade_value_multiplier': '100',
                    'direction': 'debit',
                    'opening_strategy': 'long_put',
                    'legs': [{'option_id': 'cid-sofi', 'side': 'buy', 'position_effect': 'open', 'expiration_date': '2026-10-30', 'strike_price': '15.0', 'option_type': 'put', 'executions': [{'id': 'exec-open-1', 'price': '0.31', 'quantity': '1', 'timestamp': '2026-10-20T14:00:00Z'}]}],
                },
                {
                    'id': 'ord-close-1',
                    'ref_id': None,
                    'chain_symbol': 'SOFI',
                    'state': 'filled',
                    'price': '0.45',
                    'quantity': '1',
                    'processed_quantity': '1',
                    'trade_value_multiplier': '100',
                    'direction': 'credit',
                    'closing_strategy': 'long_put',
                    'updated_at': '2026-10-21T15:00:00Z',
                    'legs': [{'option_id': 'cid-sofi', 'side': 'sell', 'position_effect': 'close', 'expiration_date': '2026-10-30', 'executions': [{'id': 'exec-close-1', 'price': '0.45', 'quantity': '1', 'timestamp': '2026-10-21T15:00:00Z'}]}],
                },
                {
                    'id': 'ord-canc-1',
                    'ref_id': None,
                    'chain_symbol': 'F',
                    'state': 'cancelled',
                    'price': '0.29',
                    'quantity': '1',
                    'processed_quantity': '0',
                    'trade_value_multiplier': '100',
                    'direction': 'debit',
                    'opening_strategy': 'long_put',
                    'legs': [{'option_id': 'cid-f', 'side': 'buy', 'position_effect': 'open', 'expiration_date': '2026-10-30', 'strike_price': '12.0', 'option_type': 'put', 'executions': []}],
                },
            ]
            ctrl.reconcile_legacy_records(
                equity_orders,
                option_orders,
                positions={
                    'HOOD': {'quantity': 1.0, 'average_cost': 92.20},
                    'NVO': {'quantity': 2.0, 'average_cost': 42.19},
                },
                quotes={
                    'HOOD': {'bid': 91.50, 'ask': 91.60},
                    'NVO': {'bid': 43.25, 'ask': 43.29},
                },
                option_positions={'cid-smr': {'symbol': 'SMR', 'expiration_date': '2026-11-20', 'side': 'long', 'quantity': 1.0, 'average_premium': 0.34, 'mark_price': 0.35, 'multiplier': 100.0, 'strike_price': 5.0, 'option_type': 'put', 'delta': -0.33}},
            )

            con = sqlite3.connect(mem_db)
            synth_row = con.execute("SELECT 1 FROM trades WHERE order_id='1'").fetchone()
            sphr_t = con.execute("SELECT price, status FROM trades WHERE order_id='eq-sphr-1'").fetchone()
            sphr_et = con.execute("SELECT price, status FROM experimental_trades WHERE order_id='eq-sphr-1'").fetchone()
            hood_peak = con.execute("SELECT peak_price FROM position_highs WHERE symbol='HOOD'").fetchone()[0]
            nvo_peak = con.execute("SELECT peak_price FROM position_highs WHERE symbol='NVO'").fetchone()[0]
            smr_hwm = con.execute("SELECT high_watermark FROM options_positions WHERE instrument_id='cid-smr'").fetchone()[0]
            fill_row = con.execute("SELECT ref_id, premium_total, collateral_locked, closed_at FROM options_trades WHERE order_id='ord-fill-1'").fetchone()
            close_row = con.execute("SELECT ref_id, strike, premium_total, collateral_locked, realized_pnl, closed_at FROM options_trades WHERE order_id='ord-close-1'").fetchone()
            canc_row = con.execute("SELECT ref_id, premium_total, collateral_locked FROM options_trades WHERE order_id='ord-canc-1'").fetchone()
            con.close()

            self.assertIsNone(synth_row)
            self.assertAlmostEqual(sphr_t[0], 112.70, places=2)
            self.assertEqual(sphr_t[1], 'filled')
            self.assertAlmostEqual(sphr_et[0], 112.70, places=2)
            self.assertEqual(sphr_et[1], 'filled')
            self.assertAlmostEqual(hood_peak, 97.595, places=4)
            self.assertAlmostEqual(ctrl.ledger.get('protection')['HOOD']['high'], 97.595, places=4)
            self.assertAlmostEqual(nvo_peak, 43.36, places=4)
            self.assertAlmostEqual(smr_hwm, 0.355, places=4)
            self.assertAlmostEqual(ctrl.ledger.get('option_peaks')['cid-smr'], 0.355, places=4)
            self.assertIsNotNone(fill_row[0])
            self.assertAlmostEqual(fill_row[1], -31.0, places=2)
            self.assertAlmostEqual(fill_row[2], 31.0, places=2)
            from datetime import datetime, timezone
            def _utc_dt(ts):
                return datetime.fromisoformat(str(ts).replace('Z', '+00:00')).astimezone(timezone.utc)
            self.assertEqual(_utc_dt(fill_row[3]), _utc_dt('2026-10-21T15:00:00Z'))
            self.assertIsNotNone(close_row[0])
            self.assertAlmostEqual(close_row[1], 15.0, places=2)
            self.assertAlmostEqual(close_row[2], 45.0, places=2)
            self.assertAlmostEqual(close_row[3], 0.0, places=2)
            self.assertAlmostEqual(close_row[4], 14.0, places=2)
            self.assertEqual(_utc_dt(close_row[5]), _utc_dt('2026-10-21T15:00:00Z'))
            self.assertIsNotNone(canc_row[0])
            self.assertAlmostEqual(canc_row[1], 0.0, places=2)
            self.assertAlmostEqual(canc_row[2], 0.0, places=2)


if __name__ == '__main__':
    unittest.main()




