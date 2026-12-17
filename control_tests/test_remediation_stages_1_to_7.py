import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import MagicMock

from trading_control.accounting import detect_external_flow
from trading_control.discovery_store import DiscoveryStore
from trading_control.ledger import Ledger
from trading_control.osint_worker import OSINTWorker, evidence_observed_at, vendor_matches_issuer
from trading_control.risk import check_discovery_veto
from trading_control.service import Controller
from engine.weekend_historical_regression import WeekendHistoricalRegressionEngine, persist_calibrated_parameters


class RemediationStages1To7Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'database').mkdir(parents=True, exist_ok=True)
        (self.root / 'trading_control').mkdir(parents=True, exist_ok=True)
        (self.root / 'logs').mkdir(parents=True, exist_ok=True)
        cfg = {
            'account_number': '5SX84447',
            'mode': 'live',
            'symbols': ['AAPL', 'MSFT', 'NVDA'],
            'models': [],
            'max_positions': 15,
            'daily_loss_fraction': 0.05,
            'weekly_loss_fraction': 0.08,
            'drawdown_fraction': 0.12,
            'option_risk_fraction': 0.075,
            'options_loss_fraction': 0.15,
            'aggregate_risk_fraction': 0.12,
        }
        (self.root / 'trading_control/config.json').write_text(json.dumps(cfg), encoding='utf-8')
        disc_cfg = {
            'sec_user_agent': 'TestAgent test@example.com',
            'osint_batch_symbols': 4,
            'headlinefeed_daily_cap': 250,
        }
        (self.root / 'trading_control/discovery_config.json').write_text(json.dumps(disc_cfg), encoding='utf-8')

    def _make_controller(self):
        ctrl = object.__new__(Controller)
        ctrl.root = self.root
        ctrl.config = json.loads((self.root / 'trading_control/config.json').read_text(encoding='utf-8'))
        ctrl.ledger = Ledger(self.root / 'database/control.db')
        ctrl.broker = MagicMock()
        ctrl.broker.schemas = {}
        ctrl._opt_inst_cache = {}
        return ctrl

    def test_stage2_osint_observed_at_cisa_matching_veto_and_politician_trades(self):
        store = DiscoveryStore(self.root / 'database/discovery.db')
        back_ts = evidence_observed_at('2026-10-15')
        self.assertEqual(back_ts, '2026-10-15T00:00:00+00:00')

        # 2A: observed_at preserved on initial insert and on conflict when observed_at=None
        store.catalyst('AAPL', 'sec_8-K', 0.3, 0.9, {'filing_date': '2026-10-15'}, '2026-11-20T00:00:00+00:00', key='sec:1:AAPL', observed_at=back_ts)
        store.catalyst('AAPL', 'sec_8-K', 0.3, 0.9, {'filing_date': '2026-10-15'}, '2026-11-20T00:00:00+00:00', key='sec:1:AAPL')
        with store.connect() as c:
            obs = c.execute("SELECT observed_at FROM catalysts WHERE id='sec:1:AAPL'").fetchone()[0]
        self.assertEqual(obs, back_ts)

        # 2B: Strict vendor-to-issuer matching prevents Plex->PLXS, Apple->APLE, and Array Networks->ARRY false positives
        self.assertFalse(vendor_matches_issuer('Plex', 'PLEXUS CORP'))
        self.assertFalse(vendor_matches_issuer('Apple', 'Apple Hospitality REIT, Inc.'))
        self.assertFalse(vendor_matches_issuer('Array Networks', 'Array Technologies, Inc.'))
        self.assertTrue(vendor_matches_issuer('Apple', 'Apple Inc.'))
        self.assertTrue(vendor_matches_issuer('Microsoft', 'MICROSOFT CORP'))
        self.assertTrue(vendor_matches_issuer('Palo Alto Networks', 'Palo Alto Networks, Inc.'))
        self.assertTrue(vendor_matches_issuer('Google', 'Alphabet Inc.'))
        self.assertTrue(vendor_matches_issuer('IBM', 'INTERNATIONAL BUSINESS MACHINES CORP'))
        self.assertTrue(vendor_matches_issuer('VMware', 'Broadcom Inc.'))
        self.assertTrue(vendor_matches_issuer('Red Hat', 'INTERNATIONAL BUSINESS MACHINES CORP'))
        self.assertTrue(vendor_matches_issuer('Splunk', 'CISCO SYSTEMS, INC.'))
        self.assertTrue(vendor_matches_issuer('F5', 'F5, INC.'))

        # 2C: Stale (>3d) 8-K catalysts do not trigger check_discovery_veto, while fresh severe catalysts do
        now_dt = datetime(2026, 11, 6, 16, 0, tzinfo=timezone.utc)
        stale_obs = (now_dt - timedelta(days=10)).isoformat()
        fresh_obs = (now_dt - timedelta(days=1)).isoformat()
        exp_future = (now_dt + timedelta(days=20)).isoformat()
        store.catalyst('STALE', 'sec_8-K', -0.85, 0.9, {}, exp_future, key='sec:stale', observed_at=stale_obs)
        store.catalyst('FRESH', 'sec_8-K', -0.85, 0.9, {}, exp_future, key='sec:fresh', observed_at=fresh_obs)
        self.assertEqual(check_discovery_veto(self.root / 'database/control.db', 'STALE', now=now_dt), '')
        self.assertIn('Adverse regulatory/OSINT catalyst active', check_discovery_veto(self.root / 'database/control.db', 'FRESH', now=now_dt))

        # 2D & 2E: Politician trades ingestion + offline broker safety + osint_radar_signals retention pruning
        store.add_symbol('NVDA', 'configured_or_held', name='NVIDIA CORP')
        store.set('sec_directory', {'NVDA': {'ticker': 'NVDA', 'title': 'NVIDIA CORP', 'cik_str': 1045810}})
        store.set('sec_directory_date', datetime.now(timezone.utc).date().isoformat())
        store.set('cisa_catalog', {'vulnerabilities': []})
        store.set('cisa_date', datetime.now(timezone.utc).date().isoformat())

        mem_db = self.root / 'database/trading_memory.db'
        stale_radar_ts = (datetime.now(timezone.utc) - timedelta(days=15)).isoformat()
        recent_radar_ts = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
        with sqlite3.connect(mem_db) as mconn:
            mconn.execute('''CREATE TABLE IF NOT EXISTS osint_radar_signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT, symbol TEXT, composite_bias REAL, confidence REAL,
                risk_veto INTEGER, veto_reason TEXT, active_contracts_count INTEGER,
                sec_8k_count INTEGER, cyber_threats_count INTEGER, summary TEXT, updated_at TEXT
            )''')
            mconn.execute(
                "INSERT INTO osint_radar_signals (timestamp, symbol, composite_bias, confidence, risk_veto, veto_reason, active_contracts_count, sec_8k_count, cyber_threats_count, summary, updated_at) VALUES (?, 'OLD_SYM', 0.1, 0.5, 0, '', 0, 0, 0, 'old', ?)",
                (stale_radar_ts, stale_radar_ts)
            )
            for _ in range(3):
                mconn.execute(
                    "INSERT INTO osint_radar_signals (timestamp, symbol, composite_bias, confidence, risk_veto, veto_reason, active_contracts_count, sec_8k_count, cyber_threats_count, summary, updated_at) VALUES (?, 'DUP_SYM', 0.2, 0.6, 0, '', 0, 0, 0, 'dup', ?)",
                    (recent_radar_ts, recent_radar_ts)
                )
            mconn.commit()

        import trading_control.osint_worker as ow_mod
        orig_fetch = ow_mod.fetch
        ow_mod.fetch = lambda *a, **kw: json.dumps({'filings': {'recent': {'form': [], 'filingDate': [], 'accessionNumber': [], 'primaryDocument': [], 'items': []}}, 'results': []})
        try:
            # Verify offline OSINTWorker(root) without broker or rh_credentials.json does not raise FileNotFoundError
            offline_worker = OSINTWorker(self.root)
            offline_health = offline_worker.cycle()
            self.assertIn(offline_health.get('status'), ('healthy', 'partial'))

            worker = OSINTWorker(self.root, broker=MagicMock())
            worker.broker.schemas = {'get_politician_trades': {}}
            recent_tx_date = (datetime.now(timezone.utc).date() - timedelta(days=35)).isoformat()
            worker.broker.call.return_value = {
                'data': {
                    'trades': [{
                        'symbol': 'NVDA',
                        'politician_name': 'Nancy Pelosi',
                        'party': 'D',
                        'transaction_type': 'BUY',
                        'transaction_date': recent_tx_date,
                        'disclosure_date': recent_tx_date,
                        'amount_range': {'min': '$100,001', 'max': '$250,000'},
                    }]
                }
            }
            health = worker.cycle()
        finally:
            ow_mod.fetch = orig_fetch
        self.assertGreaterEqual(health.get('politician_trades', 0), 1)
        with store.connect() as c:
            prow = c.execute("SELECT direction, score, observed_at FROM catalysts WHERE symbol='NVDA' AND kind='politician_trade'").fetchone()
        self.assertIsNotNone(prow)
        self.assertAlmostEqual(float(prow[0]), 0.35)
        self.assertAlmostEqual(float(prow[1]), 0.75)
        self.assertEqual(prow[2], evidence_observed_at(recent_tx_date))

        with sqlite3.connect(mem_db) as mconn:
            old_cnt = mconn.execute("SELECT COUNT(*) FROM osint_radar_signals WHERE symbol='OLD_SYM'").fetchone()[0]
            dup_cnt = mconn.execute("SELECT COUNT(*) FROM osint_radar_signals WHERE symbol='DUP_SYM'").fetchone()[0]
            nvda_cnt = mconn.execute("SELECT COUNT(*) FROM osint_radar_signals WHERE symbol='NVDA'").fetchone()[0]
        self.assertEqual(old_cnt, 0)
        self.assertEqual(dup_cnt, 1)
        self.assertEqual(nvda_cnt, 1)

    def test_stage1_source_trust_calibrated_weight_no_double_mult_and_nlp_extractor(self):
        ctrl = self._make_controller()
        sed_db = self.root / 'database/sediment_ledger.db'
        with sqlite3.connect(sed_db) as sconn:
            sconn.execute("CREATE TABLE source_trust_registry (source_domain TEXT PRIMARY KEY, sample_count INT, hits INT, misses INT, hit_rate REAL, calibrated_weight REAL)")
            sconn.execute("INSERT INTO source_trust_registry VALUES ('reuters.com', 0, 0, 0, 0.5, 1.30)")
            sconn.commit()

        store = DiscoveryStore(self.root / 'database/discovery.db')
        now_iso = datetime.now(timezone.utc).isoformat()
        exp_iso = (datetime.now(timezone.utc) + timedelta(hours=24)).isoformat()
        # Pre-weighted catalyst (has w_source in payload) must NOT be multiplied a second time by 1.30
        store.catalyst('AAPL', 'earnings', 0.50, 0.65, {'domain': 'reuters.com', 'w_source': 1.30}, exp_iso, key='cat:pre', observed_at=now_iso)
        # Unweighted catalyst (no w_source in payload) SHOULD be multiplied by calibrated_weight (1.30)
        store.catalyst('MSFT', 'earnings', 0.50, 0.50, {'domain': 'reuters.com'}, exp_iso, key='cat:unw', observed_at=now_iso)

        sc_aapl, _ = ctrl.catalyst_score('AAPL')
        sc_msft, _ = ctrl.catalyst_score('MSFT')
        self.assertAlmostEqual(sc_aapl, 0.50 * 0.65, places=4)
        self.assertAlmostEqual(sc_msft, 0.50 * 0.50 * 1.30, places=4)

        # WeekendHistoricalRegressionEngine.load_catalysts defaults to R3 non-retroactive trust
        # (un-vintaged MSFT stays at raw 0.50; explicit allow_retroactive_trust=True applies 1.30 without double-multiplying AAPL)
        eng = WeekendHistoricalRegressionEngine(
            trading_memory_db=self.root / 'database/trading_memory.db',
            discovery_db=self.root / 'database/discovery.db',
            control_db=self.root / 'database/control.db',
            sediment_db=sed_db,
        )
        cats_causal = {c['symbol']: c for c in eng.load_catalysts(min_score=0.10)}
        self.assertAlmostEqual(cats_causal['AAPL']['effective_score'], 0.65, places=4)
        self.assertAlmostEqual(cats_causal['MSFT']['effective_score'], 0.50, places=4)
        cats_retro = {c['symbol']: c for c in eng.load_catalysts(min_score=0.10, allow_retroactive_trust=True)}
        self.assertAlmostEqual(cats_retro['AAPL']['effective_score'], 0.65, places=4)
        self.assertAlmostEqual(cats_retro['MSFT']['effective_score'], 0.50 * 1.30, places=4)

        # 1D: nlp_catalyst_extractor word-boundary matching ("ai" not in "said"/"gain", "arm" not in prose)
        import engine.nlp_catalyst_extractor as nlp_mod
        self.assertTrue(any(pat.search('new ai chip') for pat, _ in nlp_mod._COMPILED_CATALYST_KEYWORDS))
        self.assertFalse(any(pat.search('executives said they will gain share') for pat, _ in nlp_mod._COMPILED_CATALYST_KEYWORDS))
        self.assertFalse(any(pat.search('the financing arm of the bank') for pat, t in nlp_mod._COMPILED_COMPANY_PATTERNS if t == 'ARM'))
        self.assertTrue(any(pat.search('arm holdings announces new architecture') for pat, t in nlp_mod._COMPILED_COMPANY_PATTERNS if t == 'ARM'))

    def test_stage3_and_stage4_features_bridge_regime_crypto_scale_and_pruning(self):
        ctrl = self._make_controller()
        store = DiscoveryStore(self.root / 'database/discovery.db')
        now_iso = datetime.now(timezone.utc).isoformat()
        exp_iso = (datetime.now(timezone.utc) + timedelta(hours=12)).isoformat()
        store.catalyst('SOFI', 'earnings', 0.8, 1.0, {'domain': 'reuters.com', 'w_source': 1.3}, exp_iso, key='cat:sofi', observed_at=now_iso)
        with store.transaction() as c:
            c.execute("ALTER TABLE equity_research ADD COLUMN features TEXT")
            c.execute(
                "INSERT OR REPLACE INTO equity_research (symbol, payload, features, updated_at) VALUES (?, ?, ?, ?)",
                ('SOFI', '', json.dumps({'momentum_5': 0.04, 'momentum_20': 0.12, 'realized_volatility': 0.32}), now_iso)
            )
        enriched = ctrl._enrich_all_universe_catalyst_features({}, 0.65)
        self.assertIn('SOFI', enriched)
        self.assertAlmostEqual(enriched['SOFI']['features'][0], 0.04, places=4)

        # Stage 3A & 7B: ResearchService.cycle creates models/baseline_candidate.json, protects production candidate, and polls span='month' + span='all'
        from trading_control.research_service import ResearchService
        mock_broker = MagicMock()
        mock_broker.schemas = {'get_realized_profit_loss': {}}
        import math
        base_dt = datetime(2025, 11, 1, tzinfo=timezone.utc)
        mock_bars = [
            {
                'begins_at': (base_dt + timedelta(days=d)).strftime('%Y-%m-%dT00:00:00Z'),
                'close_price': str(round(100.0 + 8.0 * math.sin(d * 0.35) + d * 0.05, 4)),
                'volume': 1000000,
            }
            for d in range(220)
        ]
        mock_broker.call.side_effect = lambda tool, args=None: (
            {'total_returns': '-1039.87'} if tool in ('get_realized_pnl', 'get_realized_profit_loss') and (args or {}).get('span') == 'month' else
            ({'total_returns': '-812.40'} if tool in ('get_realized_pnl', 'get_realized_profit_loss') and (args or {}).get('span') == 'all' else
             {'results': [{'symbol': s, 'bars': mock_bars} for s in ((args or {}).get('symbols') or ['AAPL', 'MSFT', 'NVDA'])]})
        )
        res_svc = ResearchService(self.root, broker=mock_broker)
        res_status = res_svc.cycle()
        self.assertEqual(res_status['status'], 'observed_data_collected')
        self.assertTrue((self.root / 'models/baseline_candidate.json').exists())
        self.assertTrue((self.root / 'database/research/baseline_candidate.json').exists())
        br_pnl = res_svc.ledger.get('broker_realized_pnl')
        self.assertIsNotNone(br_pnl)
        self.assertIn('broker_response', br_pnl)
        self.assertIn('broker_response_all', br_pnl)

        # Stage 4: percentage-scale crypto momentum (-3.2 for -3.2%) normalized in compute_market_regime
        feats = {
            f'SYM{i}': {'features': [-0.02, -0.04, 0.02], 'observed_at': now_iso}
            for i in range(6)
        }
        phys_map = {'__macro_crypto__': {'gap_bias': 'BEARISH_RISK_OFF', 'momentum': -3.2}}
        reg = ctrl.compute_market_regime(features=feats, physics_map=phys_map)
        self.assertTrue(reg['is_bearish'])
        self.assertEqual(reg['regime'], 'BEAR_DEFENSIVE')

        # Stage 4C: persist_calibrated_parameters prunes old rows
        tm_db = self.root / 'database/trading_memory.db'
        old_ts = (datetime.now(timezone.utc) - timedelta(days=20)).isoformat()
        for i in range(5):
            persist_calibrated_parameters(
                'equities_hype',
                min_catalyst_score=0.65,
                rapid_tp_pct=5.0,
                post_spike_dip_exit_pct=2.0,
                stop_loss_pct=2.5,
                win_rate=0.60,
                profit_factor=1.5,
                sharpe_ratio=1.2,
                sample_count=25,
                calibrated_at=old_ts if i < 4 else now_iso,
                db_path=tm_db,
                sync_control_state=False,
            )
        with sqlite3.connect(tm_db) as mconn:
            cnt = mconn.execute("SELECT COUNT(*) FROM campaign_regression_parameters").fetchone()[0]
        self.assertEqual(cnt, 1)

    def test_stage5_gpu_pricer_long_cvar_clamp_and_lsm_pop(self):
        try:
            import torch
            if not isinstance(getattr(torch, '__version__', None), str):
                raise ModuleNotFoundError('torch is mocked in sys.modules')
            from Options_Trading_Campaign.gpu_options_pricer import GPUOptionsPricer
            pricer = GPUOptionsPricer()
            mc_res = pricer.price_monte_carlo(
                spot=100.0,
                strike=105.0,
                dte_years=14.0 / 365.0,
                risk_free_rate=0.045,
                iv=0.80,
                option_type='call',
                paths=20_000,
                model='merton',
                steps=10,
                ask_price=1.25,
                seed=42,
            )
            cvar_99 = float(mc_res.cvar_99)
            lsm_itm = pricer.price_american_lsm(
                spot=80.0,
                strike=100.0,
                dte_years=30.0 / 365.0,
                risk_free_rate=0.045,
                iv=0.35,
                option_type='put',
                steps=10,
                paths=10_000,
                ask_price=20.5,
                seed=42,
            )
            lsm_otm = pricer.price_american_lsm(
                spot=130.0,
                strike=100.0,
                dte_years=30.0 / 365.0,
                risk_free_rate=0.045,
                iv=0.35,
                option_type='put',
                steps=10,
                paths=10_000,
                ask_price=0.50,
                seed=42,
            )
            itm_pop = float(lsm_itm.pop)
            otm_pop = float(lsm_otm.pop)
        except ModuleNotFoundError:
            import subprocess
            gpu_py = Path(r"C:\pinokio\api\stable-diffusion-webui-forge\app\venv\Scripts\python.exe")
            self.assertTrue(gpu_py.exists(), "GPU Python interpreter not found")
            out = subprocess.check_output([
                str(gpu_py), "-c",
                "import json; from Options_Trading_Campaign.gpu_options_pricer import GPUOptionsPricer; "
                "p = GPUOptionsPricer(); "
                "mc = p.price_monte_carlo(spot=100.0, strike=105.0, dte_years=14.0/365.0, risk_free_rate=0.045, iv=0.80, option_type='call', paths=20000, model='merton', steps=10, ask_price=1.25, seed=42); "
                "itm = p.price_american_lsm(spot=80.0, strike=100.0, dte_years=30.0/365.0, risk_free_rate=0.045, iv=0.35, option_type='put', steps=10, paths=10000, ask_price=20.5, seed=42); "
                "otm = p.price_american_lsm(spot=130.0, strike=100.0, dte_years=30.0/365.0, risk_free_rate=0.045, iv=0.35, option_type='put', steps=10, paths=10000, ask_price=0.50, seed=42); "
                "print(json.dumps({'cvar_99': float(mc.cvar_99), 'itm_pop': float(itm.pop), 'otm_pop': float(otm.pop)}))"
            ], cwd=str(Path(__file__).resolve().parent.parent), text=True)
            data = json.loads(out.strip().splitlines()[-1])
            cvar_99 = data['cvar_99']
            itm_pop = data['itm_pop']
            otm_pop = data['otm_pop']
        self.assertGreater(cvar_99, 0.0)
        self.assertLessEqual(cvar_99, 125.0 + 1e-4)
        self.assertGreater(itm_pop, otm_pop)
        self.assertLess(otm_pop, 0.25)

    def test_stage6_readonly_ledger_and_stage7_external_flow_and_rpnl(self):
        # Stage 6: readonly Ledger opens with ?mode=ro and prevents writes
        rw_ledger = Ledger(self.root / 'database/control.db')
        rw_ledger.set('test_key', {'hello': 'world'})
        ro_ledger = Ledger(self.root / 'database/control.db', readonly=True)
        self.assertEqual(ro_ledger.get('test_key'), {'hello': 'world'})
        with self.assertRaises(sqlite3.OperationalError):
            ro_ledger.set('test_key', {'write': 'blocked'})

        # Stage 6C: render_portfolio_widget uses dynamic baseline label and _collect_workflow_metrics reads fill_price/limit_price
        import glance.campaign_telemetry_server as cts
        html_pw = cts.render_portfolio_widget()
        self.assertNotIn('VS. $3,409.04 BASELINE', html_pw)
        wf_metrics = cts._collect_workflow_metrics()
        self.assertNotIn('NFLX $63.00P', wf_metrics.get('active_opt_summary', ''))
        self.assertTrue(
            'Closed @ $' in wf_metrics.get('active_opt_summary', '')
            or 'Δ)' in wf_metrics.get('active_opt_summary', '')
        )

        # Stage 7A: detect_external_flow detects brokerage ACH deposits/withdrawals even when T+1 unsettled_funds clears
        prev_acct = {
            'observed_at': '2026-11-06T14:00:00+00:00',
            'equity': 3200.0,
            'cash': 200.0,
            'unsettled_funds': 1500.0,
            'positions': {'SOFI': {'quantity': 10.0}},
            'option_positions': {},
        }
        curr_acct_ach = {
            'observed_at': '2026-11-06T14:01:00+00:00',
            'equity': 3700.0,
            'cash': 700.0,
            'unsettled_funds': 0.0,
            'positions': {'SOFI': {'quantity': 10.0}},
            'option_positions': {},
        }
        curr_acct_t1_reclass = {
            'observed_at': '2026-11-06T14:01:00+00:00',
            'equity': 3200.0,
            'cash': 1700.0,
            'unsettled_funds': 0.0,
            'positions': {'SOFI': {'quantity': 10.0}},
            'option_positions': {},
        }
        curr_acct_quote_spike = {
            'observed_at': '2026-11-06T14:01:00+00:00',
            'equity': 3700.0,
            'cash': 200.0,
            'unsettled_funds': 1500.0,
            'positions': {'SOFI': {'quantity': 10.0}},
            'option_positions': {},
        }
        self.assertAlmostEqual(detect_external_flow(prev_acct, curr_acct_ach), 500.0)
        self.assertAlmostEqual(detect_external_flow(prev_acct, curr_acct_t1_reclass), 0.0)
        self.assertAlmostEqual(detect_external_flow(prev_acct, curr_acct_quote_spike), 0.0)
        # Equity order with last_transaction_at (and updated_at=None) or matching fill notional must veto inferred flow
        rh_eq_order = {
            'id': '6af1a7fe',
            'state': 'filled',
            'symbol': 'SOFI',
            'side': 'sell',
            'quantity': '10.0',
            'average_price': '50.00',
            'updated_at': None,
            'created_at': '2026-11-06T14:00:15Z',
            'last_transaction_at': '2026-11-06T14:00:55Z',
        }
        self.assertAlmostEqual(detect_external_flow(prev_acct, curr_acct_ach, recent_orders=[rh_eq_order]), 0.0)
        self.assertAlmostEqual(detect_external_flow(prev_acct, curr_acct_ach, unresolved_intents=[{'ref_id': 'r1'}]), 0.0)
        # Python 3.10 variable-precision fractional seconds (1, 2, 5, 9 digits) must parse cleanly
        for ts_var in ('2026-11-06T14:00:55.9Z', '2026-11-06T14:00:55.44Z', '2026-11-06T14:00:55.24935Z', '2026-11-06T14:00:55.959301053Z'):
            ord_var = {**rh_eq_order, 'average_price': '1.00', 'last_transaction_at': ts_var, 'created_at': ts_var}
            self.assertAlmostEqual(detect_external_flow(prev_acct, curr_acct_ach, recent_orders=[ord_var]), 0.0)

        # Stage 7B: reconcile_legacy_records extracts broker_realized_pnl from broker_response.total_returns
        ctrl = self._make_controller()
        ctrl.ledger.set('broker_realized_pnl', {
            'at': '2026-11-06T14:00:00+00:00',
            'span': 'month',
            'broker_response': {'total_returns': '-1039.87'},
            'broker_response_all': {'total_returns': '-812.40'},
        })
        tm_db = self.root / 'database/trading_memory.db'
        with sqlite3.connect(tm_db) as mconn:
            mconn.execute("CREATE TABLE trades (order_id TEXT PRIMARY KEY, symbol TEXT, side TEXT, quantity REAL, price REAL, order_type TEXT, status TEXT, catalyst_rationale TEXT, created_at TEXT, average_cost REAL, realized_pnl REAL)")
            mconn.execute("CREATE TABLE options_trades (order_id TEXT PRIMARY KEY, status TEXT, realized_pnl REAL)")
            mconn.commit()
        ctrl.reconcile_legacy_records([], [])
        pnl_rec = ctrl.ledger.get('pnl_reconciliation')
        self.assertIsNotNone(pnl_rec)
        self.assertAlmostEqual(pnl_rec['broker_realized_pnl'], -1039.87)
        self.assertAlmostEqual(pnl_rec['broker_realized_pnl_month'], -1039.87)
        self.assertAlmostEqual(pnl_rec['broker_realized_pnl_all'], -812.40)


if __name__ == '__main__':
    unittest.main()
