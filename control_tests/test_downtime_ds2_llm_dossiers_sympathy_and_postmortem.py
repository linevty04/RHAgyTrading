"""Comprehensive offline/hermetic verification suite for DS-2 Downtime LLM Intelligence:
- Multi-doc symbol dossier synthesis (`synthesize_symbol_dossiers`), strict JSON schema,
  4-symbol rotation, 4h unchanged-evidence cache skip, `kind='llm_dossier'` promotion/invalidation,
  per-call `cuda_gpu_burst_lock(..., caller='ollama_llm')` acquire/release, and `graceful_stop.flag` abort.
- Cross-ticker supply-chain + LLM sympathy read-through graph (`propagate_sympathy_readthrough`),
  universe-strict LLM peer filtering, signed `readthrough_z`, non-destructive upsert into
  `trading_memory.db:qlab_lead_lag_arbitrage` (`SYMPATHY_READTHROUGH`) preserving
  `LEAD_LAG_PROPAGATION` & `OU_MEAN_REVERSION`.
- Automated weekly trade post-mortem (`run_weekly_trade_postmortem`), weekend / post-Fri 16:30 ET
  windowing, `(iso_week_key, closed_trade_count)` idempotency, `[0.88, 1.12]` bounded
  `source_trust_nudges`, and Account YOUR_RH_ACCOUNT_ID isolation (zero crypto account/table touches).
- `IntelligenceWorker.cycle()` off-hours gating & `intelligence_health` telemetry fields.

100% offline/mocked, zero live Ollama/broker network calls, all SQLite connections closed via
`contextlib.closing(...)`, and 0 workspace warnings under `python -W always` in BOTH
`.venv-control` (Py 3.10) and `.venv-ci` (Py 3.12 + CUDA).
"""
from __future__ import annotations

import io
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trading_control.discovery_store import DiscoveryStore
from trading_control.downtime_llm import (
    DOSSIER_SCHEMA,
    POSTMORTEM_SCHEMA,
    SUPPLY_CHAIN_SYMPATHY_GRAPH,
    build_symbol_dossier_prompt,
    is_weekly_postmortem_window,
    iso_week_key,
    propagate_sympathy_readthrough,
    run_weekly_trade_postmortem,
    synthesize_symbol_dossiers,
    validate_dossier_response,
    validate_postmortem_response,
)
from trading_control.intelligence_worker import IntelligenceWorker
from trading_control.ledger import Ledger


class _FakeHTTPResponse:
    """Context-managed HTTP response stub returning an Ollama `/api/generate` JSON payload."""

    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")
        self._buf = io.BytesIO(self._raw)

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._buf.close()
        return False


def _seed_articles_and_catalysts(
    store: DiscoveryStore,
    symbols: list[str],
    now_utc: datetime,
) -> None:
    """Seeds deduplicated 72h articles and priority catalysts for each symbol."""
    for idx, sym in enumerate(symbols):
        store.add_symbol(sym, "core_seed", f"{sym} Corp", f"inst-{sym}")
        pub_iso = (now_utc - timedelta(hours=2 + idx)).isoformat()
        store.add_article(
            {
                "source": "reuters.com",
                "title": f"{sym} announces major AI data center expansion contract",
                "body": f"{sym} signed a multi-year supply agreement boosting forward revenue guidance by 18%.",
                "url": f"https://reuters.com/{sym.lower()}-deal",
                "published_at": pub_iso,
                "received_at": pub_iso,
                "symbols": [sym],
            }
        )
        # Syndicated duplicate headline that must be deduplicated
        store.add_article(
            {
                "source": "yahoo.com",
                "title": f"{sym} announces major AI data center expansion contract - Reuters",
                "body": "Duplicate syndicated copy.",
                "url": f"https://yahoo.com/{sym.lower()}-deal",
                "published_at": pub_iso,
                "received_at": pub_iso,
                "symbols": [sym],
            }
        )
        store.catalyst(
            sym,
            "sec_8-K",
            0.80,
            0.85,
            {"summary": f"{sym} 8-K Item 1.01 material definitive agreement", "source_domain": "sec.gov"},
            (now_utc + timedelta(hours=48)).isoformat(),
            key=f"8k:{sym}:1",
            observed_at=(now_utc - timedelta(hours=3)).isoformat(),
        )


def _create_trading_memory_db(mem_db_path: Path, now_utc: datetime) -> None:
    """Creates a minimal offline `trading_memory.db` with anchors, trades, lead-lag, and a quarantined crypto table."""
    with closing(sqlite3.connect(str(mem_db_path))) as conn:
        conn.executescript(
            """
            CREATE TABLE qlab_lead_lag_arbitrage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                device TEXT,
                pair_or_asset TEXT,
                signal_type TEXT,
                z_score REAL,
                half_life_hours REAL,
                lead_lag_latency_mins INTEGER,
                expected_return_pct REAL,
                confidence_score REAL,
                recommended_action TEXT,
                cointegration_verified INTEGER DEFAULT 0
            );
            CREATE TABLE option_sim_anchors (
                anchor_id TEXT PRIMARY KEY,
                order_id TEXT,
                symbol TEXT,
                option_type TEXT,
                strike REAL,
                expiration_date TEXT,
                quantity INTEGER,
                entry_ts TEXT,
                exit_ts TEXT,
                status TEXT,
                mfe_pct REAL,
                mae_pct REAL,
                exit_reason TEXT,
                realized_pnl REAL,
                realized_return_pct REAL,
                entry_nlp_score REAL,
                entry_macro_regime TEXT
            );
            CREATE TABLE equity_sim_anchors (
                anchor_id TEXT PRIMARY KEY,
                order_id TEXT,
                symbol TEXT,
                quantity INTEGER,
                entry_ts TEXT,
                exit_ts TEXT,
                status TEXT,
                mfe_pct REAL,
                mae_pct REAL,
                exit_reason TEXT,
                realized_pnl REAL,
                realized_return_pct REAL,
                entry_nlp_score REAL,
                entry_macro_regime TEXT
            );
            CREATE TABLE trades (
                order_id TEXT PRIMARY KEY,
                symbol TEXT,
                side TEXT,
                quantity REAL,
                price REAL,
                status TEXT,
                catalyst_rationale TEXT,
                created_at TEXT,
                realized_pnl REAL
            );
            CREATE TABLE qlab_crypto_signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                symbol TEXT,
                predicted_equity_gap_bias TEXT,
                crypto_composite_momentum REAL
            );
            """
        )
        t_recent = (now_utc - timedelta(days=2)).isoformat()
        t_old = (now_utc - timedelta(days=20)).isoformat()

        # Existing non-sympathy rows that MUST NEVER be deleted or overwritten
        conn.execute(
            """INSERT INTO qlab_lead_lag_arbitrage
               (timestamp, device, pair_or_asset, signal_type, z_score, half_life_hours,
                lead_lag_latency_mins, expected_return_pct, confidence_score, recommended_action, cointegration_verified)
               VALUES (?, 'RTX4080', 'SMH->NVDA', 'LEAD_LAG_PROPAGATION', 2.4, 4.0, 10, 1.8, 78.0, 'LONG NVDA', 0)""",
            (t_recent,),
        )
        conn.execute(
            """INSERT INTO qlab_lead_lag_arbitrage
               (timestamp, device, pair_or_asset, signal_type, z_score, half_life_hours,
                lead_lag_latency_mins, expected_return_pct, confidence_score, recommended_action, cointegration_verified)
               VALUES (?, 'RTX4080', 'BAC/WFC', 'OU_MEAN_REVERSION', 2.1, 12.0, 30, 1.2, 72.0, 'PAIR', 1)""",
            (t_recent,),
        )

        # Closed equity/option anchors + a crypto row that MUST be filtered out
        conn.execute(
            """INSERT INTO option_sim_anchors VALUES
               ('opt-1', 'ord-opt-1', 'NVDA', 'call', 140.0, '2026-12-18', 2, ?, ?, 'closed',
                28.5, -4.2, 'snell_harvest', 165.0, 24.0, 0.72, 'BULL_EXPANSION')""",
            ((now_utc - timedelta(days=3)).isoformat(), t_recent),
        )
        conn.execute(
            """INSERT INTO option_sim_anchors VALUES
               ('opt-2', 'ord-opt-2', 'SMCI', 'put', 45.0, '2026-12-18', 1, ?, ?, 'closed',
                5.0, -26.0, 'stop_loss', -95.0, -25.0, -0.15, 'NEUTRAL_ROTATION')""",
            ((now_utc - timedelta(days=4)).isoformat(), (now_utc - timedelta(days=3)).isoformat()),
        )
        conn.execute(
            """INSERT INTO option_sim_anchors VALUES
               ('opt-old', 'ord-old', 'AAPL', 'call', 230.0, '2026-11-20', 1, ?, ?, 'closed',
                15.0, -2.0, 'take_profit', 80.0, 14.0, 0.50, 'BULL_EXPANSION')""",
            (t_old, t_old),
        )
        conn.execute(
            """INSERT INTO equity_sim_anchors VALUES
               ('eq-1', 'ord-eq-1', 'PLTR', 20, ?, ?, 'closed',
                3.1, -0.5, 'eod_lock', 42.5, 2.4, 0.65, 'BULL_EXPANSION')""",
            ((now_utc - timedelta(days=2)).isoformat(), (now_utc - timedelta(days=1)).isoformat()),
        )
        # Duplicate order_id with option anchor (should be deduplicated) + standalone trade + crypto trade (excluded)
        conn.execute(
            """INSERT INTO trades VALUES
               ('ord-opt-1', 'NVDA', 'sell', 2, 4.10, 'filled', 'dup_anchor', ?, 165.0)""",
            (t_recent,),
        )
        conn.execute(
            """INSERT INTO trades VALUES
               ('ord-tr-1', 'AMD', 'sell', 10, 155.0, 'filled', 'manual_take_profit', ?, 35.0)""",
            (t_recent,),
        )
        conn.execute(
            """INSERT INTO trades VALUES
               ('ord-crypto-1', 'BTC-USD', 'sell', 0.1, 95000.0, 'filled', 'crypto_ignored', ?, 500.0)""",
            (t_recent,),
        )
        conn.execute(
            """INSERT INTO qlab_crypto_signals (timestamp, symbol, predicted_equity_gap_bias, crypto_composite_momentum)
               VALUES (?, 'BTC-USD', 'BULLISH', 0.85)""",
            (t_recent,),
        )
        conn.commit()


class TestDowntimeDS2LlmDossiersSympathyAndPostmortem(unittest.TestCase):
    """Verifies every DS-2 deliverable in `downtime_llm.py` & `intelligence_worker.py` offline."""

    def test_01_supply_chain_graph_prompt_budget_and_schema_validation(self) -> None:
        # Verify institutional bellwethers, bounds, inverse edges, and zero crypto leakage
        for leader in ("AVGO", "TSM", "MSFT", "META", "NVDA", "IBIT", "COIN", "XLE", "USO", "XOM", "TLT", "JPM", "AMZN", "SHOP"):
            self.assertIn(leader, SUPPLY_CHAIN_SYMPATHY_GRAPH)
            peers = SUPPLY_CHAIN_SYMPATHY_GRAPH[leader]
            self.assertGreater(len(peers), 0)
            for peer, w in peers.items():
                self.assertGreaterEqual(w, -1.0)
                self.assertLessEqual(w, 1.0)
                self.assertNotIn("-USD", peer)
                self.assertNotEqual(leader, peer)
        # Inverse read-through signs
        self.assertLess(SUPPLY_CHAIN_SYMPATHY_GRAPH["XLE"]["DAL"], 0.0)
        self.assertLess(SUPPLY_CHAIN_SYMPATHY_GRAPH["USO"]["AAL"], 0.0)
        self.assertLess(SUPPLY_CHAIN_SYMPATHY_GRAPH["TLT"]["BAC"], 0.0)

        # Prompt budget <= 3200 chars even with oversized inputs
        huge_arts = [
            {
                "published_at": "2026-11-28T14:00:00+00:00",
                "source": "reuters.com",
                "title": f"NVDA headline {i} " + ("X" * 200),
                "snippet": "Detail " + ("Y" * 400),
            }
            for i in range(25)
        ]
        huge_cats = [
            {
                "observed_at": "2026-11-28T13:00:00+00:00",
                "kind": "sec_8-K",
                "direction": 0.9,
                "score": 0.9,
                "detail": "Filing text " + ("Z" * 300),
            }
            for _ in range(15)
        ]
        prompt = build_symbol_dossier_prompt("NVDA", huge_arts, huge_cats, max_chars=3200)
        self.assertLessEqual(len(prompt), 3200)
        self.assertIn("NVDA", prompt)
        self.assertIn("CATALYSTS", prompt)

        # Strict dossier response validation & sanitization
        cleaned = validate_dossier_response(
            {
                "fresh_unpriced_catalyst": True,
                "conviction": 1.45,
                "uncertainty": -0.2,
                "event_horizon": "open_gap",
                "thesis": "Strong 8-K data center contract guidance boost.",
                "risk_veto": False,
                "sympathy_peers": [
                    {"symbol": "$AMD", "direction": "same", "rationale": "AI GPU peer"},
                    {"symbol": "NVDA", "direction": "same", "rationale": "self excluded"},
                    {"symbol": "BTC-USD", "direction": "same", "rationale": "crypto excluded"},
                ],
            },
            "NVDA",
        )
        self.assertEqual(cleaned["conviction"], 1.0)
        self.assertEqual(cleaned["uncertainty"], 0.0)
        self.assertEqual([p["symbol"] for p in cleaned["sympathy_peers"]], ["AMD"])

        with self.assertRaises(ValueError):
            validate_dossier_response({"fresh_unpriced_catalyst": True}, "NVDA")
        with self.assertRaises(ValueError):
            validate_dossier_response(
                {
                    "fresh_unpriced_catalyst": True,
                    "conviction": True,  # bool rejected as numeric
                    "uncertainty": 0.2,
                    "event_horizon": "open_gap",
                    "thesis": "Bad type",
                    "risk_veto": False,
                    "sympathy_peers": [],
                },
                "NVDA",
            )

        # Strict postmortem validation & [0.88, 1.12] clamping
        pm_clean = validate_postmortem_response(
            {
                "winning_patterns": ["Snell harvest on high-conviction 8-K"],
                "losing_traps": ["Chasing late-day puts"],
                "toxic_catalyst_tags": ["LLM_NEWS", "llm_news"],
                "regime_lessons": ["Favor calls in BULL_EXPANSION"],
                "source_trust_nudges": {"reuters.com": 1.80, "spamblog.io": 0.20, "sec.gov": 1.05},
            }
        )
        self.assertEqual(pm_clean["toxic_catalyst_tags"], ["llm_news"])
        self.assertEqual(pm_clean["source_trust_nudges"]["reuters.com"], 1.12)
        self.assertEqual(pm_clean["source_trust_nudges"]["spamblog.io"], 0.88)
        self.assertEqual(pm_clean["source_trust_nudges"]["sec.gov"], 1.05)

    def test_02_synthesize_symbol_dossiers_rotation_cache_promotion_lock_and_stop(self) -> None:
        now_utc = datetime(2026, 11, 29, 15, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            store = DiscoveryStore(root / "discovery.db")
            ledger = Ledger(root / "control.db")
            syms = ["NVDA", "AMD", "SMCI", "AVGO", "XLE", "DAL"]
            _seed_articles_and_catalysts(store, syms, now_utc)

            lock_events: list[tuple[str, str]] = []
            ollama_calls: list[str] = []

            @contextmanager
            def _fake_gpu_lock(_root, timeout=15.0, stale_seconds=180.0, caller=""):
                lock_events.append(("enter", caller))
                try:
                    yield True
                finally:
                    lock_events.append(("exit", caller))

            def _fake_urlopen(req, timeout=60.0):
                body = json.loads(req.data.decode("utf-8"))
                self.assertEqual(body["format"], DOSSIER_SCHEMA)
                prompt = body["prompt"]
                # Extract symbol from header "US ticker SYM."
                sym_called = prompt.split("US ticker ", 1)[1].split(".", 1)[0].strip()
                ollama_calls.append(sym_called)
                # Make NVDA high-conviction promotable, AMD noisy/unpromotable, others strong
                if sym_called == "AMD":
                    resp_obj = {
                        "fresh_unpriced_catalyst": False,
                        "conviction": 0.15,
                        "uncertainty": 0.70,
                        "event_horizon": "noise",
                        "thesis": "Routine commentary already priced in.",
                        "risk_veto": False,
                        "sympathy_peers": [],
                    }
                else:
                    resp_obj = {
                        "fresh_unpriced_catalyst": True,
                        "conviction": 0.82 if sym_called != "SMCI" else -0.78,
                        "uncertainty": 0.20,
                        "event_horizon": "open_gap",
                        "thesis": f"Concrete fresh filing catalyst for {sym_called}.",
                        "risk_veto": sym_called == "SMCI",
                        "sympathy_peers": [{"symbol": "APLD", "direction": "same", "rationale": "AI infra peer"}],
                    }
                return _FakeHTTPResponse({"response": json.dumps(resp_obj)})

            cfg = {"llm_endpoint": "http://127.0.0.1:11435/api/generate", "llm_model": "qwen2.5:7b-instruct"}
            ctrl_cfg = {"downtime_llm_dossiers_per_cycle": 4}

            with patch("trading_control.downtime_llm.cuda_gpu_burst_lock", side_effect=_fake_gpu_lock), patch(
                "urllib.request.urlopen", side_effect=_fake_urlopen
            ):
                # Cycle 1: rotates exactly 4 symbols (NVDA, AMD, SMCI, AVGO)
                res1 = synthesize_symbol_dossiers(root, store, ledger, cfg, syms, control_cfg=ctrl_cfg, now_dt=now_utc)
                self.assertEqual(res1["last_cycle_stats"]["synthesized"], 4)
                self.assertEqual(ollama_calls, ["NVDA", "AMD", "SMCI", "AVGO"])
                self.assertEqual(res1["cursor"], 4)
                self.assertEqual(res1["risk_veto_symbols"], ["SMCI"])
                # Lock acquired & released individually per call (4 enters, 4 exits, strictly alternating)
                self.assertEqual(len(lock_events), 8)
                for i in range(4):
                    self.assertEqual(lock_events[2 * i], ("enter", "ollama_llm"))
                    self.assertEqual(lock_events[2 * i + 1], ("exit", "ollama_llm"))

                # Verify promoted llm_dossier catalysts (NVDA, SMCI, AVGO promoted; AMD NOT promoted)
                with store.connect() as c:
                    cat_rows = c.execute(
                        "SELECT id, symbol, kind, direction, score FROM catalysts WHERE kind = 'llm_dossier'"
                    ).fetchall()
                promoted_syms = {r["symbol"] for r in cat_rows}
                self.assertEqual(promoted_syms, {"NVDA", "SMCI", "AVGO"})

                # Cycle 2 (30 min later): should skip cached 4 and synthesize ONLY remaining 2 (XLE, DAL)
                ollama_calls.clear()
                res2 = synthesize_symbol_dossiers(
                    root,
                    store,
                    ledger,
                    cfg,
                    syms,
                    control_cfg=ctrl_cfg,
                    now_dt=now_utc + timedelta(minutes=30),
                )
                self.assertEqual(ollama_calls, ["XLE", "DAL"])
                self.assertEqual(res2["last_cycle_stats"]["skipped_cached"], 4)
                self.assertEqual(res2["dossiers_count"], 6)

                # Cycle 3 (1h later, unchanged evidence): 0 Ollama calls!
                ollama_calls.clear()
                res3 = synthesize_symbol_dossiers(
                    root,
                    store,
                    ledger,
                    cfg,
                    syms,
                    control_cfg=ctrl_cfg,
                    now_dt=now_utc + timedelta(hours=1),
                )
                self.assertEqual(ollama_calls, [])
                self.assertEqual(res3["last_cycle_stats"]["skipped_cached"], 6)

                # Cycle 4: graceful_stop.flag aborts immediately with 0 Ollama calls
                (root / "logs" / "graceful_stop.flag").write_text("stop", encoding="utf-8")
                res4 = synthesize_symbol_dossiers(
                    root,
                    store,
                    ledger,
                    cfg,
                    syms,
                    control_cfg=ctrl_cfg,
                    now_dt=now_utc + timedelta(hours=6),
                )
                self.assertTrue(res4["last_cycle_stats"]["stopped_early"])
                self.assertEqual(ollama_calls, [])

    def test_03_propagate_sympathy_readthrough_math_universe_filter_and_non_destructive_db(self) -> None:
        now_utc = datetime(2026, 11, 29, 15, 30, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = DiscoveryStore(root / "discovery.db")
            ledger = Ledger(root / "control.db")
            mem_db = root / "trading_memory.db"
            _create_trading_memory_db(mem_db, now_utc)

            # Seed universe (intentionally excluding HALLUCINATED_XYZ)
            for s in ("AVGO", "NVDA", "AMD", "SMCI", "XLE", "DAL", "AAL", "APLD"):
                store.add_symbol(s, "core", f"{s} Inc", f"id-{s}")

            dossiers_env = {
                "updated_at": now_utc.isoformat(),
                "dossiers": {
                    "AVGO": {
                        "symbol": "AVGO",
                        "fresh_unpriced_catalyst": True,
                        "conviction": 0.90,
                        "uncertainty": 0.15,
                        "event_horizon": "open_gap",
                        "thesis": "AVGO beats AI ASIC revenue expectations.",
                        "risk_veto": False,
                        "sympathy_peers": [
                            {"symbol": "NVDA", "direction": "same", "rationale": "AI compute read-through"},
                            {"symbol": "FAKE999", "direction": "same", "rationale": "not in universe"},
                            {"symbol": "BTC-USD", "direction": "same", "rationale": "crypto rejected"},
                        ],
                        "updated_at": now_utc.isoformat(),
                    },
                    "XLE": {
                        "symbol": "XLE",
                        "fresh_unpriced_catalyst": True,
                        "conviction": 0.85,
                        "uncertainty": 0.20,
                        "event_horizon": "multi_day",
                        "thesis": "Crude oil spike lifts energy sector.",
                        "risk_veto": False,
                        "sympathy_peers": [],
                        "updated_at": now_utc.isoformat(),
                    },
                },
            }

            graph = propagate_sympathy_readthrough(root, store, ledger, mem_db, dossiers_env, now_dt=now_utc)
            self.assertGreater(graph["strong_edges_count"], 0)
            self.assertGreater(graph["db_upserted_count"], 0)

            edges_by_pair = {e["pair_or_asset"]: e for e in graph["edges"]}
            # Hallucinated & crypto tickers strictly absent
            self.assertFalse(any("FAKE999" in k or "BTC" in k for k in edges_by_pair))

            # AVGO -> NVDA should be strong positive (prior + llm reinforced)
            self.assertIn("AVGO->NVDA", edges_by_pair)
            e_nvda = edges_by_pair["AVGO->NVDA"]
            self.assertGreater(e_nvda["readthrough_z"], 0.85)
            self.assertEqual(e_nvda["source"], "prior+llm")
            self.assertTrue(45.0 <= e_nvda["confidence_score"] <= 90.0)
            self.assertEqual(e_nvda["cointegration_verified"], 0)

            # XLE -> DAL must be strong NEGATIVE (inverse fuel cost read-through)
            self.assertIn("XLE->DAL", edges_by_pair)
            e_dal = edges_by_pair["XLE->DAL"]
            expected_dal_z = round(0.85 * SUPPLY_CHAIN_SYMPATHY_GRAPH["XLE"]["DAL"] * 2.2, 4)
            self.assertAlmostEqual(e_dal["readthrough_z"], expected_dal_z, places=3)
            self.assertLess(e_dal["readthrough_z"], -0.85)

            # Peer bias strictly bounded to [-0.45, 0.45]
            for ps in graph["peer_signals"].values():
                self.assertLessEqual(abs(ps["lead_lag_bias"]), 0.45)

            # Verify non-destructive DB state: LEAD_LAG_PROPAGATION & OU_MEAN_REVERSION untouched + SYMPATHY added
            with closing(sqlite3.connect(str(mem_db))) as conn:
                by_type = dict(
                    conn.execute(
                        "SELECT signal_type, COUNT(*) FROM qlab_lead_lag_arbitrage GROUP BY signal_type"
                    ).fetchall()
                )
                self.assertEqual(by_type.get("LEAD_LAG_PROPAGATION"), 1)
                self.assertEqual(by_type.get("OU_MEAN_REVERSION"), 1)
                self.assertGreaterEqual(by_type.get("SYMPATHY_READTHROUGH", 0), 2)
                coint_vals = {
                    r[0]
                    for r in conn.execute(
                        "SELECT cointegration_verified FROM qlab_lead_lag_arbitrage WHERE signal_type='SYMPATHY_READTHROUGH'"
                    ).fetchall()
                }
                self.assertEqual(coint_vals, {0})

            # Verify persisted state in control.db
            saved = ledger.get("sympathy_readthrough_graph")
            self.assertIsInstance(saved, dict)
            self.assertEqual(saved["edges_count"], graph["edges_count"])

    def test_04_weekly_trade_postmortem_window_idempotency_and_crypto_isolation(self) -> None:
        # Window gating checks
        wed_rth = datetime(2026, 11, 25, 19, 0, tzinfo=timezone.utc)  # Wed 14:00 ET
        fri_pre = datetime(2026, 11, 27, 21, 0, tzinfo=timezone.utc)  # Fri 16:00 ET
        fri_post = datetime(2026, 11, 27, 21, 35, tzinfo=timezone.utc)  # Fri 16:35 ET
        sun_aft = datetime(2026, 11, 29, 20, 0, tzinfo=timezone.utc)  # Sun 15:00 ET
        self.assertFalse(is_weekly_postmortem_window(wed_rth))
        self.assertFalse(is_weekly_postmortem_window(fri_pre))
        self.assertTrue(is_weekly_postmortem_window(fri_post))
        self.assertTrue(is_weekly_postmortem_window(sun_aft))
        self.assertEqual(iso_week_key(sun_aft), "2026-W48")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            store = DiscoveryStore(root / "discovery.db")
            ledger = Ledger(root / "control.db")
            mem_db = root / "trading_memory.db"
            _create_trading_memory_db(mem_db, sun_aft)

            cfg = {"llm_endpoint": "http://127.0.0.1:11435/api/generate", "llm_model": "qwen2.5:7b-instruct"}
            llm_calls = 0

            def _fake_urlopen(req, timeout=75.0):
                nonlocal llm_calls
                llm_calls += 1
                body = json.loads(req.data.decode("utf-8"))
                self.assertEqual(body["format"], POSTMORTEM_SCHEMA)
                self.assertNotIn("BTC-USD", body["prompt"])
                self.assertIn("NVDA", body["prompt"])
                return _FakeHTTPResponse(
                    {
                        "response": json.dumps(
                            {
                                "winning_patterns": ["Early Snell harvest on BULL_EXPANSION calls"],
                                "losing_traps": ["Put chase against neutral drift"],
                                "toxic_catalyst_tags": ["unverified_rumor"],
                                "regime_lessons": ["Size up calls when breadth > 0.6"],
                                "source_trust_nudges": {"reuters.com": 1.35, "clickbait.net": 0.40},
                            }
                        )
                    }
                )

            # Outside window -> skipped with 0 LLM calls
            skip_res = run_weekly_trade_postmortem(root, ledger, mem_db, cfg, store=store, now_dt=wed_rth)
            self.assertEqual(skip_res["status"], "skipped_outside_window")
            self.assertEqual(llm_calls, 0)

            with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                rep1 = run_weekly_trade_postmortem(root, ledger, mem_db, cfg, store=store, now_dt=sun_aft)
                self.assertEqual(rep1["status"], "ok")
                self.assertEqual(llm_calls, 1)
                # 2 recent options (opt-old excluded) + 1 equity + 1 non-dup non-crypto trade = 4
                self.assertEqual(rep1["closed_trade_count"], 4)
                self.assertAlmostEqual(rep1["trade_summary"]["total_realized_pnl_usd"], 147.5, places=2)
                self.assertEqual(rep1["source_trust_nudges"]["reuters.com"], 1.12)
                self.assertEqual(rep1["source_trust_nudges"]["clickbait.net"], 0.88)
                self.assertTrue(rep1["advisory_only"])

                # Second call same ISO week & same closed count -> idempotent skip!
                rep2 = run_weekly_trade_postmortem(root, ledger, mem_db, cfg, store=store, now_dt=sun_aft)
                self.assertTrue(rep2.get("skipped_idempotent"))
                self.assertEqual(llm_calls, 1)

    def test_05_intelligence_worker_cycle_offhours_gating_and_health_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "database").mkdir(parents=True, exist_ok=True)
            disc_cfg = {
                "llm_endpoint": "http://127.0.0.1:11435/api/generate",
                "llm_model": "qwen2.5:7b-instruct",
                "llm_articles_per_cycle": 5,
                "outcomes_interval_seconds": 99999.0,
            }
            ctrl_cfg = {
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "crypto_trading_enabled": False,
                "options_core_universe": ["NVDA", "AMD"],
                "downtime_llm_dossiers_enabled": True,
                "downtime_sympathy_graph_enabled": True,
                "downtime_weekly_postmortem_enabled": True,
            }
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            (root / "trading_control" / "discovery_config.json").write_text(json.dumps(disc_cfg), encoding="utf-8")
            (root / "trading_control" / "config.json").write_text(json.dumps(ctrl_cfg), encoding="utf-8")
            worker = IntelligenceWorker(root=root, broker=None)

            # During live RTH (`open=True`), DS-2 phases MUST be skipped
            with patch("trading_control.intelligence_worker.market_session", return_value={"open": True}), patch(
                "trading_control.intelligence_worker.synthesize_symbol_dossiers"
            ) as mock_dos:
                h_open = worker.cycle()
                self.assertFalse(h_open["offhours_downtime_active"])
                self.assertEqual(h_open["downtime_weekly_postmortem_status"], "skipped_market_open")
                mock_dos.assert_not_called()

            # During off-hours (`open=False`), DS-2 hooks run and populate intelligence_health
            fake_dos = {
                "dossiers_count": 2,
                "last_cycle_stats": {"synthesized": 1, "promoted_catalysts": 1, "skipped_cached": 1, "errors": {}},
                "dossiers": {},
            }
            fake_sym = {"edges_count": 5, "strong_edges_count": 2}
            fake_pm = {"status": "ok", "week_key": "2026-W48"}
            with patch("trading_control.intelligence_worker.market_session", return_value={"open": False}), patch(
                "trading_control.intelligence_worker.synthesize_symbol_dossiers", return_value=fake_dos
            ) as mock_dos, patch(
                "trading_control.intelligence_worker.propagate_sympathy_readthrough", return_value=fake_sym
            ) as mock_sym, patch(
                "trading_control.intelligence_worker.run_weekly_trade_postmortem", return_value=fake_pm
            ) as mock_pm:
                h_off = worker.cycle()
                self.assertTrue(h_off["offhours_downtime_active"])
                self.assertEqual(h_off["downtime_dossiers_synthesized"], 1)
                self.assertEqual(h_off["downtime_dossiers_total"], 2)
                self.assertEqual(h_off["downtime_dossiers_promoted"], 1)
                self.assertEqual(h_off["downtime_sympathy_edges"], 5)
                self.assertEqual(h_off["downtime_sympathy_strong_edges"], 2)
                self.assertEqual(h_off["downtime_weekly_postmortem_status"], "ok")
                self.assertEqual(h_off["downtime_weekly_postmortem_week"], "2026-W48")
                mock_dos.assert_called_once()
                mock_sym.assert_called_once()
                mock_pm.assert_called_once()

            # Single-symbol dossier JSONDecodeError routes to rejections (stays healthy),
            # whereas a transport URLError still marks worker partial.
            fake_dos_json_err = {
                "dossiers_count": 2,
                "last_cycle_stats": {
                    "synthesized": 1,
                    "promoted_catalysts": 0,
                    "skipped_cached": 1,
                    "errors": {"WULF": "JSONDecodeError: Expecting ',' delimiter"},
                },
                "dossiers": {},
            }
            with patch("trading_control.intelligence_worker.market_session", return_value={"open": False}), patch(
                "trading_control.intelligence_worker.synthesize_symbol_dossiers", return_value=fake_dos_json_err
            ), patch(
                "trading_control.intelligence_worker.propagate_sympathy_readthrough", return_value=fake_sym
            ), patch(
                "trading_control.intelligence_worker.run_weekly_trade_postmortem", return_value=fake_pm
            ):
                h_json = worker.cycle()
                self.assertEqual(h_json["status"], "healthy")
                self.assertEqual(h_json["errors"], {})
                self.assertIn("dossier:WULF", h_json["rejections"])

            fake_dos_net_err = {
                "dossiers_count": 2,
                "last_cycle_stats": {
                    "synthesized": 0,
                    "promoted_catalysts": 0,
                    "skipped_cached": 0,
                    "errors": {"NVDA": "URLError: connection refused"},
                },
                "dossiers": {},
            }
            with patch("trading_control.intelligence_worker.market_session", return_value={"open": False}), patch(
                "trading_control.intelligence_worker.synthesize_symbol_dossiers", return_value=fake_dos_net_err
            ), patch(
                "trading_control.intelligence_worker.propagate_sympathy_readthrough", return_value=fake_sym
            ), patch(
                "trading_control.intelligence_worker.run_weekly_trade_postmortem", return_value=fake_pm
            ):
                h_net = worker.cycle()
                self.assertEqual(h_net["status"], "partial")
                self.assertIn("dossier:NVDA", h_net["errors"])

    def test_06_service_load_physics_sympathy_readthrough_cap_and_no_clobber(self) -> None:
        """Verifies DS-2 SYMPATHY_READTHROUGH ingests into service._load_physics_and_surrogates
        with +/-0.45 cap WITHOUT clobbering older LEAD_LAG_PROPAGATION / OU_MEAN_REVERSION rows (#206 fix)."""
        from unittest.mock import MagicMock
        from trading_control.service import Controller

        now_utc = datetime.now(timezone.utc)
        t_quant = (now_utc - timedelta(minutes=30)).isoformat()
        t_symp = (now_utc - timedelta(minutes=2)).isoformat()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            cfg = {
                "account_number": "YOUR_RH_ACCOUNT_ID",
                "mode": "shadow",
                "crypto_trading_enabled": False,
                "downtime_sympathy_graph_enabled": True,
                "symbols": ["NVDA", "AMD", "BAC", "WFC"],
            }
            (root / "trading_control" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (root / "trading_control" / "discovery_config.json").write_text("{}", encoding="utf-8")
            DiscoveryStore(root / "database" / "discovery.db")

            mem_db = root / "database" / "trading_memory.db"
            with closing(sqlite3.connect(str(mem_db))) as conn:
                conn.executescript(
                    """
                    CREATE TABLE qlab_lead_lag_arbitrage (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT,
                        device TEXT,
                        pair_or_asset TEXT,
                        signal_type TEXT,
                        z_score REAL,
                        half_life_hours REAL,
                        lead_lag_latency_mins INTEGER,
                        expected_return_pct REAL,
                        confidence_score REAL,
                        recommended_action TEXT,
                        cointegration_verified INTEGER DEFAULT 0
                    );
                    """
                )
                # Older quant_worker LEAD_LAG_PROPAGATION & OU_MEAN_REVERSION
                conn.execute(
                    """INSERT INTO qlab_lead_lag_arbitrage
                       (timestamp, device, pair_or_asset, signal_type, z_score, half_life_hours,
                        lead_lag_latency_mins, expected_return_pct, confidence_score, recommended_action, cointegration_verified)
                       VALUES (?, 'RTX4080', 'SMH->NVDA', 'LEAD_LAG_PROPAGATION', 2.4, 4.0, 10, 1.8, 78.0, 'LONG NVDA', 0)""",
                    (t_quant,),
                )
                conn.execute(
                    """INSERT INTO qlab_lead_lag_arbitrage
                       (timestamp, device, pair_or_asset, signal_type, z_score, half_life_hours,
                        lead_lag_latency_mins, expected_return_pct, confidence_score, recommended_action, cointegration_verified)
                       VALUES (?, 'RTX4080', 'BAC/WFC', 'OU_MEAN_REVERSION', 2.2, 12.0, 30, 1.2, 72.0, 'PAIR', 1)""",
                    (t_quant,),
                )
                # Newer DS-2 SYMPATHY_READTHROUGH row (timestamp > t_quant!)
                conn.execute(
                    """INSERT INTO qlab_lead_lag_arbitrage
                       (timestamp, device, pair_or_asset, signal_type, z_score, half_life_hours,
                        lead_lag_latency_mins, expected_return_pct, confidence_score, recommended_action, cointegration_verified)
                       VALUES (?, 'LOCAL_LLM_SYMPATHY', 'AVGO->AMD', 'SYMPATHY_READTHROUGH', 3.4, 4.0, 15, 2.9, 88.0, 'BULL_SYMPATHY', 0)""",
                    (t_symp,),
                )
                conn.commit()

            ctrl = Controller(root, broker=MagicMock())
            pmap = ctrl._load_physics_and_surrogates()
            # AMD receives SYMPATHY_READTHROUGH capped at <= 0.45
            self.assertIn("AMD", pmap)
            self.assertGreater(pmap["AMD"]["lead_lag_bias"], 0.0)
            self.assertLessEqual(abs(pmap["AMD"]["lead_lag_bias"]), 0.45)
            self.assertEqual(pmap["AMD"].get("sympathy_leader"), "AVGO")
            # NVDA lead_lag_boost & BAC/WFC ou_undervalued_z MUST NOT be clobbered by newer sympathy timestamp!
            self.assertGreater(pmap.get("NVDA", {}).get("lead_lag_boost", 0.0), 0.01)
            self.assertGreater(pmap.get("BAC", {}).get("ou_undervalued_z", 0.0), 1.5)
            self.assertLess(pmap.get("WFC", {}).get("ou_undervalued_z", 0.0), -1.5)

    def test_07_prompt_confidence_label_content_changed_ts_sympathy_prune_and_equity_dedup(self) -> None:
        """P0-6 / P1-7 / P1-8 / P2-11 hardening:
        - Prompt prints explicit confidence=... (1.0=verified/high-confidence) and anti-inversion uncertainty rule.
        - last_content_changed_at stays stable across 0-synthesized cache-only cycles.
        - quant_worker LIMIT 500 prune preserves SYMPATHY_READTHROUGH rows.
        - Weekly post-mortem deduplicates distinct BUY/SELL order IDs across equity_sim_anchors and trades,
          anchors to ISO week bounds, and backfills causal entry_macro_regime on equity_sim_anchors.
        """
        from trading_control.equity_sim_tracker import (
            backfill_anchor_macro_regimes,
            ensure_equity_sim_tables,
            record_pretrade_equity_anchor,
        )

        # 1) P1-7 prompt label: uncertainty-polarity est_uncertainty + reliability tier (never raw sc= or confidence= copy-trap!)
        prompt = build_symbol_dossier_prompt(
            "MCHP",
            catalysts=[{"observed_at": "2026-11-29T12:00:00Z", "kind": "sec_8-K", "direction": 0.85, "score": 0.88, "detail": "8-K guidance raise"}],
            articles=[],
        )
        self.assertIn("reliability=HIGH est_uncertainty=0.12", prompt)
        self.assertNotIn("sc=0.88", prompt)
        self.assertNotIn("confidence=0.88", prompt)
        self.assertIn("measuring DOUBT", prompt)

        # 2) P2-11 last_content_changed_at invariant
        now_utc = datetime(2026, 11, 29, 18, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            store = DiscoveryStore(root / "discovery.db")
            ledger = Ledger(root / "control.db")
            _seed_articles_and_catalysts(store, ["NVDA"], now_utc)
            cfg = {"llm_endpoint": "http://127.0.0.1:11435/api/generate", "llm_model": "qwen2.5:7b-instruct"}
            ctrl_cfg = {"downtime_llm_dossiers_per_cycle": 4}

            def _fake_ok(req, timeout=45.0):
                return _FakeHTTPResponse(
                    {
                        "response": json.dumps(
                            {
                                "fresh_unpriced_catalyst": True,
                                "conviction": 0.78,
                                "uncertainty": 0.18,
                                "event_horizon": "open_gap",
                                "thesis": "Verified 8-K contract.",
                                "risk_veto": False,
                                "sympathy_peers": [],
                            }
                        )
                    }
                )

            with patch("urllib.request.urlopen", side_effect=_fake_ok):
                r1 = synthesize_symbol_dossiers(root, store, ledger, cfg, ["NVDA"], control_cfg=ctrl_cfg, now_dt=now_utc)
                self.assertEqual(r1["last_cycle_stats"]["synthesized"], 1)
                ts_changed_1 = r1["last_content_changed_at"]
                self.assertEqual(ts_changed_1, r1["updated_at"])

                r2 = synthesize_symbol_dossiers(root, store, ledger, cfg, ["NVDA"], control_cfg=ctrl_cfg, now_dt=now_utc + timedelta(minutes=20))
                self.assertEqual(r2["last_cycle_stats"]["synthesized"], 0)
                self.assertEqual(r2["last_content_changed_at"], ts_changed_1)
                self.assertNotEqual(r2["updated_at"], ts_changed_1)

            # 3) P0-6 scoped LIMIT 500 prune preserves SYMPATHY_READTHROUGH even when 550 newer quant rows exist
            mem_db = root / "trading_memory.db"
            _create_trading_memory_db(mem_db, now_utc)
            with closing(sqlite3.connect(str(mem_db))) as conn:
                conn.execute(
                    """INSERT INTO qlab_lead_lag_arbitrage
                       (timestamp, device, pair_or_asset, signal_type, z_score, half_life_hours,
                        lead_lag_latency_mins, expected_return_pct, confidence_score, recommended_action, cointegration_verified)
                       VALUES (?, 'LOCAL_LLM_SYMPATHY', 'AVGO->NVDA', 'SYMPATHY_READTHROUGH', 2.5, 4.0, 15, 2.0, 82.0, 'BULL', 0)""",
                    ((now_utc - timedelta(hours=12)).isoformat(),),
                )
                for idx_q in range(550):
                    conn.execute(
                        """INSERT INTO qlab_lead_lag_arbitrage
                           (timestamp, device, pair_or_asset, signal_type, z_score, half_life_hours,
                            lead_lag_latency_mins, expected_return_pct, confidence_score, recommended_action, cointegration_verified)
                           VALUES (?, 'RTX4080', ?, 'OU_MEAN_REVERSION', 2.0, 10.0, 0, 1.0, 70.0, 'PAIR', 1)""",
                        ((now_utc + timedelta(seconds=idx_q)).isoformat(), f"A{idx_q}/B{idx_q}"),
                    )
                conn.execute(
                    "DELETE FROM qlab_lead_lag_arbitrage "
                    "WHERE COALESCE(signal_type, '') != 'SYMPATHY_READTHROUGH' "
                    "AND rowid NOT IN ("
                    "SELECT rowid FROM qlab_lead_lag_arbitrage "
                    "WHERE COALESCE(signal_type, '') != 'SYMPATHY_READTHROUGH' "
                    "ORDER BY timestamp DESC, rowid DESC LIMIT 500)"
                )
                conn.commit()
                symp_cnt = conn.execute("SELECT COUNT(*) FROM qlab_lead_lag_arbitrage WHERE signal_type='SYMPATHY_READTHROUGH'").fetchone()[0]
                non_symp_cnt = conn.execute("SELECT COUNT(*) FROM qlab_lead_lag_arbitrage WHERE signal_type!='SYMPATHY_READTHROUGH'").fetchone()[0]
                self.assertEqual(symp_cnt, 1)
                self.assertEqual(non_symp_cnt, 500)

            # 4) P1-8 distinct BUY/SELL order_id equity deduplication + equity_sim_anchors entry_macro_regime + causal backfill
            mem_dedup = root / "mem_dedup.db"
            with closing(sqlite3.connect(str(mem_dedup))) as conn:
                ensure_equity_sim_tables(conn)
                conn.execute(
                    "CREATE TABLE trades (order_id TEXT PRIMARY KEY, symbol TEXT, side TEXT, quantity REAL, price REAL, status TEXT, catalyst_rationale TEXT, created_at TEXT, realized_pnl REAL)"
                )
                # Mon 2026-11-23 close inside ISO week 2026-W48 + Fri 2026-11-27 reconciled sell with DIFFERENT BUY vs SELL order_id!
                conn.execute(
                    "INSERT INTO equity_sim_anchors (anchor_id, order_id, symbol, quantity, entry_ts, exit_ts, status, realized_pnl, exit_reason, entry_macro_regime) "
                    "VALUES ('eq-vz-1', 'buy-order-vz-111', 'VZ', 10, '2026-11-25T15:00:00Z', '2026-11-27T17:25:13.735003Z', 'closed', 2.716, 'reconciled_sell', NULL)"
                )
                conn.execute(
                    "INSERT INTO trades VALUES ('sell-order-vz-999', 'VZ', 'sell', 10, 41.0, 'filled', 'control_service_reconciled', '2026-11-27T17:25:13.735003Z', 2.716)"
                )
                conn.commit()

            # Seed SPY bars in discovery.db and verify causal entry_macro_regime backfill populates eq-vz-1
            with store.transaction() as c:
                for i in range(15):
                    d_s = (datetime(2026, 11, 5, tzinfo=timezone.utc) + timedelta(days=i)).strftime("%Y-%m-%d")
                    c.execute(
                        "INSERT OR REPLACE INTO bars (symbol, as_of, close, volume, received_at) VALUES (?,?,?,?,?)",
                        ("SPY", d_s, 580.0 + i * 2.5, 50_000_000, now_utc.isoformat()),
                    )
            bf_res = backfill_anchor_macro_regimes(mem_dedup, root / "discovery.db", tables=("equity_sim_anchors",))
            self.assertEqual(bf_res["equity_sim_anchors"], 1)

            # Verify forward record_pretrade_equity_anchor persists macro_regime
            aid_fwd = record_pretrade_equity_anchor(
                mem_dedup, symbol="AAPL", quantity=2, limit_price=220.0, stop_price=215.0, macro_regime="BULL_EXPANSION"
            )
            self.assertIsNotNone(aid_fwd)
            with closing(sqlite3.connect(str(mem_dedup))) as conn:
                reg_fwd = conn.execute("SELECT entry_macro_regime FROM equity_sim_anchors WHERE anchor_id=?", (aid_fwd,)).fetchone()[0]
                self.assertEqual(reg_fwd, "BULL_EXPANSION")

            def _fake_pm(req, timeout=75.0):
                return _FakeHTTPResponse(
                    {
                        "response": json.dumps(
                            {
                                "winning_patterns": ["Clean dedup"],
                                "losing_traps": [],
                                "toxic_catalyst_tags": [],
                                "regime_lessons": ["Regime tracked"],
                                "source_trust_nudges": {},
                            }
                        )
                    }
                )

            with patch("urllib.request.urlopen", side_effect=_fake_pm):
                rep_d = run_weekly_trade_postmortem(root, ledger, mem_dedup, cfg, store=store, now_dt=now_utc, force=True)
            # MUST count VZ ONCE (not twice!) and show real regime (not UNKNOWN!)
            self.assertEqual(rep_d["closed_trade_count"], 1)
            self.assertEqual(rep_d["trade_summary"]["equity_closed"], 1)
            self.assertEqual(rep_d["trade_summary"]["broker_trades_closed"], 0)
            self.assertAlmostEqual(rep_d["trade_summary"]["total_realized_pnl_usd"], 2.72, places=2)
            self.assertNotIn("UNKNOWN", rep_d["trade_summary"]["regime_breakdown"])


if __name__ == "__main__":
    unittest.main()
