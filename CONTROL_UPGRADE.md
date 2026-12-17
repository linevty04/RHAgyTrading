# RH Campaign Control Architecture & Operational Guide

> Live configuration is authoritative and always read dynamically from `trading_control/config.json` and `trading_control/discovery_config.json`. To inspect the effective parsed configuration at any time without reading prose snapshots, run:
>
> ```powershell
> .\.venv-control\Scripts\python.exe .\glance\campaign_telemetry_server.py --print-effective-config
> # Or when the read-only telemetry server is running:
> Invoke-RestMethod 'http://127.0.0.1:8765/api/effective-config' | ConvertTo-Json -Depth 6
> ```

## 1. Current Effective Architecture & Mode

The campaign runs under two Windows SYSTEM scheduled supervisors (**RHTradingControl** and **RHTradingDiscovery**) covering 12 managed stages across dedicated Python virtual environments (`.venv-control` for control/orchestration and `.venv-ci` for PyTorch/CUDA GPU workloads).

Current effective settings from `trading_control/config.json` and `trading_control/discovery_config.json`:

| Parameter | Effective Value | Source |
| --- | --- | --- |
| Account / Execution Mode | Account `YOUR_RH_ACCOUNT_ID` (`live`, `options_centric_mode: true`) | `trading_control/config.json` |
| Equity Entries / Crypto | `equity_entries_enabled: false` (intraday high-score equity sniper `true`), `crypto_trading_enabled: false` | `trading_control/config.json` |
| Controller Poll / Broker Budget | `8s` poll cycle; shared `3.0 req/s` broker budget (`database/broker_requests.db`) | `trading_control/config.json` |
| Barbell Treasury Structure | `30%` / `$1,000` survival floor vs `70%` active options pool | `trading_control/config.json` |
| Options Universe & Tenor | `36` core option chains + `3` dynamic discovery slots; `7–35 DTE` (`14 DTE` holiday-week floor) | `trading_control/config.json` |
| Options Execution & Spread Gates | `15s` Stage-1 / `35s` Stage-2 maker pegs; `<= 4.5%` base / `<= 6.0%` sniper maker spread | `trading_control/config.json` |
| Configured Models | `1` registered model entry (`momentum_baseline` -> `database/research/baseline_candidate.json`) | `trading_control/config.json` |
| Risk Halt Limits | `3%` daily loss, `6%` weekly loss, `15%` peak drawdown (independent latched reasons + persistent HWM) | `trading_control/config.json` |
| FINRA 4210 Intraday Budget | `60` discretionary / `64` hard-limit rolling 5d tokens, `$2,000` equity floor (`limited_margin`) | `trading_control/config.json` |
| GPU Bootstrap & Batch Sizing | **`100,000` empirical block-bootstrap paths/symbol** across `36` batch symbols (`.venv-ci` CUDA) | `trading_control/discovery_config.json` |
| Discovery Cadences (RTH / Off-Hours) | `options` `25s/90s`, `ci_proto` `25s/90s`, `quant` `60s/180s`, `intelligence` `60s/180s`, `news` `120s/300s`, `osint` `300s/600s`, `discover` `600s/1200s` | `trading_control/discovery_config.json` |
| Local LLM & HeadlineFeed | `qwen2.5:7b-instruct` (`127.0.0.1:11435`, `20` articles/cycle, `30m` keep-alive); HeadlineFeed `920/day` cap | `trading_control/discovery_config.json` |

> **Flag Semantics Note (`experimental_signals_live_enabled`):** Although `experimental_signals_live_enabled` is `false` in `trading_control/discovery_config.json`, it is **not** a global master kill switch in runtime Python code. Individual quantitative overlays (`snell_stopping_enabled`, `bl_pq_divergence_enabled`, `lints_bandit_enabled`, `rmt_stress_cvar_enabled`, `downtime_*_enabled`, `mamba3_*`, `hmm_regime_forecast_enabled`, etc.) are controlled by their dedicated flags in `trading_control/config.json`. Validate any feature toggle via isolated replay tests rather than assuming a single master boolean.

## 2. Installed Components & Process Ownership

| Component | Owner / Runtime | Behavior |
| --- | --- | --- |
| `trading_control/service.py` | `RHTradingControl` (`.venv-control`) | Autonomous controller (`8s` target poll): broker reconciliation, durable intent/fill ledger, equity/options exit protection, risk gates, and order review/dispatch. |
| `trading_control/research_service.py` | `RHTradingControl` (`.venv-control`) | Hourly observed-data research worker: daily bar collection, canonical dataset hashing, walk-forward/holdout validation, and shadow-book benchmarking. |
| `trading_control/discovery_cli.py` + workers | `RHTradingDiscovery` (`.venv-control` / `.venv-ci`) | 7 read-only broker/OSINT/GPU workers (`news`, `discover`, `osint`, `options`, `quant`, `intelligence`, `ci_proto`) with per-file SHA-256 content-hash hot-reload (`discovery_common.py`). |
| `tools/ollama/ollama.exe` | `RHTradingDiscovery` | Local LLM server on `127.0.0.1:11435` with bounded HTTP liveness probing (`/api/tags`, 3-failure restart threshold). |
| `glance/campaign_telemetry_server.py` | `RHTradingDiscovery` (`.venv-ci`) | Strictly read-only (`?mode=ro`) HTTP telemetry & extension server on `127.0.0.1:8765` serving `22` widget routes, `/health` (side-effect-free with `generation_id` and Glance identity verification), `/api/telemetry`, `/api/options-alpha-summary`, and `/api/effective-config`. Missing DBs/keys render nullable `Unavailable` / `Last known (age Xs)` with provenance — never fabricated historical losses. |
| `glance/glance.exe` | **`RHTradingDiscovery` (sole owner)** | Local read-only web UI on `127.0.0.1:8080` across 4 tabs. Telemetry server never spawns Glance; `discovery_scheduler.ps1` owns its lifecycle and runs Glance-specific HTTP identity liveness checks. |
| `auto_scheduler.ps1` | Task `RHTradingControl` | Singleton supervisor (`Global\RHTradingControlScheduler`) with cooperative log rotation (`logs/rotate_logs_control_<worker>.flag`), order-boundary watchdog inspection (`logs/control_in_flight.json` + `control_health.json`), and honest `stopped_gracefully` vs `stopped_forced` reporting. |
| `discovery_scheduler.ps1` | Task `RHTradingDiscovery` | Singleton supervisor (`Global\RHTradingDiscoveryScheduler`) with cooperative rotation (`logs/rotate_logs_<name>.flag`), HTTP liveness watchdogs (`ollama`, `telemetry`, `glance`), and honest `forced_roles` stop reporting. |
| `scripts/trading_system_control.ps1` | Operator CLI / Desktop shortcuts | Unified `Start`, `Stop`, `Restart`, `Status` (with `-Json`), and `CheckDb` controller using shared `logs/system_generation.json`, strict per-role freshness thresholds (`ONLINE` / `WARMING` / `STALE` / `DEGRADED` / `STOPPED`), and strict 5-database SQLite WAL `TRUNCATE` verification (`busy == 0` and `checkpointed == log`). |

## 3. Databases & Storage

All 5 SQLite databases reside under `database/` in WAL mode and are verified by `scripts/trading_system_control.ps1 -Action CheckDb` (and during every `Stop`):

1. `database/control.db` — durable intents, broker orders/executions, external cash flows, latched halt reasons, risk marks, model registry, and published discovery/downtime state keys.
2. `database/discovery.db` — universe, articles, catalysts, daily OHLCV bars with revision/quality tracking, equity/option research, and source outcomes.
3. `database/trading_memory.db` — mirrored trades/positions, option/equity sim anchors and trajectories, CI-Proto Mamba-3 forecasts/calibration, Q-Lab physics/QTPO/harvester outputs, and regression parameters.
4. `database/sediment_ledger.db` — mirrored source-trust sediment store (synced in batches from `Options_Trading_Campaign/data_cache/sediment/sediment_ledger.db`).
5. `database/broker_requests.db` — shared cross-process Robinhood MCP token-bucket rate limiter.

## 4. Operational Controls & Rollback Safety

Run from `C:\Projects\Trading` in PowerShell:

```powershell
# Full-stack status (human table or structured JSON)
.\scripts\trading_system_control.ps1 -Action Status -NoPause
.\scripts\trading_system_control.ps1 -Action Status -NoPause -Json

# Graceful stop / start / restart (elevated for SYSTEM tasks)
.\scripts\trading_system_control.ps1 -Action Stop -NoPause
.\scripts\trading_system_control.ps1 -Action Start -NoPause
.\scripts\trading_system_control.ps1 -Action Restart -NoPause

# Strict 5-database SQLite WAL checkpoint & quick_check verification
.\scripts\trading_system_control.ps1 -Action CheckDb -NoPause

# Visible startup launcher (validates tasks, clears stale graceful_stop.flag, writes generation, opens monitor)
.\start_campaign_visible.ps1

# Controller CLI status, operator halt, and external cash-flow recording
.\.venv-control\Scripts\python.exe -m trading_control.cli status
.\.venv-control\Scripts\python.exe -m trading_control.cli halt --reference "Operator review"
```

### Safe Rollback (`rollback_control.ps1`)

Original pre-upgrade files and hashes are stored in `.upgrade\20261009-control-v1\installed_manifest.json`.

- Default `.\rollback_control.ps1` disables and stops `RHTradingControl` without modifying source files or databases.
- `.\rollback_control.ps1 -RestoreLegacySources` validates **100% of manifest entries and target SHA-256 hashes FIRST** — **before** disabling or stopping `RHTradingControl` or killing any process. If any target file is missing or modified after installation, the script collects and reports every mismatch and aborts with zero service disruption.

## 5. Test Suite Structure & Verification

The repository contains isolated unit, integration, adversarial, and QC regression suites that run strictly against temporary directories (`tmp_path` / `tempfile.TemporaryDirectory`) without modifying live `database/*.db` files or placing live broker orders:

- `control_tests/` — ~90 `pytest`/`unittest` modules covering core control, accounting/halts, broker pagination/budget, execution/risk/PDT, GPU options pricer & downtime engines, discovery/source-trust/research, CI-Proto/Q-Lab, Glance telemetry server, and supervisor/lifecycle controls.
- `discovery_tests/test_discovery.py` — discovery store and worker unit tests.
- `legacy_control_tests/test_bridge_boundary.py` — mocked legacy bridge boundary tests.

Run tests from `C:\Projects\Trading`:

```powershell
# Control runtime suite (.venv-control, Python 3.10)
.\.venv-control\Scripts\python.exe -B -m pytest -q control_tests/test_qc_review_ops_telemetry.py control_tests/test_glance_telemetry_and_daemons.py control_tests/test_graceful_lifecycle_control.py
.\.venv-control\Scripts\python.exe -B -m pytest -q discovery_tests/test_discovery.py

# CUDA / PyTorch GPU suite (.venv-ci, Python 3.12)
.\.venv-ci\Scripts\python.exe -B -m pytest -q control_tests/test_qc_review_options_gpu.py
```

Historical installation snapshot notes from October 9, 2026 are preserved in `.upgrade\20261009-control-v1` and `.upgrade\20261009-discovery-v2`. Runtime truth always lives in `trading_control/config.json`, `trading_control/discovery_config.json`, `logs/*_health.json`, and the 5 SQLite databases.
