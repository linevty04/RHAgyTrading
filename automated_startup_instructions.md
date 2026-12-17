# Automated Campaign Startup and Visible Monitoring

Operating guide for **w11 — `C:\Projects\Trading`**. Live configuration is always authoritative in `trading_control/config.json` and `trading_control/discovery_config.json`. To inspect the effective parsed configuration dynamically at any time:

```powershell
.\.venv-control\Scripts\python.exe .\glance\campaign_telemetry_server.py --print-effective-config
# Or via the read-only telemetry HTTP endpoint:
Invoke-RestMethod 'http://127.0.0.1:8765/api/effective-config' | ConvertTo-Json -Depth 6
```

## 1. Current State and What “24/7 Live” Means

The trading stack runs under two Windows SYSTEM startup tasks: **RHTradingControl** (`auto_scheduler.ps1`) and **RHTradingDiscovery** (`discovery_scheduler.ps1`), supervising 12 stages in total:

- **Control (`RHTradingControl`):** `control_run` (`8s` target poll) and `control_research` (hourly observed-data research).
- **Discovery & Telemetry (`RHTradingDiscovery`):** 3 infrastructure services (`ollama` on `:11435`, `telemetry` on `:8765`, and `glance` on `:8080` — `discovery_scheduler.ps1` is the **sole process owner** of `glance.exe`) plus 7 workers (`options`, `ci_proto`, `quant`, `intelligence`, `news`, `osint`, `discover`).

Effective live configuration (`trading_control/config.json`):

- Execution mode is **`live`** with **`options_centric_mode: true`** on Account `YOUR_RH_ACCOUNT_ID` (`limited_margin`), `equity_entries_enabled: false` (intraday high-score equity sniper enabled separately), and `crypto_trading_enabled: false`.
- **70/30 Barbell Treasury:** `$1,000` / `30%` NAV untouchable survival floor vs `70%` active Level 2 cash-backed options pool across **`36` core option chains + `3` dynamic discovery slots** (`7–35 DTE`, `14 DTE` holiday-week floor, `15s` Stage-1 / `35s` Stage-2 maker pegs).
- **Order execution is bounded by the NYSE exchange-session calendar (`trading_control/calendar.py`, including early closes at 13:00/13:15 ET) and deterministic risk/broker-review gates.** Supervisors and analytics run 24/7, including off-hours downtime pipelines.

Opening the monitor or querying Glance/telemetry (`?mode=ro`) never places an order or mutates databases. Launchers preserve existing configuration, model registrations, latched risk halts, databases, and open broker orders.

## 2. Recommended Startup & Lifecycle Commands

### Option A — Full-stack graceful controller (Start / Stop / Restart / Status)

Use `scripts/trading_system_control.ps1` (also wired to the Desktop Start/Stop/Restart shortcuts):

```powershell
Set-Location 'C:\Projects\Trading'
.\scripts\trading_system_control.ps1 -Action Status -NoPause
.\scripts\trading_system_control.ps1 -Action Start -NoPause
.\scripts\trading_system_control.ps1 -Action Stop -NoPause
.\scripts\trading_system_control.ps1 -Action Restart -NoPause
.\scripts\trading_system_control.ps1 -Action CheckDb -NoPause
```

`Start` and `Stop` coordinate through a shared generation file (`logs/system_generation.json`) and cooperative stop flag (`logs/graceful_stop.flag`).

### Option B — One-command visible startup and dashboard (`start_campaign_visible.ps1`)

From Antigravity's local Windows PowerShell terminal on the w11 desktop:

```powershell
Start-Process -FilePath "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -Verb RunAs -WorkingDirectory 'C:\Projects\Trading' -ArgumentList '-NoProfile -NoExit -ExecutionPolicy Bypass -File "C:\Projects\Trading\start_campaign_visible.ps1"'
```

Or inside an existing **Administrator PowerShell window**:

```powershell
Set-Location 'C:\Projects\Trading'
.\start_campaign_visible.ps1
```

What `start_campaign_visible.ps1` performs in strict order:

1. Verifies required runtimes (`.venv-control`, `.venv-ci` CUDA runtime), config files, `rh_credentials.json` presence, supervisor scripts, and `tools\ollama\ollama.exe`.
2. Confirms `trading_control/config.json` mode is `live` (never mutates mode automatically).
3. Validates both `RHTradingControl` and `RHTradingDiscovery` task registrations and checks Administrator privileges if enabling/starting is required.
4. **Clears any stale `logs/graceful_stop.flag` and writes a fresh start generation to `logs/system_generation.json` BEFORE starting tasks** (so supervisors never immediately exit on a leftover stop flag). If clearing the flag fails, the launcher throws the exact error instead of printing "Start requested".
5. Enables/starts stopped tasks (reusing already-running tasks without restarting healthy workers) and opens `monitor_campaign.ps1`.

## 3. Monitor-Only Commands and Honest Status Interpretation

Attach a read-only monitor without modifying tasks:

```powershell
.\start_campaign_visible.ps1 -MonitorOnly
.\monitor_campaign.ps1 -Once -NoClear
.\scripts\trading_system_control.ps1 -Action Status -NoPause -Json
```

### Status States in `scripts/trading_system_control.ps1`

Every stage is evaluated against its **per-role freshness threshold** (`max(180s, 3 * configured_interval)` using regular or off-hours cadence, `60s` for supervisors, `7500s` for hourly research) on **every** `Status` call (not just during startup):

| Status | Meaning |
| --- | --- |
| `ONLINE` | Process PID is alive, reported health status is healthy (`healthy`, `partial`, `observed_data_collected`, `ok`, `running`), and heartbeat age is within the role's freshness threshold (and post-start during `Start`). |
| `WARMING` | Process PID is alive and within its fresh startup grace window before its first post-start heartbeat completes. |
| `STALE` | Process PID is alive, but its heartbeat is missing past grace, exceeds its freshness threshold, or has future clock skew. |
| `DEGRADED` | Process PID is alive, but its health file reports `degraded`, `failed`, `error`, or `unknown` (or an HTTP service fails its identity/readiness check). **A live PID with a failed/unknown heartbeat is never marked `ONLINE`.** |
| `STOPPED` | Process PID is absent or exited. |

### Telemetry & Glance Dashboard Provenance (`:8765` / `:8080`)

- Glance Web UI: `http://127.0.0.1:8080` (4 tabs, owned solely by `discovery_scheduler.ps1`).
- Read-only Telemetry API: `http://127.0.0.1:8765/health` (side-effect-free JSON with `generation_id`, `started_at`, and Glance HTTP identity check — requesting `/health` when Glance is stopped spawns **zero** processes).
- Missing databases, read timeouts, or absent state keys (such as `pnl_reconciliation`) return nullable `None` / `Unavailable` (or `Last known (age Xs)`) with producing-database provenance and `data_status` (`ok | stale | unavailable | partial_join`) — historical dollar losses are never fabricated as current metrics.

**Ctrl+C or closing `monitor_campaign.ps1` stops only the monitor window**, not the SYSTEM scheduled tasks.

## 4. Scheduled 12-Stage Feature Set & Live Cadences

Values below reflect `trading_control/config.json` and `trading_control/discovery_config.json`:

| Stage / Worker | Supervisor | Runtime | Cadence (RTH / Off-Hours) | Enabled Behavior |
| --- | --- | --- | --- | --- |
| `control:run` | `RHTradingControl` | `.venv-control` | `8s` | Account/position/order/execution reconciliation, durable reservations, latched halt checks, equity/options exit protection, options sniper execution, broker preflight review. |
| `control:research` | `RHTradingControl` | `.venv-control` | Hourly (`3600s`) | Observed daily bars, canonical dataset hashing, walk-forward/holdout evaluation, shadow-book forward tracking. |
| `worker:options` | `RHTradingDiscovery` | `.venv-ci` (CUDA) | `25s / 90s` | `14` rotating underlyings (`36` core + `3` dynamic), `40` contracts/underlying, `7–35 DTE`, OI `>= 250`, spread `<= 4.5%–6.0%`, 64-step Bates GPU pricer, American LSM, explicit-unit CVaR99. |
| `worker:ci_proto` | `RHTradingDiscovery` | `.venv-ci` (CUDA) | `25s / 90s` | Mamba-3 Continuous Intelligence foundation scoring (`40` symbols/cycle), conformal calibration, analog bank, downtime gap distributions. |
| `worker:quant` | `RHTradingDiscovery` | `.venv-ci` (CUDA) | `60s / 180s` | **`100,000` GPU block-bootstrap paths/symbol** (`36` batch symbols), QTPO portfolio weights, FPT dynamic harvester, Ising systemic veto writer, HMM regime & IV-crush surfaces. |
| `worker:intelligence` | `RHTradingDiscovery` | `.venv-control` + Ollama | `60s / 180s` | `qwen2.5:7b-instruct` grounded extraction (`20` articles/cycle), verbatim quote checks, signed directional source-outcome grading. |
| `worker:news` | `RHTradingDiscovery` | `.venv-control` | `120s / 300s` | `4` RSS worker threads + Google News fallback + HeadlineFeed (`920/day` cap), causal timestamped catalysts, batched sediment mirror sync. |
| `worker:osint` | `RHTradingDiscovery` | `.venv-control` | `300s / 600s` | `6` rotating symbols/cycle across SEC EDGAR (`RHTradingResearch/2.0`), USASpending, CISA KEV, and Congressional PTRs with partial-scan veto preservation. |
| `worker:discover` | `RHTradingDiscovery` | `.venv-control` | `600s / 1200s` | Broad symbol universe scans, `36`-symbol history enrichment batches, up to `300` ranked research symbols, earnings calendar. |
| `service:ollama` | `RHTradingDiscovery` | `tools\ollama\ollama.exe` | Persistent | Local inference at `127.0.0.1:11435` (`1` parallel request, `1` loaded model, `30m` keep-alive, `OLLAMA_NO_CLOUD=1`, stderr -> `NUL`). |
| `service:telemetry` | `RHTradingDiscovery` | `.venv-ci` | Persistent | Read-only `?mode=ro` server on `127.0.0.1:8765` (`22` widget routes + JSON APIs). |
| `service:glance` | `RHTradingDiscovery` | `glance\glance.exe` | Persistent | Read-only web UI on `127.0.0.1:8080` (`glance/glance.yml`). |

## 5. Effective Risk Settings & Feature Flags

Settings from `trading_control/config.json`:

| Setting | Effective Value |
| --- | --- |
| Execution mode | `live` (`options_centric_mode: true`) |
| Quote / Option quote / Account max age | `10s` equity / `300s` option / `60s` account |
| Pilot / Production / Absolute planned equity risk | `0.5%` / `1%` / `2%` of equity |
| Aggregate planned risk / Options loss budget | `12%` / `15%` of equity (`70%` options pool, `$1,000` or `30%` cash survival floor) |
| Issuer / Theme / Correlated cluster ceiling | `20%` / `40%` / `38%` (`28%` option cluster cap) |
| Daily / Weekly / Drawdown loss halts | `3%` / `6%` / `15%` (independent latched halt reasons; operator halt cannot be cleared by risk recovery) |
| Broker rate limit | Shared `3.0 req/s` (`database/broker_requests.db`) |
| `experimental_signals_live_enabled` | `false` in `discovery_config.json`, **not** an authoritative global kill switch — verify individual overlay toggles (`snell_stopping_enabled`, `bl_pq_divergence_enabled`, `lints_bandit_enabled`, `rmt_stress_cvar_enabled`, `downtime_*`, `mamba3_*`) in `trading_control/config.json`. |

## 6. Watchdogs, Cooperative Log Rotation, Hot-Reload & Clean Shutdown

1. **Cooperative Log Rotation (`> 50 MiB` active / `> 25 MiB` pre-launch):**
   - Instead of blindly force-killing workers mid-cycle when redirected logs exceed 50 MiB, `auto_scheduler.ps1` writes `logs/rotate_logs_control_<worker>.flag` and `discovery_scheduler.ps1` writes `logs/rotate_logs_<name>.flag`, waiting up to 45 seconds for cooperative exit at a safe cycle boundary.
   - Before recycling `control_run`, `auto_scheduler.ps1` inspects `logs/control_in_flight.json` and `logs/control_health.json` so an active in-flight order mutation or bounded broker I/O step is deferred rather than interrupted mid-submit.
2. **HTTP Liveness Watchdogs (`ollama`, `telemetry`, `glance`):**
   - `discovery_scheduler.ps1` performs bounded HTTP probes (`/api/tags`, `/health` with `generation_id`, and Glance HTML identity on `:8080`) after startup grace and restarts an owned process tree after 3 consecutive probe failures.
3. **Content-Hash Hot-Reload:**
   - `discovery_common.py` and `glance/campaign_telemetry_server.py` track per-file SHA-256 content fingerprints across watched source files, so rolling back a single file to an older timestamp still triggers a clean boundary reload.
4. **Honest Stop Status & Strict 5-DB WAL Verification:**
   - Both supervisors record `forced_roles` whenever any worker exceeds the 35-second drain deadline and emit `status: "stopped_forced"` instead of `stopped_gracefully`.
   - `scripts/trading_system_control.ps1 -Action Stop` (and `-Action CheckDb`) requires a working Python runtime (failing if absent), checks all 5 databases (`control.db`, `discovery.db`, `trading_memory.db`, `sediment_ledger.db`, `broker_requests.db`), verifies `PRAGMA wal_checkpoint(TRUNCATE)` returns `busy == 0` AND `checkpointed == log`, verifies `PRAGMA quick_check == ok`, and prints `[OK] ... STOPPED GRACEFULLY | SQLITE CLEAN` only when `forced_roles`, `stragglers`, `portsOpen` are all empty and all DB checks pass.

## 7. Maintenance, Rollback & Isolated Test Verification

### Block new entries while retaining exit management

```powershell
.\.venv-control\Scripts\python.exe -m trading_control.cli halt --reference 'Operator review'
```

### Safe rollback validation (`rollback_control.ps1`)

```powershell
# Disable & stop RHTradingControl only (keeps current sources and databases):
.\rollback_control.ps1

# Restore legacy sources ONLY IF 100% of installed_manifest.json SHA-256 hashes match
# (validates EVERY file BEFORE disabling/stopping tasks or killing any process):
.\rollback_control.ps1 -RestoreLegacySources
```

### Run isolated verification suites (never modifies production `database/*.db`)

```powershell
# Control & ops/telemetry suites (.venv-control)
.\.venv-control\Scripts\python.exe -B -m pytest -q control_tests/test_qc_review_ops_telemetry.py control_tests/test_glance_telemetry_and_daemons.py control_tests/test_graceful_lifecycle_control.py
.\.venv-control\Scripts\python.exe -B -m pytest -q discovery_tests/test_discovery.py

# CUDA / GPU options & CI suites (.venv-ci)
.\.venv-ci\Scripts\python.exe -B -m pytest -q control_tests/test_qc_review_options_gpu.py
```

**Note:** `trading_control.cli once` executes a live controller cycle when `mode` is `live`; never use it as a read-only status check. Use `trading_control.cli status`, `monitor_campaign.ps1 -Once`, or `scripts/trading_system_control.ps1 -Action Status -NoPause`.
