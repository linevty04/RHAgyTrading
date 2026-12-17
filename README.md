# RHAgyTrading — Autonomous Robinhood Quant, OMNI All-Weather & GPU Options Trading Stack

> **"Works on my machine" public snapshot.** This repository is a best-effort full export of a live Windows 11 + NVIDIA RTX 4080 autonomous trading, OSINT intelligence, GPU stochastic pricing, and Glance telemetry stack built around the Robinhood MCP server and Antigravity (`agy`).
>
> **Important Notice:** All personal Robinhood OAuth tokens (`rh_credentials.json`), live SQLite databases (~9.3 GB), model weights (~5.7 GB), virtual environments (~4.8 GB), binaries (`ollama.exe`, `glance.exe`), runtime logs, and personal account identifiers have been stripped or replaced with placeholders (`YOUR_RH_ACCOUNT_ID`, `your-email@example.com`). This code is shared strictly for educational, experimental, and collaborative exploration—use at your own risk, start in shadow/paper mode, and never run autonomous live capital without auditing every gate yourself.

---

## Live Glance Command Center Screenshots

The stack serves a strictly read-only (`?mode=ro`) 4-tab web dashboard via [Glance](https://github.com/glanceapp/glance) on `http://127.0.0.1:8080` backed by `glance/campaign_telemetry_server.py` on `http://127.0.0.1:8765` (22 live HTML widget routes + JSON APIs).

### 1. Command Center — Balance Sheet, Barbell Treasury & Greeks Corridor
![Command Center Overview](docs/screenshots/01_command_center_overview.png)

### 2. Live 24/7 Worker Heartbeats, Next-Session Battle Plan & QTPO Frontier
![Command Center Workers & Battle Plan](docs/screenshots/02_command_center_battle_plan_and_workers.png)

### 3. Frontier SOTA Engines, Downtime Superintelligence (DS-1..DS-7) & Order Audit
![Frontier SOTA Engines & Downtime Pipeline](docs/screenshots/06_sota_engines_and_downtime_pipeline.png)

### 4. OSINT, SEC EDGAR, Federal Contracts, CISA KEV & Local Qwen2.5-7B NLP
![OSINT News and GPU Q-Lab](docs/screenshots/03_osint_news_and_qlab.png)

### 5. Interactive 6-Stage Workflow Topology & Live Data-Flow Graph
![Workflow Topology](docs/screenshots/04_workflow_topology.png)

### 6. Hardware Topology, 5-Database SQLite WAL Inventory & Stochastic Physics
![System Architecture & Physics](docs/screenshots/05_system_architecture_and_physics.png)

---

## System Architecture

The platform runs 24/7 under two Windows Scheduled Task supervisors (`RHTradingControl` via `auto_scheduler.ps1` and `RHTradingDiscovery` via `discovery_scheduler.ps1`) orchestrated through a unified PowerShell lifecycle CLI (`scripts/trading_system_control.ps1`).

```mermaid
flowchart LR
    subgraph Supervisors["24/7 Supervisors (PowerShell)"]
        SC["auto_scheduler.ps1<br/>(RHTradingControl)"]
        SD["discovery_scheduler.ps1<br/>(RHTradingDiscovery)"]
    end

    subgraph Ingestion["Stage 1–2: OSINT, News & Local LLM"]
        NEWS["worker:news<br/>19 RSS + HeadlineFeed"]
        OSINT["worker:osint<br/>SEC EDGAR + USASpending + CISA KEV + PTRs"]
        DISC["worker:discover<br/>6,000+ Symbol Universe"]
        LLM["worker:intelligence<br/>Ollama qwen2.5:7b (:11435)"]
    end

    subgraph GPU["Stage 3: CUDA GPU Q-Lab & Foundation Models (.venv-ci)"]
        OPT["worker:options<br/>64-Step Bates + LSM + CVaR99"]
        QUANT["worker:quant<br/>100k Bootstrap + QTPO + FPT + Ising + HMM"]
        CI["worker:ci_proto<br/>Mamba-3 Conformal Forecasts"]
        ORACLE["Clairvoyant Oracle<br/>Analogs + Lead-Lag + Ripples"]
    end

    subgraph Control["Stage 4–5: Execution & Risk Governance (.venv-control)"]
        RUN["control:run (8s poll)<br/>OMNI-APEX Trinity + Options Sniper + 10 Risk Gates"]
        RES["control:research<br/>EOD Bars + Walk-Forward + HMM Refit"]
        RH["Robinhood MCP Bridge<br/>review_* -> place_* (Token Bucket 3 req/s)"]
    end

    subgraph UI["Stage 6: Zero-Write Read-Only Telemetry"]
        TEL["campaign_telemetry_server.py<br/>127.0.0.1:8765 (?mode=ro)"]
        GL["Glance Web UI<br/>127.0.0.1:8080 (4 Tabs)"]
    end

    SC --> RUN & RES
    SD --> NEWS & OSINT & DISC & LLM & OPT & QUANT & CI & TEL & GL
    NEWS & OSINT & DISC --> LLM --> GPU --> RUN
    RES --> RUN
    RUN --> RH
    TEL --> GL
```

### Managed 14-Stage Runtime Inventory

| Stage | Supervisor / Owner | Runtime | Cadence (RTH / Off-Hours) | Responsibility |
| --- | --- | --- | --- | --- |
| `supervisor:control` | Windows Task `RHTradingControl` | PowerShell (`auto_scheduler.ps1`) | Continuous | Supervises `control:run` & `control:research`, cooperative log rotation, order-boundary watchdog. |
| `supervisor:discovery` | Windows Task `RHTradingDiscovery` | PowerShell (`discovery_scheduler.ps1`) | Continuous | Supervises 3 local services + 7 discovery/GPU workers, HTTP liveness watchdogs, SHA-256 hot-reload. |
| `control:run` | `RHTradingControl` | `.venv-control` (Py 3.10) | `8s` poll | Live account/order/fill reconciliation, OMNI-APEX EOD allocator, options sniper, exit protection, pre-trade broker simulation. |
| `control:research` | `RHTradingControl` | `.venv-control` (Py 3.10) | `3600s` (post-16:20 ET EOD) | Daily OHLCV ingestion, dataset hashing, walk-forward/holdout validation, HMM regime refits, shadow book. |
| `worker:options` | `RHTradingDiscovery` | `.venv-ci` (Py 3.12 CUDA) | `25s / 90s` | Scans 36 core + 3 dynamic chains (`7–35 DTE`), 64-step Bates GPU pricer, American LSM, explicit-unit CVaR99. |
| `worker:ci_proto` | `RHTradingDiscovery` | `.venv-ci` (Py 3.12 CUDA) | `25s / 90s` | Mamba-3 Continuous Intelligence foundation scoring, conformal quantile calibration, analog bank. |
| `worker:quant` | `RHTradingDiscovery` | `.venv-ci` (Py 3.12 CUDA) | `60s / 180s` | 100,000-path GPU block bootstrap, QTPO frontier weights, FPT dynamic harvester, Ising systemic veto, IV-crush surfaces. |
| `worker:intelligence` | `RHTradingDiscovery` | `.venv-control` + Ollama | `60s / 180s` | Grounded `qwen2.5:7b-instruct` catalyst extraction, verbatim quote checks, directional source grading. |
| `worker:news` | `RHTradingDiscovery` | `.venv-control` | `120s / 300s` | 4-thread RSS aggregator (19 feeds) + HeadlineFeed API + Bayesian sediment mirror sync. |
| `worker:osint` | `RHTradingDiscovery` | `.venv-control` | `300s / 600s` | SEC EDGAR (8-K / S-1 / Form 4), USASpending federal awards, CISA KEV cyber alerts, Congressional PTRs. |
| `worker:discover` | `RHTradingDiscovery` | `.venv-control` | `600s / 1200s` | Broad 6,000+ ticker universe maintenance, history enrichment, earnings calendar. |
| `service:ollama` | `RHTradingDiscovery` | `tools/ollama/ollama.exe` | Persistent (`:11435`) | Local LLM inference (`OLLAMA_NO_CLOUD=1`, `qwen2.5:7b-instruct`, 30m keep-alive). |
| `service:telemetry` | `RHTradingDiscovery` | `.venv-ci` | Persistent (`:8765`) | Read-only (`?mode=ro`) HTTP server exposing 22 Glance widget routes + `/health` + `/api/*`. |
| `service:glance` | `RHTradingDiscovery` | `glance/glance.exe` | Persistent (`:8080`) | Local 4-tab web dashboard configured via `glance/glance.yml`. |

---

## Core Trading & Quantitative Engines

- **OMNI-APEX All-Weather Trinity (`trading_control/omni_all_weather_engine.py`):**
  - Primary end-of-day (`15:35–15:58 ET`) multi-regime ETF allocator blending three orthogonal pillars: **55% H3B** (Defensive Canary Rotation across `SPY/EFA/EEM/LQD` → `UUP/XLP/TMF/GLD`), **25% L1B** (Leveraged Trend + Bear Reflex), and **20% TSMOM** (Time-Series Momentum).
  - Enforces a `12%` L1 rebalance hysteresis band, `65%` max single-ETF slot cap, `$80` minimum trade filter, sell-first / buy-second integer whole-share ordering, catastrophic-only trailing stops (`-12%` 1x/2x, `-18%` 3x), and sell-only rebalance state persistence.
- **Clairvoyant Oracle & Discovery Arena (`trading_control/clairvoyant_oracle.py`, `clairvoyant_discovery_arena.py`):**
  - Matches live market states against historical analog champions, computes 1d/3d/28d option return expectations, lead-lag cluster drivers, delayed catalyst ripples, and RMT regime z-scores.
- **GPU Level 2 Cash-Backed Options Engine (`Options_Trading_Campaign/gpu_options_pricer.py`, `trading_control/options_worker.py`):**
  - Fused 64-step Bates jump-diffusion + Heston stochastic volatility + Vega/Vomma pathwise repricing + American Longstaff-Schwartz (LSM) + 2-fold antithetic out-of-sample cross-validation on CUDA (`RTX 4080`, automatic CPU fallback).
  - Strictly cash-backed long debit calls/puts only during Regular Market Hours (`09:30–16:00 ET`), paused automatically below `$2,500` NAV (`options_min_nav_usd`), with mandatory **3:00 PM ET** 0-DTE expiration defense ahead of Robinhood's 3:30 PM ET liquidation window.
- **Downtime Superintelligence Pipeline (`DS-1` – `DS-7`):**
  - `trading_control/downtime_playbook.py`, `downtime_llm.py`, `downtime_regime_and_iv.py`: Off-hours opening-gap Snell optimal-stopping playbook (`DS-1`), LLM ticker dossiers & sympathy graph (`DS-2`), Mamba-3 adapter & 730-day analog bank (`DS-3`), GPU ResMLP meta-model (`DS-4`), Deflated Sharpe Ratio (DSR) replay & contextual bandit prior (`DS-5`), 3-state HMM regime & IV-crush surface (`DS-6`), and compiled `next_session_battle_plan` (`DS-7`).
- **Institutional Risk, Governance & Execution Gates (`trading_control/risk.py`, `execution.py`, `pdt_and_settlement.py`, `behavioral_governor.py`):**
  - **Mandatory Pre-Trade Broker Review:** Every live equity or option order must pass `review_equity_order` / `review_option_order` returning an explicitly empty `order_checks == {}` before dispatch with a deterministic UUID `ref_id`.
  - **FINRA Rule 4210 `<$2,000` PDT T+0 Lock:** Refuses to sell any equity bought the same session when account equity `< $2,000`, and tracks T+1 settlement proceeds cleanly on limited-margin accounts.
  - **Crypto Quarantine:** `crypto_trading_enabled: false`; zero crypto allocation or routing.
  - **Policy Manifest Parity & Latched Halts:** SHA-256 `policy_hash` authorization in `database/control.db` prevents unauthorized config drift; daily (`3%`), weekly (`6%`), and drawdown (`15%`) halts latch independently; Ising susceptibility (`chi > 12.0`) tightens stops by 35% and blocks new entries; SEC 8-K/S-1 adverse filings veto new openings.

---

## Configuration Locations & What to Edit Before Running

Everything is driven from plain JSON / YAML / PowerShell files. Before running on your own machine, update the following locations:

| File | Purpose | What You Need to Configure |
| --- | --- | --- |
| `rh_credentials.json` *(create from `rh_credentials.example.json`)* | **Robinhood MCP OAuth tokens** (excluded from git) | Run `scripts/oauth_refresh.py` or populate `serverUrl`, `accessToken`, `refreshToken`, `clientId`, `tokenEndpoint`. **Never commit this file.** |
| `trading_control/config.json` | **Master live controller & risk configuration** | Replace `account_number` (`YOUR_RH_ACCOUNT_ID`), adjust `mode` (`"shadow"` recommended first before `"live"`), review `options_min_nav_usd`, risk ceilings, OMNI weights, and symbols/themes. Re-authorize policy hash via `trading_control.cli` after editing! |
| `trading_control/discovery_config.json` | **7-worker cadences, GPU VRAM caps, LLM & SEC EDGAR UA** | Update `sec_user_agent` (`RHTradingResearch/2.0 your-email@example.com` — SEC requires a real contact email), adjust `gpu_memory_fraction` / `gpu_bootstrap_paths` for your GPU VRAM, and confirm `llm_model` / `llm_endpoint`. |
| `feeds_config.json` | **RSS & regulatory wire sources** | 19 financial/wire/SEC/FDA RSS feeds consumed by `worker:news`. Customize or add feeds freely. |
| `glance/glance.yml` | **Glance 4-tab Web UI layout & theme** | Update `branding.logo-text`, `pages[0].name`, ports (`:8080` UI / `:8765` telemetry / `:11435` Ollama), and benchmark ticker strip. |
| `scripts/trading_system_control.ps1` | **Unified Start/Stop/Restart/Status/CheckDb controller** | Update `$ProjectRoot` / account display label if your folder isn't `C:\Projects\Trading`. |
| `auto_scheduler.ps1` & `discovery_scheduler.ps1` | **Windows 24/7 supervisor loops** | Paths default to `C:\Projects\Trading`, `.venv-control`, `.venv-ci`, `tools\ollama\ollama.exe`, and `glance\glance.exe`. |
| `install_control_scheduler.ps1` & `install_discovery_scheduler.ps1` | **Windows Scheduled Task installers** | Registers `RHTradingControl` and `RHTradingDiscovery` tasks for 24/7 auto-start. |

### Runtime Databases (Created Automatically at Runtime — Excluded from Git)

All runtime state lives under `database/` in SQLite WAL mode (verified via `scripts/trading_system_control.ps1 -Action CheckDb`):

1. `database/control.db` — durable order intents, broker fills, latched halts, risk marks, policy authorizations, OMNI/macro/HMM state.
2. `database/discovery.db` — 6,000+ ticker universe, RSS/HeadlineFeed articles, OSINT catalysts, OHLCV bars, option research, source outcomes.
3. `database/trading_memory.db` — mirrored positions/trades, option/equity sim trajectories, Mamba-3 CI forecasts, Q-Lab physics/QTPO/harvester outputs.
4. `database/sediment_ledger.db` — Bayesian Beta(2,2) publisher source-trust calibration ledger.
5. `database/broker_requests.db` — cross-process Robinhood MCP token-bucket rate limiter (`3.0 req/s`).
6. `database/clairvoyant_oracle.sqlite` — Clairvoyant analog champions, live matches, lead-lag graph, and delayed ripples.

---

## Quickstart ("Works on My Machine" Setup)

### Prerequisites
- **OS:** Windows 11 with PowerShell 7 (`pwsh`)
- **Hardware:** NVIDIA GPU with CUDA 12+ (developed on RTX 4080 16 GB; CPU fallback exists for most pricers, though `gpu_bootstrap_paths` should be lowered without a GPU)
- **Python:** Two isolated venvs to avoid dependency conflicts:
  - `.venv-control` (Python 3.10) — lightweight controller, broker MCP client, RSS/OSINT, pytest
  - `.venv-ci` (Python 3.12 + PyTorch CUDA) — GPU options pricer, Q-Lab bootstrap/physics, Mamba-3 CI, telemetry server
- **External Binaries (not committed due to size):**
  - **Ollama:** Place Windows binary at `tools/ollama/ollama.exe` (or point `discovery_config.json` at your system Ollama) and pull `qwen2.5:7b-instruct` on port `11435`.
  - **Glance:** Download `glance-windows-amd64.zip` from [glanceapp/glance releases](https://github.com/glanceapp/glance/releases) and extract `glance.exe` to `glance/glance.exe`.

### 1. Clone & Set Up Environments
```powershell
git clone https://github.com/linevty04/RHAgyTrading.git C:\Projects\Trading
cd C:\Projects\Trading

# Control environment (Python 3.10)
py -3.10 -m venv .venv-control
.\.venv-control\Scripts\pip install -r requirements-control.lock.txt pytest

# GPU / CUDA environment (Python 3.12 + PyTorch CUDA)
py -3.12 -m venv .venv-ci
.\.venv-ci\Scripts\pip install torch numpy scipy pandas requests pytest
```

### 2. Configure Credentials & Account ID
```powershell
Copy-Item rh_credentials.example.json rh_credentials.json
# Authenticate Robinhood MCP OAuth (or populate rh_credentials.json directly):
.\.venv-control\Scripts\python.exe .\scripts\oauth_refresh.py
```
Then replace `YOUR_RH_ACCOUNT_ID` in `trading_control/config.json` (and set `"mode": "shadow"` until you are ready) and set your real email in `trading_control/discovery_config.json` (`sec_user_agent`).

### 3. Run the Isolated Test Suite First (Zero Live Orders / Zero Live DB Writes)
```powershell
# Core controller, risk gates, OMNI-APEX & telemetry tests
.\.venv-control\Scripts\python.exe -B -m pytest -q control_tests/test_controls.py control_tests/test_omni_all_weather_apex.py control_tests/test_glance_telemetry_and_daemons.py
.\.venv-control\Scripts\python.exe -B -m pytest -q discovery_tests/test_discovery.py

# CUDA GPU options pricer tests
.\.venv-ci\Scripts\python.exe -B -m pytest -q control_tests/test_qc_review_options_gpu.py
```

### 4. Start, Monitor & Stop the 14-Stage Stack
```powershell
# Check status across all 14 stages
.\scripts\trading_system_control.ps1 -Action Status -NoPause

# Start / Restart / Stop gracefully (Admin PowerShell for Windows Scheduled Tasks)
.\scripts\trading_system_control.ps1 -Action Start -NoPause
.\scripts\trading_system_control.ps1 -Action Restart -NoPause
.\scripts\trading_system_control.ps1 -Action Stop -NoPause

# Verify 5-DB SQLite WAL integrity
.\scripts\trading_system_control.ps1 -Action CheckDb -NoPause

# Open visible live monitor console (read-only)
.\start_campaign_visible.ps1 -MonitorOnly
```
Once running, open **`http://127.0.0.1:8080`** for the Glance Command Center and **`http://127.0.0.1:8765/health`** for read-only JSON telemetry.

---

## Repository Layout

```text
RHAgyTrading/
├── trading_control/            # 48 modules: live controller, OMNI-APEX, Clairvoyant Oracle,
│   ├── config.json             #   master live config (sanitized placeholders)
│   ├── discovery_config.json   #   7-worker cadences, GPU memory & LLM config
│   ├── service.py              #   8s autonomous reconciliation, exits & execution engine
│   ├── omni_all_weather_engine.py  # OMNI-APEX Trinity EOD allocator
│   ├── clairvoyant_oracle.py   #   analog champion matcher, lead-lag & delayed ripples
│   ├── options_worker.py       #   Level 2 options chain scanner & GPU batch driver
│   ├── quant_worker.py         #   100k bootstrap, QTPO, FPT harvester, Ising & HMM
│   ├── ci_foundation_*.py      #   Mamba-3 Continuous Intelligence foundation engine
│   ├── downtime_*.py           #   DS-1..DS-7 off-hours superintelligence pipeline
│   ├── risk.py / execution.py  #   pre-trade review_*, PDT lock, halts & accounting
│   └── ...
├── Options_Trading_Campaign/   # Level 2 GPU Bates/LSM pricer, OSINT radar, sediment calibrator
├── engine/                     # Q-Lab physics, quantum portfolio optimizer, dynamic harvester, NLP
├── glance/                     # Glance 4-tab config (glance.yml) & read-only telemetry server (:8765)
├── scripts/                    # Lifecycle controller (trading_system_control.ps1), OAuth & audits
├── control_tests/              # 100+ isolated unit, adversarial & E2E replay test suites
├── discovery_tests/            # Discovery store & worker tests
├── legacy_control_tests/       # Legacy bridge boundary tests
├── docs/screenshots/           # Live Glance dashboard screenshots (4 tabs)
├── auto_scheduler.ps1          # RHTradingControl supervisor
├── discovery_scheduler.ps1     # RHTradingDiscovery supervisor
├── start_campaign_visible.ps1  # Visible startup & read-only monitor launcher
├── robinhood_mcp_server.py     # Local Robinhood MCP proxy/bridge
├── feeds_config.json           # 19 RSS & regulatory feeds
├── rh_credentials.example.json # OAuth token template (copy to rh_credentials.json)
└── CONTROL_UPGRADE.md / automated_startup_instructions.md / DISCOVERY_OPERATIONS.md
```

---

## Further Reading (Included Docs)
- [`automated_startup_instructions.md`](automated_startup_instructions.md) — Lifecycle commands, freshness states, cooperative rotation & hot-reload details.
- [`CONTROL_UPGRADE.md`](CONTROL_UPGRADE.md) — Architecture ownership, 5-database WAL verification, and rollback safety.
- [`DISCOVERY_OPERATIONS.md`](DISCOVERY_OPERATIONS.md) — Discovery worker cadences, OSINT sources, and LLM configuration.
- [`Options_Trading_Campaign/OPTIONS_ARCHITECTURE.md`](Options_Trading_Campaign/OPTIONS_ARCHITECTURE.md) — Mathematical spec of the 64-step Bates GPU pricer, American LSM, Quarter-Kelly sizing, and Snell exits.

---

## Disclaimer
This software is provided **"as is"** without warranty of any kind. Algorithmic trading and options carry substantial risk of financial loss. Nothing in this repository constitutes investment, financial, legal, or tax advice.
