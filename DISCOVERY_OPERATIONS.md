# Current trading and discovery operations — 9 October 2026

The user's execution mode remains **live**, with the existing configured momentum model and model registration preserved. `RHTradingControl` continues to supervise the controller and hourly research process. The new startup task **RHTradingDiscovery** supervises six independent discovery processes and a local Ollama server. Discovery processes use a broker client with write access disabled.

This document supersedes the initial settings and optional-component status in `CONTROL_UPGRADE.md`. Live configuration is always read from `trading_control/config.json`; discovery settings are in `trading_control/discovery_config.json`. Both are reloaded between cycles. Code changes require restarting the affected owned process tree, which its supervisor then replaces.

## Active capabilities

| Worker | Target cadence | Inputs and outputs |
| --- | --- | --- |
| Controller | 10 seconds | Actual account, orders, executions, protection and registered model proposals; shared risk and execution ledger. |
| Research | 1 hour | Configured symbols, holdings and up to 64 freshly discovered symbols; observed daily bars, features and a frozen baseline experiment. |
| News | 5 minutes | All 29 existing RSS feeds, publisher fallbacks through Google News RSS, rotating company news, and the existing HeadlineFeed integration and quota ledger. Rejects undated, future and over-24-hour articles. |
| Broad discovery | 15 minutes | Broker-wide movers, unusual equity volume, unusual options volume, liquid-stock screens, market-cap partitions and the 14-day earnings calendar. Rotates historical/fundamental enrichment over 30 symbols. Publishes 300 ranked research symbols. |
| OSINT | 15 minutes | SEC issuer directory and recent filings, USASpending federal-award searches and CISA KEV vendor matches for four rotating symbols. SEC User-Agent: `RHTradingResearch/2.0 your-email@example.com`. Matches retain source evidence and identity limitations. |
| Options | 5 minutes | Three rotating underlyings, actual option chains/quotes/Greeks/IV rank, two maturities within 7–90 days and about 32 balanced near-money contracts per underlying. Records spread, liquidity, maximum premium loss and expiration scenarios. |
| Quant | 30 minutes | Persistent CUDA process: 20,000 empirical block-bootstrap paths per symbol, aligned covariance, inverse-volatility references, exploratory lead/lag and mean-reversion pairs, holding exit references and actual BTC/ETH/SOL quote observations. |
| Intelligence | 5 minutes | Up to 12 recent articles through local Qwen2.5:7b-instruct. Structured extraction requires a verbatim supporting quote and company names present in the source; broker search resolves unique company matches. Delayed observed market outcomes are tracked separately. |

Cadences are targets. Provider latency, rate limits, closed markets and rejected stale data affect useful throughput. The broker limits some scans to 200 results; recursive market-cap partitions broaden coverage over time. This is ongoing discovery across a rotating, filtered universe, not exhaustive simultaneous analysis of every security or options contract. The stock screens use price above $1 and daily volume above 200,000; earnings and verified news can introduce additional names.

## How discovery reaches the trading system

`database/discovery.db` stores the observed universe, deduplicated news, source-dated catalysts, actual bars and equity/options research. Discovery publishes `discovery_universe`, `discovery_candidates`, `option_discovery`, quant research and `source_calibration` into `database/control.db`. New articles also populate the existing `database/trading_memory.db` article table. The initial migration retained 5,986 historical articles and 14,529 observed bars; ongoing collection adds to these.

The hourly research worker incorporates newly discovered symbols without changing the frozen model or promoting new strategies. The existing controller can only enter through a configured, registered model with the required symbol-level net-return evidence, fresh broker/account data, capital, exposure and risk checks. A discovery score, LLM opinion, historical replay or GPU scenario cannot grant live eligibility. Options discovery currently produces research candidates; it does not create an autonomous live options entry model. Existing controller option-position management remains available.

The model registration reflects the user's live configuration. That registration is separate from independent evidence that the model has an edge. Source outcomes need later market observations, and the forward experiment needs completed sessions and trades. Discovery performance and profitability have not yet been established.

## Compute and reliability

The isolated control environment runs controller, research, news, discovery, OSINT, options and intelligence orchestration. The existing scientific Python environment supplies Torch/CUDA to the quant worker. CPU math libraries are bounded to four OpenMP/MKL threads and one OpenBLAS thread per process. Quant uses a 25% Torch allocator fraction on the 16 GiB RTX 4080; this is not a machine-wide VRAM reservation.

Ollama v0.40.2 is installed under `tools/ollama`, with model storage under `models/ollama`. Its listener is `127.0.0.1:11435`, one concurrent inference, one loaded model, 4,096-token context and two-minute keep-alive. The model ran successfully on CUDA during validation. No paid LLM API is configured. The standalone Windows archive was SHA-256 checked and Ollama verified the model digest.

All updated broker clients share a SQLite request-spacing budget of two requests per second, in addition to their own limits. Both supervisors have singleton locks, process exit recovery and heartbeat watchdogs. They terminate owned process trees to handle Windows venv launchers. Scheduled tasks start as SYSTEM at Windows startup and restart failed supervisors after one minute. Discovery application logs rotate; observed datasets and databases still require disk-capacity monitoring.

## Provider and model limitations

HeadlineFeed currently returns HTTP 429. The integration records the failure, observes Retry-After/backoff and retains its daily quota ledger; RSS continues independently. Several old publisher endpoints fail or carry no fresh articles. Google News RSS fallbacks retain publisher provenance where supplied, and health reports distinguish transport responses from feeds with fresh content. Empty results do not prove no relevant event occurred.

Options with stale/missing books, crossed prices or missing multipliers are rejected. Liquidity qualification requires at least 100 open contracts and a spread no greater than 15% of midpoint. Adjusted multipliers are used in scenario research, but full adjusted deliverables, early exercise, assignment and fees are not modeled; these reports remain ineligible for execution. Historical overlapping returns are descriptive and are not calibrated profit probabilities. Broker stale-quote rejections are visible in options health.

The former untrained network heads, invented short histories, fixed confidence floors and synthetic option fallbacks are not trading evidence. Their functional research purposes are replaced by the observed-data workers above. The former OFAC method was a five-keyword list, and BIS/UN Comtrade were advertised without working connectors; these are **not active authoritative data integrations**. SAM.gov-specific procurement and Dark Reading-specific ingestion are also not claimed by the replacement OSINT worker. USASpending, SEC and CISA are the verified public endpoints. Do not use their absence as an automatic clearance signal.

## Operations and verification

Run in `C:\Projects\Trading`:

```powershell
.\.venv-control\Scripts\python.exe -m trading_control.cli status
Get-ScheduledTask -TaskName RHTradingControl,RHTradingDiscovery
Get-Content .\logs\control_health.json
Get-Content .\logs\discovery_scheduler_health.json
Get-Content .\logs\news_health.json
Get-Content .\logs\discover_health.json
Get-Content .\logs\osint_health.json
Get-Content .\logs\options_health.json
Get-Content .\logs\quant_health.json
Get-Content .\logs\intelligence_health.json
```

Read `logs/discovery_install_validation.json` for the installation snapshot, current counts, test results and preserved configuration hashes. Health files are live observations; an old `healthy` record should be judged against its timestamp and cadence. The model's paper `live_eligible` field describes prospective evidence, not the execution mode selected by the user.

```powershell
.\.venv-control\Scripts\python.exe -m unittest discover -s control_tests -v
.\.venv-control\Scripts\python.exe -m unittest discover -s discovery_tests -v
```

These suites use fixtures, temporary databases and mocked dispatch. Control tests now have independent fixtures, so changing live risk settings does not change what a unit test is asserting. No live order is required for installation validation.

To stop only the new discovery processes, run `./stop_discovery.ps1`. This disables their scheduled task and stops its owned process trees. It preserves execution mode, the main trading scheduler, credentials, databases and installed files. `install_discovery_scheduler.ps1` registers/enables and starts discovery again.

Changed source files are backed up under `.upgrade/20261009-discovery-v2/original`. `installed_manifest.json` in that folder records this upgrade's file hashes. Restoring broker/controller/research source files requires deliberate source restoration and a restart of the corresponding main worker; do not overwrite live databases or model artifacts during a code rollback. The previous control-installation backup remains under `.upgrade/20261009-control-v1`.

Provider references: [Robinhood trading MCP](https://robinhood.com/us/en/support/articles/trading-with-your-agent/), [SEC automated EDGAR access](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data), [Ollama Windows deployment](https://docs.ollama.com/windows), [Ollama structured output](https://docs.ollama.com/capabilities/structured-outputs), [Qwen2.5:7b-instruct](https://ollama.com/library/qwen2.5:7b-instruct).
