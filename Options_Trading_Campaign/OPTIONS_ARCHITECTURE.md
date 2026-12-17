# Level 2 Cash-Backed Options Architecture (Account XXXX)

Authoritative architecture reference for the autonomous 15-minute Level 2 options scanning, GPU stochastic pricing, risk budgeting, pre-trade broker simulation, and exit lifecycle pipeline across `Options_Trading_Campaign/` and `trading_control/`.

---

## 1. Account & Regulatory Invariants

- **Authorized Brokerage Account**: Robinhood Individual Account `••••XXXX` (`account_number = "YOUR_RH_ACCOUNT_ID"`), Level 2 Options enabled.
- **Quarantined Account**: Crypto Account `YOUR_CRYPTO_ACCOUNT_ID` (`$0.00` balance) is strictly off-limits; zero cross-account capital or order routing is permitted.
- **100% Cash-Backed Long-Debit Invariant**:
  - Every opening order enforces `side = "buy"`, `position_effect = "open"`, `direction = "debit"`, `type = "limit"`, `time_in_force = "gfd"`, `market_hours = "regular_hours"`.
  - Naked short calls, uncovered puts, multi-leg credit spreads, margin borrowing, and shorting are rejected by `OptionsRiskGuard` (`Options_Trading_Campaign/risk_guard.py`) and execution pre-checks (`trading_control/execution.py`).
  - Maximum possible loss per contract is strictly bounded by upfront debit premium paid (`limit_price * 100 * quantity`).
- **Regulatory & Market Data Disclosures**:
  - Live options pricing and Greeks originate from consolidated OPRA / market-maker feeds via Robinhood MCP (`get_option_chains`, `get_option_instruments`, `get_option_quotes` batched at `<= 20` UUIDs per request to preserve prior closes).
  - Pre-trade simulation (`review_option_order`) and live execution (`place_option_order`) enforce FINRA Rule 2360 / OCC Characteristics & Risks of Standardized Options governance and capture OCC/ORF/SEC/FINRA TAF regulatory fees on close fills.

---

## 2. Timezone, Regular Session & Continuous Intraday DTE (`America/New_York`)

All session gates, expiration rollovers, and time-to-expiry (`T`) calculations use IANA `ZoneInfo("America/New_York")` (`EST = UTC-5` / `EDT = UTC-4` DST-safe):

1. **Regular Session Window**: `09:30:00` – `16:00:00 ET` Monday–Friday (`trading_control/options_worker.py`, `Options_Trading_Campaign/gpu_options_pricer.py`, `engine/options_campaign_bridge.py`).
2. **Continuous Intraday 0-DTE Time-to-Expiry (`GPUOptionsPricer.compute_effective_dte_years`)**:
   - Eliminates the legacy `1 / 365` day floor that inflated late-session 0-DTE $\sqrt{T}$ by $1.9\times\text{–}4.9\times$.
   - Computes exact remaining minutes until `16:00:00 ET` on expiration date (`eff_mins / (365.0 * 1440.0)`), clamping only to a `0.5`-minute numerical stability epsilon (`0.5 / (365 * 1440)` years) at or past expiry.
   - Prevents UTC-midnight rollover errors (e.g., after `19:00 ET` when UTC date advances to tomorrow while ET date has not).
3. **3:00 PM ET (`15:00 ET`) 0-DTE Expiration Defense**:
   - At `>= 15:00 ET` on expiration day: new 0-DTE entries are blocked and open 0-DTE positions trigger mandatory protective exit (`0dte_3pm_defense`) ahead of Robinhood's `15:30 ET` (`sellout_time_to_expiration = 1800s`) forced closeout window.

---

## 3. Fused 64-Step GPU Stochastic Pricing Engine (`gpu_options_pricer.py`)

`GPUOptionsPricer` executes on `NVIDIA GeForce RTX 4080` (`cuda:0`, TF32 enabled, automatic CPU fallback) using Owen-scrambled Sobol quasi-Monte Carlo, antithetic variates, and Common Random Numbers (CRN).

### 3.1 Candidate Qualification & Deterministic GPU Batch Selection (`options_worker.py`)
- Chain quotes are filtered through liquidity, spread, delta, and structural gates first to mark `pre_gpu_qualified` contracts.
- Only `pre_gpu_qualified` contracts are ranked into the **top-75 GPU batch** (`price_contracts_batched`), guaranteeing deterministic candidate coverage and ensuring **zero un-enriched rows** can ever receive `execution_eligible = True`.

### 3.2 `GPUOptionsPricer.price_contracts_batched` (64-Step Bates + Stoch-Vol Vega/Vomma + 2-Fold OOS CV)
For a batch of $B$ candidates across $N_{\text{paths}} = 65,536$ (divisible by 4) and $N_{\text{steps}} = 64$:

1. **Cross-Strike IV Smile Manifold (`fit_iv_smile_manifold`)**:
   - Fits arbitrage-regularized total implied variance $w(k) = a + b k + c k^2$ ($c \ge 0$ butterfly convexity clamp) in log-forward moneyness $k = \ln(K / F)$ to extract `iv_surface_residual`, `skew_slope`, and `smile_convexity`.
2. **Multi-Modal Drift & Jump Conditioning (`condition_parameters`)**:
   - Conditions physical drift $\mu_{\text{eff}}$ and jump intensity $\lambda_{\text{eff}}, \mu_{J,\text{eff}}$ on real-time NLP news sentiment and Level 2 Order Flow Imbalance (OFI).
3. **Risk-Neutral ($\mathbb{Q}$) Pricing, American LSM & Tail Risk**:
   - Compensated Merton jump-diffusion terminal distribution yields European `rn_mc_price`, diagnostic `rn_mc_pop` ($\mathbb{Q}$-measure ITM probability), and `99% CVaR` (`cvar_99`).
   - Vectorized batched **Longstaff-Schwartz (LSM)** backward induction yields American `lsm_price` and `early_exercise_premium`.
4. **Physical-Measure ($\mathbb{P}$) 64-Step Bates Trajectory & Repricing**:
   - Simulates correlated Heston stochastic variance $v_t$ (with skew-consistent negative spot-vol correlation $\rho$) plus compound Poisson jumps under $\mu_{\text{eff}}$.
   - At every step $t \in \{1, \dots, 64\}$, reprices the option continuously from entry mid to terminal intrinsic using exact pathwise BSM plus **stochastic-volatility Vega + Vomma Taylor expansion**:
     $$V_t \approx V_{\text{BSM}}(S_t, \tau_t, \sigma_0) + \mathcal{V}_t (\sqrt{v_t} - \sigma_0) + \tfrac{1}{2}\text{Vomma}_t (\sqrt{v_t} - \sigma_0)^2 + \text{gap}_0 e^{-2 t / N}$$
     eliminating artificial step-$N$ intrinsic cliffs and capturing intraday volatility-burst convexity.
5. **Pure Physical POP vs Diagnostic $\mathbb{Q}$-POP**:
   - `phys_pop` (aliased as `mc_pop` and persisted as `gpu_mc_pop`) is the **pure physical-measure** probability that terminal or stopped payoff clears ask-side entry cost—never blended with risk-neutral `rn_mc_pop` (`gpu_rn_pop`).
6. **Doob-Symmetric Barrier Execution & 2-Fold Antithetic Out-of-Sample CV (`pathwise_ev_dollars`)**:
   - Evaluates candidate take-profit targets across a 6-point grid (`+18%` to `+75%`) against the protective stop barrier using symmetric gap-overshoot weighting (`tp_exec = 0.40 * target + 0.60 * V_hit`, `sl_exec = 0.60 * stop + 0.40 * V_hit`) to preserve martingale zero-EV invariance under jump-diffusion when $\mu_{\text{eff}} = r$ and spread $= 0$.
   - Splits antithetic pairs cleanly into Fold A and Fold B; selects optimal TP on Fold A to score out-of-sample on Fold B (and vice versa) to eliminate in-sample max-selection bias in `pathwise_ev_dollars`.
7. **Higher-Order Greeks (`compute_second_order_greeks`)**:
   - Analytical `vanna` ($\partial \Delta / \partial \sigma$), `charm` ($-\partial \Delta / \partial t$), `vomma` ($\partial^2 V / \partial \sigma^2$), and `speed` ($\partial \Gamma / \partial S$).

---

## 4. Quarter-Kelly Sizing & Portfolio Risk Guard (`risk_guard.py`)

- **Fractional Quarter-Kelly Formula**:
  $$f^* = \max\left(0,\; 0.25 \times \left(p - \frac{1 - p}{b}\right)\right)$$
  where $p = \text{phys\_pop}$ and $b$ is the expected win/loss payoff ratio, capped at `option_risk_fraction = 0.075` (`7.5%` of allocatable option equity).
- **Capital Corridor & Continuation Floor**:
  - Target per-position notional corridor: **`$100.00` – `$250.00`** (`min_contract_dollars` to `max_contract_dollars`).
  - Cash continuation padding floor: **`$1,000.00`** (`options_continuation_padding_usd`) reserved untouched after debit deduction.
  - Portfolio concurrency caps: max **2** open option contracts total, max **1** option position per underlying symbol, max **10%** portfolio option allocation.

---

## 5. Pre-Trade Simulation, Idempotent Execution & Partial-Fill Accounting (`service.py`, `execution.py`)

1. **Mandatory Pre-Trade Gate (`review_option_order`)**:
   - Every candidate order must pass `review_option_order` returning an explicitly empty `order_checks == {}` dictionary (validated by `Options_Trading_Campaign/simulate_pretrade_order.py` and `trading_control/execution.py`). Any non-empty check key, missing `order_checks`, or rejected state aborts dispatch immediately.
2. **UUIDv4 `ref_id` Idempotency (`place_option_order`)**:
   - Fresh UUIDv4 `ref_id` generated per logical order; network timeouts retry with the **exact same `ref_id`** to prevent duplicate fills.
3. **Partial-Fill + Cancel Close Accounting**:
   - Close orders track incremental `processed_quantity` across multi-order lifecycle slices, accumulating multi-order close VWAP, realized PnL, regulatory fees (`OCC` / `ORF` / `SEC` / `FINRA TAF`), and normalized exit reasons (`normalize_exit_reason`) without stranding residual contracts or double-counting partial fills.

---

## 6. Protective Exit Lifecycle (`option_sim_tracker.py` & Live Monitor)

Evaluated continuously during regular market hours in strict priority order:

1. **0-DTE `15:00 ET` Expiration Defense**: Mandatory close at/after `3:00 PM ET` on expiration date.
2. **Calibrated Hard Stop-Loss (`-28%` / `-30%` via `eff_stop`) with Tick-Aware Spread Guard**:
   - Uses regime-calibrated `eff_stop` (`-28%` standard / `-30%` high-IV catalyst) rather than legacy uncalibrated `-35%`.
   - Suppresses phantom wide-spread stop-outs on low-premium contracts when raw spread exceeds `max($0.15, 35% of mid)` unless bid itself breaches catastrophic floor.
3. **Snell Envelope / Optimal-Stopping Exits**:
   - `sim_peak_harvest`: Harvests gains when mark reaches GPU cross-validated `optimal_tp_pct` and intraday continuation edge decays.
   - `sim_divergence_stop`: Cuts exposure early when underlying order-flow/sentiment flips sharply against contract delta.
   - `sim_runner_extension`: Extends upper target under aligned high-momentum continuation while ratcheting trailing floor.
4. **Tiered High-Water-Mark (HWM) Profit Locks**:
   - Once unrealized return clears activation threshold (e.g. `+35%` / `+50%` HWM tiers), locks in gains on a `20%` giveback from peak mark.

---

## 7. Standalone Verification Utilities

- **`Options_Trading_Campaign/verify_gpu_pricer.py`**:
  - Exposes `evaluate_pricer(fast: bool = False) -> dict` and `run_benchmark(fast: bool = False) -> dict`.
  - Validates `< 2.0%` BSM vs GPU Monte Carlo accuracy, Eastern-Time intraday 0-DTE `compute_effective_dte_years`, and the 64-step `price_contracts_batched` kernel (`phys_pop == mc_pop` vs `rn_mc_pop`, 2-fold OOS CV `pathwise_ev_dollars`, `lsm_price`, and second-order Greeks).
  - Safe to import from `.venv-control` (auto-delegates to Forge CUDA Python when `torch` is absent or mocked).
- **`Options_Trading_Campaign/simulate_pretrade_order.py`**:
  - Exposes `evaluate_broker_review(review_response: dict) -> tuple[bool, str]` and `run_tests() -> dict` enforcing strict `order_checks == {}` clearance across both direct and nested MCP payloads.
