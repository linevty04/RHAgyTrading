"""
Verification & Benchmark Utility for GPU Options Pricing Engine (RTX 4080 / CUDA + CPU fallback).

Validates:
1. Analytical Black-Scholes vs GPU Monte Carlo pricing accuracy (< 2.0% tolerance).
2. Eastern-Time (`America/New_York`) continuous intraday 0-DTE `compute_effective_dte_years`
   eliminating the legacy 1/365-year floor inflation.
3. Live 64-step `GPUOptionsPricer.price_contracts_batched` kernel:
   - Bates (Stochastic-Vol + Jump-Diffusion) physical trajectories with continuous BSM +
     stochastic-vol Vega/Vomma repricing and Doob-symmetric barrier stopping.
   - Pure physical-measure POP (`phys_pop == mc_pop`) strictly separated from diagnostic
     risk-neutral Q-measure POP (`rn_mc_pop`).
   - 2-fold antithetic out-of-sample cross-validated optimal stopping EV (`pathwise_ev_dollars`).
   - Vectorized Longstaff-Schwartz American early-exercise valuation (`lsm_price`) and finite
     second-order cross-derivative Greeks (`vanna`, `charm`, `vomma`, `speed`).

Safe to import from non-GPU virtual environments (e.g. `.venv-control` where `torch` is absent
or mocked in `sys.modules`): automatically delegates execution to the configured GPU Python
runtime (`TRADING_GPU_PYTHON` or Forge CUDA venv) when real PyTorch is not loaded in-process.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo


REPO_ROOT_PY = Path(__file__).resolve().parent.parent
DEFAULT_CI_VENV_PYTHON = str(REPO_ROOT_PY / ".venv-ci" / "Scripts" / "python.exe")
DEFAULT_GPU_PYTHON = DEFAULT_CI_VENV_PYTHON if Path(DEFAULT_CI_VENV_PYTHON).is_file() else r"C:\pinokio\api\stable-diffusion-webui-forge\app\venv\Scripts\python.exe"


def _ensure_campaign_import_path() -> None:
    campaign_dir = str(Path(__file__).resolve().parent)
    repo_root = str(Path(__file__).resolve().parent.parent)
    if campaign_dir not in sys.path:
        sys.path.insert(0, campaign_dir)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def _has_real_torch() -> bool:
    """Returns True only when a genuine PyTorch C-extension module (not a MagicMock) is importable."""
    try:
        import torch as _t  # type: ignore

        ver = getattr(_t, "__version__", None)
        tensor_cls = getattr(_t, "Tensor", None)
        return isinstance(ver, str) and len(ver) > 0 and isinstance(tensor_cls, type)
    except Exception:
        return False


def _resolve_gpu_python() -> Optional[str]:
    env_py = os.environ.get("TRADING_GPU_PYTHON", "").strip()
    if env_py and Path(env_py).is_file():
        return env_py
    if Path(DEFAULT_CI_VENV_PYTHON).is_file():
        return DEFAULT_CI_VENV_PYTHON
    if Path(DEFAULT_GPU_PYTHON).is_file():
        return DEFAULT_GPU_PYTHON
    return None


def _evaluate_in_process(fast: bool = False, device: Optional[str] = None) -> Dict[str, Any]:
    _ensure_campaign_import_path()
    import torch  # type: ignore
    from gpu_options_pricer import GPUOptionsPricer

    target_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    pricer = GPUOptionsPricer(device=target_device)
    hw_status = pricer.get_hardware_status()

    # 1. Analytical Black-Scholes vs GPU Monte Carlo benchmark
    spot = 100.0
    strike = 100.0
    dte_years = 30.0 / 365.0
    r = 0.05
    iv = 0.30

    bs_call, bs_greeks = pricer.black_scholes_analytical(spot, strike, dte_years, r, iv, "call")
    mc_paths = (500_000 if fast else 5_000_000) if pricer.is_cuda else (50_000 if fast else 100_000)

    t0 = time.perf_counter()
    mc_res = pricer.price_monte_carlo(
        spot=spot,
        strike=strike,
        dte_years=dte_years,
        risk_free_rate=r,
        iv=iv,
        option_type="call",
        paths=mc_paths,
        seed=42,
    )
    mc_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    error_pct = abs(mc_res.price - bs_call) / max(bs_call, 1e-8) * 100.0
    assert error_pct < 2.0, f"Monte Carlo price error {error_pct:.4f}% exceeds 2.0% tolerance"

    # 2. Eastern-Time intraday 0-DTE T-floor elimination check (15:00 ET = 60 mins to 16:00 ET close)
    et_3pm = datetime(2026, 11, 12, 15, 0, 0, tzinfo=ZoneInfo("America/New_York"))
    dte_0dte_3pm_yrs = pricer.compute_effective_dte_years("2026-11-12", now_dt=et_3pm)
    expected_60m_yrs = 60.0 / (365.0 * 1440.0)
    assert abs(dte_0dte_3pm_yrs - expected_60m_yrs) < 1e-9, (
        f"Expected 60m intraday 0-DTE years {expected_60m_yrs:.9f}, got {dte_0dte_3pm_yrs:.9f}"
    )
    assert dte_0dte_3pm_yrs < (1.0 / 365.0) * 0.10, "0-DTE 15:00 ET T must not use legacy 1/365 floor"

    # 3. 64-step batched Bates + Stochastic-Vol Vega/Vomma + LSM + 2-fold OOS CV + pure phys_pop check
    batch_paths = (16_384 if fast else 65_536) if pricer.is_cuda else (4_096 if fast else 16_384)
    batch_steps = 64
    batch_specs = [
        {
            "contract_id": "BENCH_BULL_CALL",
            "symbol": "SPY",
            "spot": 100.0,
            "strike": 100.0,
            "bid": 2.36,
            "ask": 2.44,
            "iv": 0.35,
            "iv_eff": 0.35,
            "dte_days": 14.0,
            "option_type": "call",
            "sentiment_score": 0.90,
            "order_flow_imbalance": 0.85,
            "mu_eff": 0.65,
            "lambda_eff": 3.5,
            "mu_j_eff": 0.06,
            "sigma_j": 0.06,
        },
        {
            "contract_id": "BENCH_BEAR_CALL",
            "symbol": "SPY",
            "spot": 100.0,
            "strike": 100.0,
            "bid": 2.36,
            "ask": 2.44,
            "iv": 0.35,
            "iv_eff": 0.35,
            "dte_days": 14.0,
            "option_type": "call",
            "sentiment_score": -0.90,
            "order_flow_imbalance": -0.85,
            "mu_eff": -0.55,
            "lambda_eff": 3.5,
            "mu_j_eff": 0.06,
            "sigma_j": 0.06,
        },
    ]

    t_batch = time.perf_counter()
    batched = pricer.price_contracts_batched(
        batch_specs=batch_specs,
        paths=batch_paths,
        steps=batch_steps,
        risk_free_rate=0.045,
        tp_pct=0.35,
        sl_pct=0.28,
    )
    batch_elapsed_ms = (time.perf_counter() - t_batch) * 1000.0

    assert len(batched) == 2, f"Expected 2 batched contract outputs, got {len(batched)}"
    bull, bear = batched[0], batched[1]

    # Pure physical POP invariance & separation from Q-measure POP (CRN across identical Q-params)
    assert bull["mc_pop"] == bull["phys_pop"], "mc_pop must equal pure physical phys_pop"
    assert bear["mc_pop"] == bear["phys_pop"], "mc_pop must equal pure physical phys_pop"
    assert 0.0 < bull["phys_pop"] < 1.0 and 0.0 < bull["rn_mc_pop"] < 1.0
    assert abs(bull["rn_mc_pop"] - bear["rn_mc_pop"]) < 1e-4, (
        f"Risk-neutral Q-POP must be invariant to physical drift: {bull['rn_mc_pop']} vs {bear['rn_mc_pop']}"
    )
    assert bull["phys_pop"] > bear["phys_pop"] + 0.05, (
        f"Bullish physical POP ({bull['phys_pop']}) must exceed bearish physical POP ({bear['phys_pop']})"
    )
    assert bull["phys_pop"] != bull["rn_mc_pop"], "phys_pop must remain distinct from risk-neutral rn_mc_pop"

    # 2-fold OOS CV optimal stopping EV monotonicity, Snell-Envelope EV & LSM / tail sanity
    assert bull["pathwise_ev_dollars"] > bear["pathwise_ev_dollars"], (
        f"Bullish OOS EV (${bull['pathwise_ev_dollars']}) must exceed bearish OOS EV (${bear['pathwise_ev_dollars']})"
    )
    assert float(bull.get("gpu_snell_ev", 0.0)) > 0.0, (
        f"Aligned catalyst call expected positive Snell-Envelope optimal stopping EV, got ${bull.get('gpu_snell_ev')}"
    )
    assert float(bull.get("gpu_snell_ev", 0.0)) > float(bear.get("gpu_snell_ev", 0.0)), (
        f"Bullish Snell EV (${bull.get('gpu_snell_ev')}) must exceed bearish Snell EV (${bear.get('gpu_snell_ev')})"
    )
    assert bull["lsm_price"] >= bull["rn_mc_price"] - 0.15, (
        f"American LSM price ({bull['lsm_price']}) fell materially below European RN price ({bull['rn_mc_price']})"
    )
    assert bull["cvar_99"] > 0.0, f"Expected positive 99% CVaR tail metric, got {bull['cvar_99']}"
    for greek_key in ("vanna", "charm", "vomma", "speed"):
        assert math.isfinite(float(bull[greek_key])), f"Non-finite second-order Greek: {greek_key}"

    return {
        "passed": True,
        "ok": True,
        "delegated_subprocess": False,
        "device": str(pricer.device),
        "device_name": pricer.device_name,
        "is_cuda": bool(pricer.is_cuda),
        "hardware_status": hw_status,
        "bs_price": round(float(bs_call), 6),
        "bs_delta": round(float(bs_greeks["delta"]), 6),
        "bs_gamma": round(float(bs_greeks["gamma"]), 6),
        "mc_price": round(float(mc_res.price), 6),
        "mc_pop": round(float(mc_res.pop), 4),
        "mc_delta": round(float(mc_res.delta), 6),
        "mc_gamma": round(float(mc_res.gamma), 6),
        "mc_paths": int(mc_paths),
        "bs_error_pct": round(float(error_pct), 4),
        "mc_runtime_ms": round(float(mc_elapsed_ms), 2),
        "mc_kernel_ms": round(float(mc_res.execution_time_ms), 2),
        "dte_0dte_3pm_yrs": float(dte_0dte_3pm_yrs),
        "batched_steps": int(batch_steps),
        "batched_paths": int(batch_paths),
        "batched_runtime_ms": round(float(batch_elapsed_ms), 2),
        "phys_pop": float(bull["phys_pop"]),
        "rn_mc_pop": float(bull["rn_mc_pop"]),
        "bear_phys_pop": float(bear["phys_pop"]),
        "bear_rn_mc_pop": float(bear["rn_mc_pop"]),
        "bull_pathwise_ev_dollars": float(bull["pathwise_ev_dollars"]),
        "bear_pathwise_ev_dollars": float(bear["pathwise_ev_dollars"]),
        "optimal_tp_pct": float(bull["optimal_tp_pct"]),
        "lsm_price": float(bull["lsm_price"]),
        "rn_mc_price": float(bull["rn_mc_price"]),
        "cvar_99": float(bull["cvar_99"]),
    }


def evaluate_pricer(fast: bool = False, device: Optional[str] = None) -> Dict[str, Any]:
    """
    Programmatic entrypoint validating analytical BSM vs GPU Monte Carlo, Eastern-Time intraday
    0-DTE T computation, and 64-step batched Bates + LSM + 2-fold OOS CV pricing.

    Automatically delegates to the Forge CUDA Python environment via subprocess when called from
    a lightweight control venv without real PyTorch installed (or when `sys.modules['torch']` is mocked).
    """
    if _has_real_torch():
        return _evaluate_in_process(fast=fast, device=device)

    gpu_python = _resolve_gpu_python()
    if not gpu_python:
        raise RuntimeError(
            "PyTorch is not installed in the active Python environment and no GPU Python runtime "
            f"was found at TRADING_GPU_PYTHON or '{DEFAULT_GPU_PYTHON}'."
        )

    cmd = [gpu_python, str(Path(__file__).resolve()), "--json"]
    if fast:
        cmd.append("--fast")
    if device:
        cmd.extend(["--device", str(device)])

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Delegated GPU pricer verification failed (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("Delegated GPU pricer verification produced empty output.")

    payload = json.loads(lines[-1])
    payload["delegated_subprocess"] = True
    assert payload.get("passed") is True, f"Delegated GPU pricer check did not pass: {payload}"
    return payload


def run_benchmark(fast: bool = False, device: Optional[str] = None) -> Dict[str, Any]:
    """Runs the full GPU options pricer verification benchmark and prints telemetry."""
    res = evaluate_pricer(fast=fast, device=device)
    print(f"Initializing GPUOptionsPricer on device: {res['device']} ({res['device_name']})")
    if res.get("hardware_status"):
        print(f"Hardware Status: {res['hardware_status']}")
    print(f"Analytical BS Call Price: {res['bs_price']:.4f}")
    print(f"Monte Carlo Call Price ({res['mc_paths']:,} paths): {res['mc_price']:.4f}")
    print(f"MC Error vs BS: {res['bs_error_pct']:.4f}% | Runtime: {res['mc_runtime_ms']:.2f} ms")
    print(
        f"64-Step Batched Bates Kernel ({res['batched_paths']:,} paths, {res['batched_steps']} steps): "
        f"phys_pop={res['phys_pop']:.2%} vs rn_mc_pop={res['rn_mc_pop']:.2%} | "
        f"bull_OOS_EV=${res['bull_pathwise_ev_dollars']:.2f} vs bear_OOS_EV=${res['bear_pathwise_ev_dollars']:.2f} | "
        f"LSM={res['lsm_price']:.4f} | Runtime: {res['batched_runtime_ms']:.2f} ms"
    )
    print(f"Intraday 0-DTE (15:00 ET -> 16:00 ET) T_years: {res['dte_0dte_3pm_yrs']:.8f}")
    print("PASS: GPU Options Pricer verification successful.")
    return res


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify GPUOptionsPricer accuracy and 64-step batched kernel.")
    parser.add_argument("--json", action="store_true", help="Emit single-line JSON result payload.")
    parser.add_argument("--fast", action="store_true", help="Use reduced path counts for rapid CI/unit checks.")
    parser.add_argument("--device", type=str, default=None, help="Explicit torch device override (e.g. cuda:0, cpu).")
    args = parser.parse_args(argv)

    if args.json:
        res = evaluate_pricer(fast=args.fast, device=args.device)
        print(json.dumps(res, sort_keys=True))
        return 0

    run_benchmark(fast=args.fast, device=args.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
