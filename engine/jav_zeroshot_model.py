#!/usr/bin/env python3
"""
JAV-ZeroShot: Jump-Activity-Volatility Zero-Shot Microstructure & Micro-Burst Model.
Accelerated on NVIDIA GeForce RTX 4080 via PyTorch CUDA Tensor Cores.

Novel Features:
1. High-Frequency Realized Jump-Activity Decomposition:
   - Realized Variance (RV)
   - Jump-Robust Bipower Variation (BV)
   - Relative Jump Variance Ratio (R_J)
   - Jump Directional Asymmetry Index (Delta_jump)
2. Level 2 Microstructure Order Book Tensor:
   - Order Flow Imbalance (OFI)
   - Bid/Ask Book Slope Differential
   - Weighted Mid-Price Micro-Drift
3. Zero-Shot Random Fourier & Orthogonal Latent Tensor Embedder:
   - Projects non-linear microstructure features onto invariant orthogonal latent subspaces
   - Evaluates micro-burst probability P(burst >= +2.0% in delta_t) without overfitting
"""
from __future__ import annotations

import os
import sys
import math
import time
import logging
from typing import Dict, List, Any, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
    HAS_CUDA = torch.cuda.is_available()
    DEVICE = torch.device("cuda" if HAS_CUDA else "cpu")
except ImportError:
    torch = None
    HAS_TORCH = False
    HAS_CUDA = False
    DEVICE = None

logger = logging.getLogger("jav-zeroshot")


class JAVZeroShotNetwork(nn.Module if HAS_TORCH else object):
    """
    Zero-shot orthogonal projection and spatial self-attention network
    for micro-jump volatility burst detection.
    """
    def __init__(self, in_features: int = 12, latent_dim: int = 64, num_heads: int = 4):
        if not HAS_TORCH:
            return
        super().__init__()
        self.in_features = in_features
        self.latent_dim = latent_dim
        
        # Fixed orthogonal basis projection (zero-shot random projection preserving inner products)
        torch.manual_seed(42)
        ortho_weight = torch.empty(latent_dim, in_features)
        nn.init.orthogonal_(ortho_weight)
        self.register_buffer("ortho_basis", ortho_weight)
        
        # Non-linear adaptive tensor head
        self.norm = nn.LayerNorm(latent_dim)
        self.attn = nn.MultiheadAttention(embed_dim=latent_dim, num_heads=num_heads, batch_first=True)
        self.fc1 = nn.Linear(latent_dim, latent_dim)
        self.fc2 = nn.Linear(latent_dim, 32)
        
        # Heads: 
        # 1. Burst Direction & Probability (Sigmoid for P(Upward Jump >= 2.0%))
        # 2. Expected Drift Velocity (Real value: %/hr)
        # 3. Microstructure Fragility Index [0, 1]
        self.head_burst = nn.Linear(32, 1)
        self.head_velocity = nn.Linear(32, 1)
        self.head_fragility = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Supports multi-step sequences [batch, seq_len, in_features] (seq_len >= 2 for attention)
        # or single feature vectors [batch, in_features] (skips degenerate seq_len==1 self-attention).
        if x.dim() == 3 and x.size(1) >= 2:
            z = self.norm(F.linear(x, self.ortho_basis))  # [batch, seq_len, latent_dim]
            attn_out, _ = self.attn(z, z, z)
            pooled = attn_out[:, -1, :]
        else:
            x_2d = x.squeeze(1) if x.dim() == 3 else x
            pooled = self.norm(F.linear(x_2d, self.ortho_basis))

        h = F.gelu(self.fc1(pooled))
        h = F.gelu(self.fc2(h))

        prob_burst = torch.sigmoid(self.head_burst(h)).squeeze(-1)
        expected_vel = self.head_velocity(h).squeeze(-1)
        fragility = torch.sigmoid(self.head_fragility(h)).squeeze(-1)

        return prob_burst, expected_vel, fragility


def save_calibrated_checkpoint(
    model: "JAVZeroShotNetwork",
    checkpoint_path: str,
    calibration: Dict[str, Any],
    checkpoint_id: Optional[str] = None,
) -> str:
    """Persists a verified calibrated JAVZeroShotNetwork checkpoint."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to save JAVZeroShotNetwork checkpoints")
    payload = {
        "schema_version": 1,
        "checkpoint_id": checkpoint_id or os.path.basename(checkpoint_path),
        "in_features": int(model.in_features),
        "latent_dim": int(model.latent_dim),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "calibration": dict(calibration or {}),
    }
    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)
    torch.save(payload, checkpoint_path)
    return checkpoint_path


class JAVZeroShotEngine:
    """
    High-frequency Jump Activity & Volatility analyzer coupled with
    strictly checkpoint-gated neural inference (CPU/GPU parity enforced).
    NEVER runs randomly initialized neural weights to emit live burst probabilities!
    """
    def __init__(self, device: Optional[str] = None, checkpoint_path: Optional[str] = None):
        self.device = torch.device(device) if (device and HAS_TORCH) else DEVICE
        self.has_cuda = bool(HAS_CUDA and (self.device.type == "cuda" if self.device else False))
        self.checkpoint_path: Optional[str] = checkpoint_path
        self.checkpoint_loaded: bool = False
        self.calibrated: bool = False
        self.neural_inference_enabled: bool = False
        self.checkpoint_metadata: Dict[str, Any] = {}
        self.model: Optional[JAVZeroShotNetwork] = None

        if HAS_TORCH and checkpoint_path:
            self.load_checkpoint(checkpoint_path)

    def load_checkpoint(self, checkpoint_path: str) -> bool:
        """
        Loads and validates a trained checkpoint with explicit calibration metadata.
        Requires:
        - Existing readable file
        - Valid state_dict matching JAVZeroShotNetwork strictly
        - calibration.calibrated is True, calibration.sample_count >= 1, and calibration evidence
        """
        self.checkpoint_path = checkpoint_path
        self.checkpoint_loaded = False
        self.calibrated = False
        self.neural_inference_enabled = False
        self.checkpoint_metadata = {}
        self.model = None

        if not HAS_TORCH:
            logger.warning("[JAV] PyTorch unavailable; cannot load checkpoint %s", checkpoint_path)
            return False
        if not checkpoint_path or not os.path.isfile(checkpoint_path):
            logger.warning("[JAV] Checkpoint file not found: %s; neural inference disabled.", checkpoint_path)
            return False

        try:
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if not isinstance(ckpt, dict):
                logger.warning("[JAV] Invalid checkpoint container at %s", checkpoint_path)
                return False
            state_dict = ckpt.get("state_dict")
            calib = ckpt.get("calibration")
            if not isinstance(state_dict, dict) or not state_dict:
                logger.warning("[JAV] Missing state_dict in checkpoint %s", checkpoint_path)
                return False
            if not isinstance(calib, dict) or calib.get("calibrated") is not True:
                logger.warning("[JAV] Checkpoint %s lacks calibration.calibrated=True; neural inference disabled.", checkpoint_path)
                return False
            sample_count = int(calib.get("sample_count") or 0)
            has_evidence = any(
                calib.get(k) is not None
                for k in ("brier_score", "ece", "calibration_method", "oos_auc", "log_loss")
            )
            if sample_count < 1 or not has_evidence:
                logger.warning(
                    "[JAV] Checkpoint %s missing calibration evidence (sample_count=%d); neural inference disabled.",
                    checkpoint_path,
                    sample_count,
                )
                return False

            in_features = int(ckpt.get("in_features") or 12)
            latent_dim = int(ckpt.get("latent_dim") or 64)
            net = JAVZeroShotNetwork(in_features=in_features, latent_dim=latent_dim)
            net.load_state_dict(state_dict, strict=True)
            net = net.to(self.device)
            net.eval()

            self.model = net
            self.checkpoint_loaded = True
            self.calibrated = True
            self.neural_inference_enabled = True
            self.checkpoint_metadata = {
                "checkpoint_id": str(ckpt.get("checkpoint_id") or os.path.basename(checkpoint_path)),
                "calibration": dict(calib),
            }
            logger.info(
                "[JAV] Verified calibrated checkpoint loaded (%s, samples=%d, device=%s).",
                self.checkpoint_metadata["checkpoint_id"],
                sample_count,
                self.device,
            )
            return True
        except Exception as e:
            logger.warning("[JAV] Failed to load verified checkpoint %s: %s", checkpoint_path, e)
            self.model = None
            self.checkpoint_loaded = False
            self.calibrated = False
            self.neural_inference_enabled = False
            return False

    def compute_jav_metrics(self, price_series: List[float], volumes: Optional[List[float]] = None) -> Dict[str, float]:
        """
        Calculates Realized Variance, Bipower Variation, and Relative Jump Variance.
        """
        if len(price_series) < 5:
            return {
                "realized_variance": 0.0,
                "bipower_variation": 0.0,
                "jump_variance": 0.0,
                "jump_ratio": 0.0,
                "jump_asymmetry": 0.0,
                "recent_volatility": 0.20
            }

        prices = np.array(price_series, dtype=np.float64)
        log_rets = np.diff(np.log(prices))
        n = len(log_rets)
        
        # Realized Variance
        rv = float(np.sum(log_rets ** 2))
        
        # Bipower Variation (jump-robust estimator)
        # mu1 = sqrt(2/pi) approx 0.7978846
        mu1 = np.sqrt(2.0 / np.pi)
        abs_rets = np.abs(log_rets)
        bv = float((mu1 ** -2) * np.sum(abs_rets[1:] * abs_rets[:-1]))
        
        # Jump Variance (non-negative)
        jv = max(0.0, rv - bv)
        
        # Relative Jump Ratio
        jump_ratio = jv / (rv + 1e-9)
        
        # Jump Directional Asymmetry
        pos_var = float(np.sum(log_rets[log_rets > 0] ** 2))
        neg_var = float(np.sum(log_rets[log_rets < 0] ** 2))
        jump_asymmetry = (pos_var - neg_var) / (rv + 1e-9)
        
        # Annualized recent volatility estimate (assuming 5-min intervals, ~78 per day, 252 days)
        ann_vol = float(np.std(log_rets) * np.sqrt(78 * 252))
        ann_vol = max(0.10, min(ann_vol, 2.50))
        
        return {
            "realized_variance": rv,
            "bipower_variation": bv,
            "jump_variance": jv,
            "jump_ratio": jump_ratio,
            "jump_asymmetry": jump_asymmetry,
            "recent_volatility": ann_vol
        }

    def compute_book_microstructure(self, price_book: Dict[str, Any]) -> Dict[str, float]:
        """
        Parses Level 2 order book bids and asks to compute Order Flow Imbalance (OFI),
        weighted mid-price, spread, and liquidity slopes.
        """
        bids = price_book.get("bids", [])
        asks = price_book.get("asks", [])
        
        if not bids or not asks:
            return {
                "spread_bps": 5.0,
                "order_flow_imbalance": 0.0,
                "weighted_mid_drift_bps": 0.0,
                "bid_ask_slope_ratio": 1.0,
                "total_bid_depth": 0.0,
                "total_ask_depth": 0.0
            }
        
        # Extract top 5 levels
        bid_px = [float(b.get("price", 0.0)) for b in bids[:5]]
        bid_vol = [float(b.get("quantity", 0.0)) for b in bids[:5]]
        ask_px = [float(a.get("price", 0.0)) for a in asks[:5]]
        ask_vol = [float(a.get("quantity", 0.0)) for a in asks[:5]]
        
        best_bid = bid_px[0] if bid_px else 1.0
        best_ask = ask_px[0] if ask_px else 1.0
        mid = (best_bid + best_ask) / 2.0
        spread = best_ask - best_bid
        spread_bps = (spread / mid) * 10000.0 if mid > 0 else 0.0
        
        total_bid_v = sum(bid_vol)
        total_ask_v = sum(ask_vol)
        total_v = total_bid_v + total_ask_v
        
        # Order Flow Imbalance (-1 to +1)
        ofi = (total_bid_v - total_ask_v) / (total_v + 1e-6)
        
        # Weighted mid price
        w_mid = (best_bid * total_ask_v + best_ask * total_bid_v) / (total_v + 1e-6) if total_v > 0 else mid
        w_mid_drift_bps = ((w_mid - mid) / mid) * 10000.0 if mid > 0 else 0.0
        
        # Depth slopes
        bid_slope = total_bid_v / (abs(best_bid - (bid_px[-1] if len(bid_px) > 1 else best_bid*0.99)) + 1e-4)
        ask_slope = total_ask_v / (abs((ask_px[-1] if len(ask_px) > 1 else best_ask*1.01) - best_ask) + 1e-4)
        slope_ratio = bid_slope / (ask_slope + 1e-4)
        
        return {
            "spread_bps": spread_bps,
            "order_flow_imbalance": ofi,
            "weighted_mid_drift_bps": w_mid_drift_bps,
            "bid_ask_slope_ratio": slope_ratio,
            "total_bid_depth": total_bid_v,
            "total_ask_depth": total_ask_v
        }

    def evaluate_ticker_zeroshot(
        self,
        symbol: str,
        current_price: float,
        price_history: List[float],
        price_book: Dict[str, Any],
        catalyst_score: Optional[float] = None,
        volume_surge: Optional[float] = None,
        feature_sequence: Optional[List[List[float]]] = None,
    ) -> Dict[str, Any]:
        """
        Runs JAV evaluation with strict checkpoint + calibration gating:
        - Verified loaded + calibrated checkpoint -> runs loaded model identically on CPU or CUDA.
        - Missing/uncalibrated checkpoint -> NEVER runs random weights; emits deterministic
          analytical fallback tagged checkpoint_loaded=False, calibrated=False.
        """
        t0 = time.perf_counter()

        observed_ticks = len(price_history) if price_history else 0
        insufficient_ticks = observed_ticks < 5
        catalyst_available = catalyst_score is not None
        volume_available = volume_surge is not None
        eff_catalyst = float(catalyst_score) if catalyst_available else 0.0
        eff_vol_surge = float(volume_surge) if volume_available else 1.0

        jav = self.compute_jav_metrics(price_history or [])
        micro = self.compute_book_microstructure(price_book or {})

        features = np.array([
            math.log(max(current_price, 0.5)) / 5.0,
            jav["realized_variance"] * 100.0,
            jav["bipower_variation"] * 100.0,
            jav["jump_ratio"],
            jav["jump_asymmetry"],
            jav["recent_volatility"],
            micro["spread_bps"] / 100.0,
            micro["order_flow_imbalance"],
            micro["weighted_mid_drift_bps"] / 10.0,
            math.log(max(micro["bid_ask_slope_ratio"], 0.01)),
            eff_catalyst,
            min(eff_vol_surge, 5.0) / 5.0
        ], dtype=np.float32)

        neural_used = False
        if (
            HAS_TORCH
            and self.model is not None
            and self.checkpoint_loaded
            and self.calibrated
            and self.neural_inference_enabled
        ):
            with torch.no_grad():
                if feature_sequence is not None and len(feature_sequence) >= 2:
                    seq_arr = np.asarray(feature_sequence, dtype=np.float32)
                    tensor_in = torch.from_numpy(seq_arr).unsqueeze(0).to(self.device)
                else:
                    tensor_in = torch.from_numpy(features).unsqueeze(0).to(self.device)
                p_burst, exp_vel, frag = self.model(tensor_in)
                prob_burst = float(p_burst.detach().cpu().item())
                expected_velocity = float(exp_vel.detach().cpu().item())
                fragility = float(frag.detach().cpu().item())
                neural_used = True
        else:
            # Deterministic analytical baseline identical on CPU and GPU (NEVER random weights)
            prob_burst = (
                0.5
                + 0.25 * micro["order_flow_imbalance"]
                + 0.15 * jav["jump_asymmetry"]
                + 0.10 * (jav["jump_ratio"] - 0.5)
            )
            prob_burst = max(0.01, min(0.99, prob_burst))
            expected_velocity = (micro["order_flow_imbalance"] * 2.0 + jav["jump_asymmetry"]) * 1.5
            fragility = max(0.05, min(0.95, micro["spread_bps"] / 50.0))

        dt_ms = (time.perf_counter() - t0) * 1000.0

        # Composite tactical score [0, 100] (uses observed volume surge only when available)
        vol_term = (min(eff_vol_surge, 3.0) / 3.0 * 15.0) if volume_available else 0.0
        tactical_score = (
            prob_burst * 45.0
            + max(0.0, micro["order_flow_imbalance"]) * 25.0
            + jav["jump_ratio"] * 15.0
            + vol_term
        )

        # Fast scalp target (+1.8% to +3.5%) and tight stop (-1.4% to -2.2%)
        fast_tp_pct = round(max(1.8, min(3.5, 1.8 + prob_burst * 1.5)), 2)
        fast_sl_pct = round(max(1.4, min(2.2, 1.4 + fragility * 0.8)), 2)

        fast_tp_price = round(current_price * (1.0 + fast_tp_pct / 100.0), 2)
        fast_sl_price = round(current_price * (1.0 - fast_sl_pct / 100.0), 2)

        return {
            "symbol": symbol,
            "current_price": current_price,
            "tactical_score": round(tactical_score, 2),
            "prob_burst": round(prob_burst, 4),
            "expected_velocity_pct_hr": round(expected_velocity, 2),
            "fragility": round(fragility, 4),
            "jump_ratio": round(jav["jump_ratio"], 4),
            "jump_asymmetry": round(jav["jump_asymmetry"], 4),
            "order_flow_imbalance": round(micro["order_flow_imbalance"], 4),
            "spread_bps": round(micro["spread_bps"], 2),
            "fast_tp_pct": fast_tp_pct,
            "fast_tp_price": fast_tp_price,
            "fast_sl_pct": fast_sl_pct,
            "fast_sl_price": fast_sl_price,
            "latency_ms": round(dt_ms, 2),
            "model_mode": "calibrated_neural" if neural_used else "analytical_uncalibrated_fallback",
            "neural_inference_used": neural_used,
            "checkpoint_loaded": bool(self.checkpoint_loaded),
            "calibrated": bool(self.calibrated),
            "checkpoint_id": self.checkpoint_metadata.get("checkpoint_id") if neural_used else None,
            "device": str(self.device) if self.device is not None else "cpu",
            "observed_tick_count": observed_ticks,
            "insufficient_ticks": insufficient_ticks,
            "catalyst_available": catalyst_available,
            "volume_available": volume_available,
        }


if __name__ == "__main__":
    print("Testing JAVZeroShotEngine on RTX 4080...")
    engine = JAVZeroShotEngine()
    test_px = [15.10, 15.12, 15.11, 15.14, 15.13, 15.18, 15.22, 15.20, 15.25]
    test_book = {
        "bids": [{"price": "15.24", "quantity": "5000"}, {"price": "15.23", "quantity": "8000"}],
        "asks": [{"price": "15.25", "quantity": "1200"}, {"price": "15.26", "quantity": "1500"}]
    }
    res = engine.evaluate_ticker_zeroshot("TEST", 15.25, test_px, test_book, catalyst_score=0.8, volume_surge=1.5)
    print("Result:", res)
