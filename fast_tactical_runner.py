#!/usr/bin/env python3
"""
Fast Tactical Runner (Experimental JAV-ZeroShot Trading Segment).
Executes high-speed microstructure-based buy/sell trading decisions on the ~$80 cash segment.
Strictly isolated from the core 14-day campaign.
"""

import os
import sys
import json
import logging
from datetime import datetime, timezone

ENGINE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine")
sys.path.append(ENGINE_DIR)

from quant_analyzer import RobinhoodBridge
from fast_tactical_engine import FastTacticalEngine

LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "fast_tactical.log")

def run(checkpoint_path: str = None, min_required_ticks: int = 5):
    print(f"[*] Starting Fast Tactical Runner at {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    eff_ckpt = checkpoint_path or os.environ.get("JAV_CHECKPOINT_PATH")
    bridge = RobinhoodBridge()
    try:
        engine = FastTacticalEngine(
            bridge,
            checkpoint_path=eff_ckpt,
            min_required_ticks=min_required_ticks,
        )
        result = engine.execute_fast_cycle()
        return result
    finally:
        bridge.close()

if __name__ == "__main__":
    run()
