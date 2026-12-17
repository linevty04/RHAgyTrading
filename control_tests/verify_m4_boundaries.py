#!/usr/bin/env python3
"""
Standalone Empirical Verification Runner for Milestone 4 Boundary Transitions & Spread Guards.
Author: challenger_m4_1
Date: 2026-10-12
"""

import sys
import os
import zoneinfo
from datetime import datetime, timezone

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
ENGINE_DIR = os.path.join(REPO_ROOT, "engine")
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

from engine.executor import (
    get_current_market_session,
    is_market_in_weekend_recess,
    evaluate_spread_guard,
    calculate_uncrossed_limit_price
)
from trading_control.risk import validate_quote

NY_TZ = zoneinfo.ZoneInfo("America/New_York")


def run_boundary_tests():
    print("=" * 80)
    print("EMPIRICAL CHALLENGER: BOUNDARY TRANSITION & SESSION MAPPING VERIFICATION")
    print("=" * 80)

    checks = [
        # 1. Fri 19:59:59 ET vs Fri 20:00:00 ET
        ("Fri 19:59:59 ET (Pre-Recess)", datetime(2026, 10, 16, 19, 59, 59, tzinfo=NY_TZ), "extended_hours", False),
        ("Fri 20:00:00 ET (Recess Start)", datetime(2026, 10, 16, 20, 0, 0, tzinfo=NY_TZ), "weekend_recess", True),

        # 2. Sun 19:59:59 ET vs Sun 20:00:00 ET
        ("Sun 19:59:59 ET (Pre-Reopen)", datetime(2026, 10, 18, 19, 59, 59, tzinfo=NY_TZ), "weekend_recess", True),
        ("Sun 20:00:00 ET (ATS Reopening)", datetime(2026, 10, 18, 20, 0, 0, tzinfo=NY_TZ), "all_day_hours", False),

        # 3. Mon 06:59:59 ET vs Mon 07:00:00 ET
        ("Mon 06:59:59 ET (ATS Overnight)", datetime(2026, 10, 19, 6, 59, 59, tzinfo=NY_TZ), "all_day_hours", False),
        ("Mon 07:00:00 ET (Premarket Start)", datetime(2026, 10, 19, 7, 0, 0, tzinfo=NY_TZ), "extended_hours", False),

        # 4. Mon 09:29:59 ET vs Mon 09:30:00 ET
        ("Mon 09:29:59 ET (Pre-Regular)", datetime(2026, 10, 19, 9, 29, 59, tzinfo=NY_TZ), "extended_hours", False),
        ("Mon 09:30:00 ET (Regular Bell)", datetime(2026, 10, 19, 9, 30, 0, tzinfo=NY_TZ), "regular_hours", False),

        # 5. Mon 15:59:59 ET vs Mon 16:00:00 ET
        ("Mon 15:59:59 ET (Pre-Postmarket)", datetime(2026, 10, 19, 15, 59, 59, tzinfo=NY_TZ), "regular_hours", False),
        ("Mon 16:00:00 ET (Postmarket Start)", datetime(2026, 10, 19, 16, 0, 0, tzinfo=NY_TZ), "extended_hours", False),

        # 6. Mon 19:59:59 ET vs Mon 20:00:00 ET
        ("Mon 19:59:59 ET (Pre-ATS Night)", datetime(2026, 10, 19, 19, 59, 59, tzinfo=NY_TZ), "extended_hours", False),
        ("Mon 20:00:00 ET (ATS Night Start)", datetime(2026, 10, 19, 20, 0, 0, tzinfo=NY_TZ), "all_day_hours", False),
    ]

    for label, dt, expected_session, expected_recess in checks:
        actual_session = get_current_market_session(dt)
        actual_recess = is_market_in_weekend_recess(dt)
        assert actual_session == expected_session, f"FAIL: {label} -> got {actual_session}, expected {expected_session}"
        assert actual_recess == expected_recess, f"FAIL: {label} recess -> got {actual_recess}, expected {expected_recess}"
        print(f"  [PASS] {label:35s} | dt={dt.isoformat()} | session={actual_session:15s} | recess={actual_recess}")

    print("\n" + "=" * 80)
    print("EMPIRICAL CHALLENGER: DST ROBUSTNESS CHECKS")
    print("=" * 80)

    # Winter EST checks (UTC-5)
    t_winter_fri = datetime(2026, 1, 16, 20, 0, 0, tzinfo=NY_TZ)
    t_winter_sun = datetime(2026, 1, 18, 20, 0, 0, tzinfo=NY_TZ)
    assert get_current_market_session(t_winter_fri) == "weekend_recess"
    assert get_current_market_session(t_winter_sun) == "all_day_hours"
    print(f"  [PASS] Winter EST Fri 20:00 -> {get_current_market_session(t_winter_fri)}")
    print(f"  [PASS] Winter EST Sun 20:00 -> {get_current_market_session(t_winter_sun)}")

    # Spring Forward 2026-03-08
    t_spring_reopen = datetime(2026, 3, 8, 20, 0, 0, tzinfo=NY_TZ)
    assert get_current_market_session(t_spring_reopen) == "all_day_hours"
    print(f"  [PASS] Spring-Forward Sun 20:00 -> {get_current_market_session(t_spring_reopen)}")

    # Fall Back 2026-11-01
    t_fall_reopen = datetime(2026, 11, 1, 20, 0, 0, tzinfo=NY_TZ)
    assert get_current_market_session(t_fall_reopen) == "all_day_hours"
    print(f"  [PASS] Fall-Back Sun 20:00 -> {get_current_market_session(t_fall_reopen)}")

    print("\n" + "=" * 80)
    print("EMPIRICAL CHALLENGER: SPREAD GUARD BOUNDARY CHECKS")
    print("=" * 80)

    # 1. Spread $0.0500 vs $0.0501
    q_500 = {"bid_price": 10.00, "ask_price": 10.0500}
    ok_500, reason_500, _, _, sp_500 = evaluate_spread_guard(q_500, max_spread=0.05)
    assert ok_500 is True, f"Expected 0.0500 to pass, got: {reason_500}"
    print(f"  [PASS] Spread $0.0500 -> allowed={ok_500}, spread={sp_500:.4f}, reason='{reason_500}'")

    q_501 = {"bid_price": 10.00, "ask_price": 10.0501}
    ok_501, reason_501, _, _, sp_501 = evaluate_spread_guard(q_501, max_spread=0.05)
    assert ok_501 is False, f"Expected 0.0501 to fail, got: {reason_501}"
    print(f"  [PASS] Spread $0.0501 -> allowed={ok_501}, spread={sp_501:.4f}, reason='{reason_501}'")

    # 2. Crossed market (bid $10.05, ask $10.00)
    q_crossed = {"bid_price": 10.05, "ask_price": 10.00}
    ok_cross, reason_cross, _, _, _ = evaluate_spread_guard(q_crossed, max_spread=0.05)
    assert ok_cross is False, "Expected crossed market to fail"
    assert "Crossed market" in reason_cross
    print(f"  [PASS] Crossed book (bid 10.05 > ask 10.00) -> allowed={ok_cross}, reason='{reason_cross}'")

    # 3. Illiquid books (bid $0.00, ask $10.00)
    q_illiquid = {"bid_price": 0.00, "ask_price": 10.00}
    ok_illiq, reason_illiq, _, _, _ = evaluate_spread_guard(q_illiquid, max_spread=0.05)
    assert ok_illiq is False, "Expected illiquid book (bid 0) to fail"
    assert "Illiquid quote" in reason_illiq
    print(f"  [PASS] Illiquid book (bid 0.00, ask 10.00) -> allowed={ok_illiq}, reason='{reason_illiq}'")

    # 4. Illiquid books (negative ask)
    q_neg = {"bid_price": 10.00, "ask_price": -1.00}
    ok_neg, reason_neg, _, _, _ = evaluate_spread_guard(q_neg, max_spread=0.05)
    assert ok_neg is False
    assert "Illiquid quote" in reason_neg
    print(f"  [PASS] Illiquid book (negative ask) -> allowed={ok_neg}, reason='{reason_neg}'")

    print("\n" + "=" * 80)
    print("ALL EMPIRICAL CHALLENGER INVARIANT BOUNDARIES VERIFIED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    run_boundary_tests()
