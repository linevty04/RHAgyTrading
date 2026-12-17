"""
Validation utility for the Robinhood Level 2 Options pre-trade broker simulation gate.

Enforces the strict Account XXXX (`YOUR_RH_ACCOUNT_ID`) execution clearance contract:
- `review_option_order` MUST return an explicitly empty `order_checks == {}` dictionary
  (either at top-level or inside an MCP `structuredContent.data` / `data` envelope)
  with no broker rejection state/error fields before `place_option_order` may be called.
"""
from __future__ import annotations

import sys
from typing import Any, Dict, Tuple


def _extract_payload(review_response: Dict[str, Any]) -> Dict[str, Any]:
    """Unwraps optional MCP `structuredContent.data` or `data` envelopes when top-level keys are absent."""
    if "order_checks" in review_response:
        return review_response
    sc = review_response.get("structuredContent")
    if isinstance(sc, dict):
        sc_data = sc.get("data")
        if isinstance(sc_data, dict) and ("order_checks" in sc_data or "state" in sc_data or "error" in sc_data):
            return sc_data
        if "order_checks" in sc:
            return sc
    data = review_response.get("data")
    if isinstance(data, dict) and ("order_checks" in data or "state" in data or "error" in data):
        return data
    return review_response


def evaluate_broker_review(review_response: dict) -> Tuple[bool, str]:
    """
    Evaluates a `review_option_order` response per institutional Account XXXX governance standards.
    Returns `(is_cleared, reason)`.
    """
    if not isinstance(review_response, dict):
        return False, "Broker response is not a valid dictionary"

    if review_response.get("isError") is True:
        return False, f"Broker MCP tool reported error: {review_response.get('error') or 'isError=True'}"

    payload = _extract_payload(review_response)

    for err_key in ("error", "detail", "reject_reason"):
        err_val = payload.get(err_key)
        if err_val not in (None, "", {}, []):
            return False, f"Order rejected by broker {err_key}: {err_val}"

    state = str(payload.get("state") or "").strip().lower()
    if state in {"rejected", "failed", "canceled", "cancelled"}:
        return False, f"Order rejected by broker state: {state}"

    if "order_checks" not in payload or payload.get("order_checks") is None:
        return False, "Missing order_checks in broker review response"

    checks = payload.get("order_checks")
    if not isinstance(checks, dict):
        return False, "order_checks is not a dictionary"

    if len(checks) > 0:
        return False, f"Order blocked by broker checks: {list(checks.keys())}"

    return True, "CLEARED: order_checks is explicitly empty"


def run_tests() -> Dict[str, Any]:
    """Executes deterministic regression assertions on `evaluate_broker_review`."""
    # Test Case 1: Clean top-level order_checks
    clean_resp = {"order_checks": {}, "state": "unconfirmed"}
    cleared, reason = evaluate_broker_review(clean_resp)
    assert cleared and "CLEARED" in reason, f"Expected clean pass, got {reason}"

    # Test Case 2: Non-empty warning/alert in order_checks
    warn_resp = {"order_checks": {"EQUITY_NOT_ENOUGH_BP": "Not enough buying power"}}
    cleared, reason = evaluate_broker_review(warn_resp)
    assert not cleared and "blocked" in reason, f"Expected block, got {reason}"

    # Test Case 3: Missing order_checks
    empty_resp: Dict[str, Any] = {}
    cleared, reason = evaluate_broker_review(empty_resp)
    assert not cleared and "Missing" in reason, f"Expected Missing block, got {reason}"

    # Test Case 4: Non-dict order_checks (e.g. list or string)
    list_checks_resp = {"order_checks": ["MARGIN_ALERT"]}
    cleared, reason = evaluate_broker_review(list_checks_resp)
    assert not cleared and "not a dictionary" in reason, f"Expected type block, got {reason}"

    # Test Case 5: Non-dict top-level response
    cleared, reason = evaluate_broker_review(None)  # type: ignore[arg-type]
    assert not cleared and "not a valid dictionary" in reason, f"Expected invalid dict block, got {reason}"

    # Test Case 6: Clean MCP nested structuredContent.data envelope
    mcp_clean = {"structuredContent": {"data": {"order_checks": {}, "state": "unconfirmed"}}}
    cleared, reason = evaluate_broker_review(mcp_clean)
    assert cleared and "CLEARED" in reason, f"Expected nested MCP clean pass, got {reason}"

    # Test Case 7: Blocked MCP nested structuredContent.data envelope
    mcp_blocked = {"structuredContent": {"data": {"order_checks": {"PDT_RESTRICTION": "Restricted"}}}}
    cleared, reason = evaluate_broker_review(mcp_blocked)
    assert not cleared and "blocked" in reason, f"Expected nested MCP block, got {reason}"

    # Test Case 8: Explicit broker rejected state despite empty order_checks
    rejected_state = {"order_checks": {}, "state": "rejected"}
    cleared, reason = evaluate_broker_review(rejected_state)
    assert not cleared and "rejected" in reason, f"Expected rejected state block, got {reason}"

    print("PASS: Pre-trade simulation gate validation tests passed.")
    return {"passed": True, "ok": True, "tests_run": 8}


if __name__ == "__main__":
    run_tests()
    sys.exit(0)
