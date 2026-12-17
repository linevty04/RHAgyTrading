import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from engine.quant_analyzer import RobinhoodBridge

TARGET_ACCOUNT = "YOUR_RH_ACCOUNT_ID"


def main() -> None:
    with RobinhoodBridge() as bridge:
        res = bridge.call_tool("get_accounts", {})

    data = res.get("structuredContent", {}).get("data", {}) if res else {}
    results = data.get("results", []) or data.get("accounts", [])

    print("=== ROBINHOOD ACCOUNTS AUDIT (TARGET YOUR_RH_ACCOUNT_ID ONLY) ===")
    for a in results:
        acc_num = str(a.get("account_number") or "")
        if acc_num != TARGET_ACCOUNT:
            continue
        opt_level = a.get("option_level")
        agentic = a.get("agentic_allowed")
        can_trade = a.get("can_trade_options")
        bp = a.get("buying_power")
        cash = a.get("cash")
        print(
            f"Account: ••••{acc_num[-4:]} | Option Level: {opt_level} | Agentic Allowed: {agentic} "
            f"| Can Trade Options: {can_trade} | Cash: ${cash} | Buying Power: ${bp}"
        )


if __name__ == "__main__":
    main()
