import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from engine.quant_analyzer import RobinhoodBridge

TARGET_ACCOUNT = "YOUR_RH_ACCOUNT_ID"


def parse_mcp(res):
    data = res.get("result", res) if isinstance(res, dict) else res
    if isinstance(data, dict) and "content" in data:
        for c in data["content"]:
            if c.get("type") == "text":
                return json.loads(c.get("text"))
    return data


def main() -> None:
    with RobinhoodBridge() as rb:
        acc_res = rb.call_tool("get_accounts", {})
        p_res = rb.call_tool("get_portfolio", {"account_number": TARGET_ACCOUNT})
        pos_res = rb.call_tool("get_equity_positions", {"account_number": TARGET_ACCOUNT, "nonzero": True})

    p_data = parse_mcp(p_res)
    acc_data = parse_mcp(acc_res)
    pos_data = parse_mcp(pos_res)

    print("=== PORTFOLIO SNAPSHOT ===")
    if isinstance(p_data, dict):
        res_list = p_data.get("data", {}).get("results", []) or p_data.get("results", [])
        if res_list:
            p = res_list[0]
            equity = float(p.get("equity") or 0.0)
            market_val = float(p.get("market_value") or 0.0)
            extended_val = float(p.get("extended_hours_equity") or 0.0)
            print(f"Equity: {equity:.2f} | Market Value: {market_val:.2f} | Extended Hours Equity: {extended_val:.2f}")

    print("\n=== ACCOUNT BALANCES ===")
    if isinstance(acc_data, dict):
        acc_list = (
            acc_data.get("data", {}).get("accounts", [])
            or acc_data.get("data", {}).get("results", [])
            or acc_data.get("accounts", [])
            or acc_data.get("results", [])
        )
        a = next((x for x in acc_list if str(x.get("account_number") or "") == TARGET_ACCOUNT), None)
        if a:
            acc_num = str(a.get("account_number") or "")
            masked_acc = f"••••{acc_num[-4:]}" if len(acc_num) >= 4 else acc_num
            cash = float(a.get("cash") or 0.0)
            bp = float(a.get("buying_power") or 0.0)
            uncleared = float(a.get("uncleared_deposits") or 0.0)
            print(f"Account: {masked_acc} | Cash: {cash:.2f} | Buying Power: {bp:.2f} | Uncleared: {uncleared:.2f}")

    positions = []
    if isinstance(pos_data, dict):
        positions = (
            pos_data.get("data", {}).get("positions", [])
            or pos_data.get("data", {}).get("results", [])
            or pos_data.get("positions", [])
            or pos_data.get("results", [])
        )
    elif isinstance(pos_data, list):
        positions = pos_data

    print(f"\n=== ACTIVE NON-ZERO POSITIONS ({len(positions)}) ===")
    for p in positions:
        sym = str(p.get("symbol") or "UNKNOWN")
        qty = float(p.get("quantity") or 0.0)
        avg_buy = float(p.get("average_buy_price") or 0.0)
        if qty > 0.001:
            print(f"{sym:5s} | Qty: {qty:7.3f} | Avg Cost: {avg_buy:7.2f}")


if __name__ == "__main__":
    main()
