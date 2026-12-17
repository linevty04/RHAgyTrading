import os
import sys
import json

ENGINE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine")
if ENGINE_DIR not in sys.path:
    sys.path.append(ENGINE_DIR)
from quant_analyzer import RobinhoodBridge

TARGET_ACCOUNT = "YOUR_RH_ACCOUNT_ID"


def check():
    with RobinhoodBridge() as rh:
        symbols = ["TIC", "SOFI", "APLD", "ARM", "NVDA", "HOOD", "U", "DJT"]
        quotes_res = rh.call_tool("get_equity_quotes", {"symbols": symbols})
        if quotes_res:
            quotes_data = quotes_res.get("structuredContent", {}).get("data", {}) or quotes_res.get("data", {})
            results = quotes_data.get("results", [])
            print("=== LIVE QUOTES ===")
            for r in results:
                q = r.get("quote", {})
                sym = str(q.get("symbol") or "")
                last = q.get("last_trade_price")
                ext = q.get("last_extended_hours_trade_price")
                non_reg = q.get("last_non_reg_trade_price")
                bid = q.get("bid_price")
                ask = q.get("ask_price")
                print(f"  {sym:5s}: last=${last}, ext=${ext}, non_reg=${non_reg}, bid=${bid}, ask=${ask}")

        orders_res = rh.call_tool("get_equity_orders", {"account_number": TARGET_ACCOUNT})
        if orders_res:
            orders_data = orders_res.get("structuredContent", {}).get("data", {}) or orders_res.get("data", {})
            orders = orders_data.get("orders", [])
            print("\n=== RECENT EQUITY ORDERS ===")
            for o in orders[:8]:
                created = o.get("created_at")
                side = str(o.get("side") or "")
                state = o.get("state")
                sym = str(o.get("symbol") or "")
                qty = o.get("quantity")
                price = o.get("price")
                oid = o.get("id")
                print(f"  [{created}] {side:4s} {sym:5s} {qty} shs @ ${price} | state: {state} (id: {oid})")

        acc_res = rh.call_tool("get_accounts", {})
        if acc_res:
            acc_data = acc_res.get("structuredContent", {}).get("data", {}) or acc_res.get("data", {})
            accounts = acc_data.get("accounts", []) or acc_data.get("results", [])
            acc = next((a for a in accounts if str(a.get("account_number") or "") == TARGET_ACCOUNT), None)
            if acc:
                print("\n=== ACCOUNT STATE ===")
                print(f"  Account: ••••{TARGET_ACCOUNT[-4:]}, Cash: ${acc.get('cash')}, Buying Power: ${acc.get('buying_power')}, Margin: ${acc.get('margin_borrowed')}")


if __name__ == "__main__":
    check()
