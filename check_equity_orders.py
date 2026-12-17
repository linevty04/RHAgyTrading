import os
import sys

ENGINE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine")
if ENGINE_DIR not in sys.path:
    sys.path.append(ENGINE_DIR)

from quant_analyzer import RobinhoodBridge

TARGET_ACCOUNT = "YOUR_RH_ACCOUNT_ID"


def main() -> None:
    with RobinhoodBridge() as bridge:
        res = bridge.call_tool("get_equity_orders", {"account_number": TARGET_ACCOUNT})
    if res:
        data = res.get("structuredContent", {}).get("data", {}) or res.get("data", {})
        orders = data.get("orders", [])
        print(f"Total orders found: {len(orders)}")
        for o in orders[:15]:
            oid = o.get("id")
            sym = o.get("symbol")
            side = str(o.get("side") or "")
            qty = o.get("quantity")
            state = o.get("state")
            price = o.get("price")
            avg = o.get("average_price")
            created = o.get("created_at")
            print(f"  [{created}] {side:4s} {str(sym or ''):6s} {qty} shs @ ${price} | state: {state} | fill: ${avg} (id: {oid})")


if __name__ == "__main__":
    main()
