import os
import sys

ENGINE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine")
if ENGINE_DIR not in sys.path:
    sys.path.append(ENGINE_DIR)

from quant_analyzer import RobinhoodBridge
from portfolio_monitor import PortfolioMonitor


def main() -> None:
    with RobinhoodBridge() as bridge:
        pm = PortfolioMonitor(bridge)
        s = pm.get_portfolio_status()

    print(f"Total Value:  ${s.get('total_value', 0):.2f}")
    print(f"Equity Value: ${s.get('equity_value', 0):.2f}")
    print(f"Cash:         ${s.get('cash', 0):.2f}")
    print(f"Buying Power: ${s.get('buying_power', 0):.2f}")

    positions = s.get("positions", {})
    print(f"Positions Count: {len(positions)}")
    total_cost = sum(p["total_cost"] for p in positions.values())
    total_curr = sum(p["current_value"] for p in positions.values())
    total_pnl = sum(p["unrealized_pnl"] for p in positions.values())
    print(f"Summed Pos Cost: ${total_cost:.2f} | Current: ${total_curr:.2f} | Net Unrealized PnL: ${total_pnl:+.2f}")

    # Sort by unrealized pnl percentage descending
    sorted_pos = sorted(positions.items(), key=lambda x: x[1]["unrealized_pnl_pct"], reverse=True)
    for sym, p in sorted_pos:
        qty = p["shares"]
        avg = p["avg_cost"]
        cur = p["current_price"]
        val = p["current_value"]
        pnl = p["unrealized_pnl"]
        pct = p["unrealized_pnl_pct"]
        print(f"  {sym:6s}: {qty:7.3f} shs @ ${avg:7.2f} | Curr: ${cur:7.2f} | Val: ${val:7.2f} | PnL: ${pnl:+6.2f} ({pct:+.2f}%)")


if __name__ == "__main__":
    main()
