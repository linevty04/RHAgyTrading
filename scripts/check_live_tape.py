import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from engine.quant_analyzer import RobinhoodBridge


def main() -> None:
    tickers = ["SMR", "MAT", "VST", "OKLO", "AAOI", "PENG", "LW", "SOFI", "UBER", "TIC", "XNDU", "CRWD", "ARM"]
    with RobinhoodBridge() as rb:
        res = rb.call_tool("get_equity_quotes", {"symbols": tickers})

    data = res.get("result", res) if isinstance(res, dict) else res
    if isinstance(data, dict) and "content" in data:
        for c in data["content"]:
            if c.get("type") == "text":
                data = json.loads(c.get("text"))
                break

    raw_results = []
    if isinstance(data, dict):
        if "data" in data and "results" in data["data"]:
            raw_results = data["data"]["results"]
        elif "results" in data:
            raw_results = data["results"]
    elif isinstance(data, list):
        raw_results = data

    print("=== LIVE TAPE QUOTE AUDIT ===")
    for item in raw_results:
        q = item.get("quote", item) if isinstance(item, dict) else {}
        sym = str(q.get("symbol") or "UNKNOWN")
        last = float(q.get("last_trade_price") or q.get("last_extended_hours_trade_price") or 0.0)
        bid = float(q.get("bid_price") or 0.0)
        ask = float(q.get("ask_price") or 0.0)
        print(f"{sym:5s} | Last: ${last:7.3f} | Bid: ${bid:7.3f} | Ask: ${ask:7.3f}")


if __name__ == "__main__":
    main()
