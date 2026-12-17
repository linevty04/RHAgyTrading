import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from engine.quant_analyzer import RobinhoodBridge

TARGET_ACCOUNT = "YOUR_RH_ACCOUNT_ID"


def main() -> None:
    with RobinhoodBridge() as b:
        print(f"1. Testing get_option_positions for {TARGET_ACCOUNT}...")
        pos_res = b.call_tool("get_option_positions", {"account_number": TARGET_ACCOUNT, "nonzero": True})
        pos_data = pos_res.get("structuredContent", {}).get("data", {}) if pos_res else {}
        positions = pos_data.get("results", []) or pos_data.get("positions", [])
        print(f"Open Option Positions Count: {len(positions)}")
        for p in positions:
            print("  Position:", p)

        print("\n2. Testing get_option_chains for SOFI...")
        chain_res = b.call_tool("get_option_chains", {"underlying_symbol": "SOFI"})
        chain_data = chain_res.get("structuredContent", {}).get("data", {}) if chain_res else {}
        chains = chain_data.get("results", []) or chain_data.get("chains", [])
        print(f"Chains Count: {len(chains)}")
        if chains:
            c0 = chains[0]
            cid = c0.get("id")
            exp_dates = c0.get("expiration_dates", [])
            print(f"  Chain ID: {cid} | Expiration dates count: {len(exp_dates)}")
            if exp_dates:
                print(f"  First 3 Expirations: {exp_dates[:3]}")
                first_exp = exp_dates[0]
                print(f"\n3. Testing get_option_instruments for SOFI (exp: {first_exp}, type: put)...")
                inst_res = b.call_tool(
                    "get_option_instruments",
                    {
                        "chain_id": cid,
                        "expiration_dates": first_exp,
                        "type": "put",
                        "state": "active",
                    },
                )
                inst_data = inst_res.get("structuredContent", {}).get("data", {}) if inst_res else {}
                instruments = inst_data.get("results", []) or inst_data.get("instruments", [])
                print(f"  Instruments count: {len(instruments)}")
                opt_ids = [inst.get("id") for inst in instruments[:5]]
                print(f"\n4. Testing get_option_quotes for {len(opt_ids)} contracts...")
                q_res = b.call_tool("get_option_quotes", {"instrument_ids": opt_ids})
                q_data = q_res.get("structuredContent", {}).get("data", {}) if q_res else {}
                quotes = q_data.get("results", []) or q_data.get("quotes", [])
                print(f"  Quotes count: {len(quotes)}")
                for q in quotes:
                    print(f"    Quote: {json.dumps(q)}")


if __name__ == "__main__":
    main()
