import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from engine.quant_analyzer import RobinhoodBridge

TARGET_ACCOUNT = "YOUR_RH_ACCOUNT_ID"


def main() -> None:
    payload = {
        "account_number": TARGET_ACCOUNT,
        "type": "limit",
        "time_in_force": "gfd",
        "quantity": "1",
        "price": "0.01",
        "legs": [
            {
                "option_id": "642e40e5-6d1d-4116-a71b-f1b5ff4593d4",
                "side": "buy",
                "position_effect": "open",
            }
        ],
    }

    with RobinhoodBridge() as b:
        print(f"Calling review_option_order on Account {TARGET_ACCOUNT}...")
        rev_res = b.call_tool("review_option_order", payload)
    print("Review Result:")
    print(json.dumps(rev_res, indent=2))


if __name__ == "__main__":
    main()
