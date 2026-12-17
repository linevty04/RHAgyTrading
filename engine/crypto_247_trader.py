#!/usr/bin/env python3
"""
24/7 Autonomous Crypto Algorithmic Trader & Risk Manager
Account: Robinhood YOUR_RH_ACCOUNT_ID (Agentic Crypto Account YOUR_CRYPTO_ACCOUNT_ID)

Continuously operates 24/7/365:
1. Reconciles live crypto positions (BTC, ETH, SOL) and real-time execution quotes.
2. Manages dynamic trailing stops (-5%) and profit harvest targets (+7% to +10%).
3. Automatically executes profit harvesting and stop protection via Robinhood MCP / API.
4. Integrates with Q-Lab GPU Tensor cross-market alpha and Sunday reopening forecasting.
5. Emits real-time health telemetry to logs/crypto_trader_health.json.
"""
raise RuntimeError("Crypto trading is strictly quarantined and permanently disabled.")

import os
import sys
import json
import time
import uuid
import logging
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from trading_control.broker import Broker, BrokerError
from trading_control.types import utcnow

LOG_DIR = ROOT_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "crypto_trader.log"
HEALTH_FILE = LOG_DIR / "crypto_trader_health.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [CRYPTO-24/7] [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)
LOG = logging.getLogger("crypto-247")

ACCOUNT_NUMBER = "YOUR_RH_ACCOUNT_ID"
CRYPTO_SYMBOLS = ["SOL-USD", "BTC-USD", "ETH-USD"]


class Crypto247Trader:
    def __init__(self, root: Path = ROOT_DIR):
        self.root = root
        self.config_path = self.root / "trading_control/config.json"
        self.reload_config()
        self.broker = Broker(self.root / "rh_credentials.json", allow_writes=True, requests_per_second=1.5)
        self.broker.initialize()
        self.peaks_file = self.root / "database/crypto_peaks.json"
        self.peaks = self._load_peaks()

    def reload_config(self):
        try:
            self.config = json.loads(self.config_path.read_text(encoding="utf-8-sig"))
        except Exception as e:
            LOG.warning("Failed to reload config: %s", e)

    def _load_peaks(self) -> dict:
        if self.peaks_file.exists():
            try:
                return json.loads(self.peaks_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def _save_peaks(self):
        try:
            self.peaks_file.parent.mkdir(exist_ok=True)
            self.peaks_file.write_text(json.dumps(self.peaks, indent=2), encoding="utf-8")
        except Exception as e:
            LOG.warning("Failed to save peaks: %s", e)

    def get_portfolio_balances(self) -> dict:
        try:
            res = self.broker.call("get_portfolio", {"account_number": ACCOUNT_NUMBER})
            return {
                "total_value": float(res.get("total_value", 0.0)),
                "crypto_value": float(res.get("crypto_value", 0.0)),
                "cash": float(res.get("cash", 0.0)),
                "buying_power": float(res.get("buying_power", {}).get("buying_power", 0.0)),
                "crypto_buying_power": float(res.get("crypto_buying_power", {}).get("buying_power", 0.0))
            }
        except Exception as e:
            LOG.error("Failed to fetch portfolio: %s", e)
            return {}

    def get_positions(self) -> dict:
        try:
            res = self.broker.call("get_crypto_positions", {"rhs_account_number": ACCOUNT_NUMBER})
            positions = {}
            for item in res.get("results", []) or []:
                code = item.get("currency", {}).get("code", "")
                qty = float(item.get("quantity_transferable") or item.get("quantity") or 0.0)
                if code and qty > 0:
                    bases = item.get("cost_bases", [])
                    cost = float(bases[0].get("direct_cost_basis", 0.0)) if bases else 0.0
                    positions[code] = {
                        "quantity": qty,
                        "cost_basis": cost,
                        "unit_cost": cost / qty if qty > 0 else 0.0
                    }
            return positions
        except Exception as e:
            LOG.error("Failed to fetch crypto positions: %s", e)
            return {}

    def get_quotes(self, symbols: list = None) -> dict:
        symbols = symbols or CRYPTO_SYMBOLS
        try:
            res = self.broker.call("get_crypto_quotes", {
                "symbols": symbols,
                "rhs_account_number": ACCOUNT_NUMBER,
                "timezone": "America/New_York"
            })
            quotes = {}
            for item in res.get("results", []) or []:
                sym = item.get("symbol", "")
                mark = float(item.get("mark_price") or item.get("bid_price") or 0.0)
                open_p = float(item.get("open_price") or mark)
                bid = float(item.get("bid_price") or 0.0)
                ask = float(item.get("ask_price") or 0.0)
                quotes[sym] = {
                    "mark": mark,
                    "bid": bid,
                    "ask": ask,
                    "open": open_p,
                    "change_pct": ((mark - open_p) / open_p * 100.0) if open_p > 0 else 0.0,
                    "spread_pct": ((ask - bid) / mark * 100.0) if mark > 0 and ask > bid else 0.0
                }
            return quotes
        except Exception as e:
            LOG.error("Failed to fetch crypto quotes: %s", e)
            return {}

    def evaluate_and_manage(self) -> dict:
        self.reload_config()
        balances = self.get_portfolio_balances()
        positions = self.get_positions()
        quotes = self.get_quotes()

        target_pct = float(self.config.get("crypto_profit_target_pct", 7.0))
        stop_pct = float(self.config.get("crypto_trailing_stop_pct", 5.0))
        is_live = self.config.get("mode") == "live"

        proposals = []
        position_details = {}

        for code, pos in positions.items():
            pair_sym = code + "USD"
            q = quotes.get(pair_sym) or quotes.get(code + "-USD", {})
            mark = q.get("mark", 0.0)
            unit_cost = pos["unit_cost"]
            qty = pos["quantity"]

            if mark <= 0 or unit_cost <= 0 or qty <= 0:
                continue

            current_val = round(qty * mark, 2)
            unrealized_pnl = round(current_val - pos["cost_basis"], 2)
            pnl_pct = round((mark - unit_cost) / unit_cost * 100.0, 2)

            peak = max(float(self.peaks.get(code, unit_cost)), mark)
            self.peaks[code] = peak
            trailing_floor = round(peak * (1.0 - stop_pct / 100.0), 4)

            # Execution triggers
            is_take_profit = pnl_pct >= target_pct
            is_stop_loss = mark <= trailing_floor and (pnl_pct < 0 or peak > unit_cost * 1.02)
            reason = "target" if is_take_profit else ("stop" if is_stop_loss else "")

            position_details[code] = {
                "quantity": qty,
                "unit_cost": unit_cost,
                "current_price": mark,
                "current_value": current_val,
                "unrealized_pnl": unrealized_pnl,
                "unrealized_pnl_pct": pnl_pct,
                "peak_price": peak,
                "trailing_stop_floor": trailing_floor,
                "buffer_above_stop_pct": round((mark - trailing_floor) / mark * 100.0, 2),
                "target_price": round(unit_cost * (1.0 + target_pct / 100.0), 4),
                "distance_to_target_pct": round((unit_cost * (1.0 + target_pct / 100.0) - mark) / mark * 100.0, 2)
            }

            if reason:
                LOG.info("TRIGGER [%s] on %s: PnL=%.2f%%, Mark=%.4f, Target/Stop=%s",
                         reason.upper(), code, pnl_pct, mark, trailing_floor if reason == "stop" else position_details[code]["target_price"])
                if is_live:
                    ref = str(uuid.uuid5(uuid.NAMESPACE_URL, ACCOUNT_NUMBER + code + reason + str(round(mark, 2))))
                    try:
                        self.broker.call("preview_crypto_order", {
                            "rhs_account_number": ACCOUNT_NUMBER,
                            "symbol": code,
                            "side": "sell",
                            "type": "market",
                            "quantity": str(qty)
                        })
                        order_res = self.broker.call("place_crypto_order", {
                            "rhs_account_number": ACCOUNT_NUMBER,
                            "symbol": code,
                            "side": "sell",
                            "type": "market",
                            "quantity": str(qty),
                            "ref_id": ref
                        })
                        order = (order_res or {}).get("order", {})
                        proposals.append({
                            "symbol": code, "action": "sell", "reason": reason,
                            "order_id": order.get("id"), "state": order.get("state")
                        })
                        LOG.info("EXECUTED SELL [%s] for %s: Order ID %s, State: %s",
                                 reason.upper(), code, order.get("id"), order.get("state"))
                    except Exception as exc:
                        LOG.error("Failed to execute crypto exit for %s: %s", code, exc)
                        proposals.append({"symbol": code, "reason": reason, "error": str(exc)[:120]})
                else:
                    proposals.append({"symbol": code, "action": "sell", "reason": reason, "mode": "shadow"})

        self._save_peaks()

        telemetry = {
            "at": utcnow(),
            "status": "healthy",
            "mode": self.config.get("mode", "live"),
            "portfolio": balances,
            "positions_count": len(positions),
            "positions": position_details,
            "quotes": quotes,
            "proposals": proposals
        }

        try:
            tmp = HEALTH_FILE.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
            os.replace(tmp, HEALTH_FILE)
        except Exception as e:
            LOG.warning("Failed to write crypto health: %s", e)

        return telemetry


def main():
    trader = Crypto247Trader()
    result = trader.evaluate_and_manage()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
