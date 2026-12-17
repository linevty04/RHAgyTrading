import os
import json

ACCOUNT_NUMBER = "YOUR_RH_ACCOUNT_ID"

class RiskManager:
    def __init__(self, max_position_pct=0.45, stop_loss_pct=0.06, take_profit_pct=0.15):
        self.max_position_pct = max_position_pct
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct

    def evaluate_order(self, portfolio, candidate, target_allocation_usd=None):
        """
        Validates whether a candidate trade adheres to risk, cash, and sizing rules.
        On Limited Margin (Account YOUR_RH_ACCOUNT_ID), sparingly permits unsettled funds in
        unleveraged buying_power when high-confidence indicator/catalyst timing matters.
        """
        cash = float(portfolio.get("cash", 0.0))
        total_val = float(portfolio.get("total_value", 0.0))
        bp_val = portfolio.get("buying_power")
        if isinstance(bp_val, dict):
            buying_power = float(bp_val.get("unleveraged_buying_power") or bp_val.get("buying_power", cash))
        else:
            buying_power = float(bp_val if bp_val is not None else cash)

        price = float(candidate.get("ask") or candidate.get("price") or 0.0)
        if price <= 0:
            return {"allowed": False, "reason": "Invalid price"}

        comp_score = float(candidate.get("composite_score") or 0.0)
        prob_15 = float(candidate.get("prob_15pct") or 0.0)
        high_conf = bool(candidate.get("high_confidence")) or comp_score >= 70.0 or prob_15 >= 0.65

        # Reserve safety buffer ($1 min); allow buying_power (unsettled T+1 funds on Limited Margin) sparingly for high-confidence setups
        raw_spendable = buying_power if high_conf else min(cash, buying_power)
        spendable_cash = max(0.0, raw_spendable - 1.0)
        if spendable_cash < price:
            return {"allowed": False, "reason": f"Insufficient spendable cash (${spendable_cash:.2f}) for 1 share (${price:.2f})"}

        # Maximum allocation per position
        max_usd_alloc = total_val * self.max_position_pct
        budget = min(spendable_cash, max_usd_alloc)
        if target_allocation_usd:
            budget = min(budget, target_allocation_usd)

        shares = int(budget // price)
        if shares < 1:
            return {"allowed": False, "reason": f"Budget ${budget:.2f} insufficient for full share at ${price:.2f}"}

        estimated_cost = round(shares * price, 2)
        return {
            "allowed": True,
            "shares": shares,
            "price": price,
            "estimated_cost": estimated_cost,
            "stop_loss": round(price * (1.0 - self.stop_loss_pct), 2),
            "take_profit": round(price * (1.0 + self.take_profit_pct), 2),
            "symbol": candidate["symbol"]
        }
