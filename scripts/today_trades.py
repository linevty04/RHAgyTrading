import json
import logging
import sqlite3
import sys
from contextlib import closing
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MEM_DB = REPO_ROOT / "database" / "trading_memory.db"
DEFAULT_CTRL_DB = REPO_ROOT / "database" / "control.db"

LOG = logging.getLogger("today_trades")


def et_day_utc_bounds(target_date: str) -> Tuple[str, str]:
    """Converts a YYYY-MM-DD Eastern Time calendar date into [start_utc, end_utc) canonical ISO bounds."""
    d = date.fromisoformat(str(target_date).strip()[:10])
    try:
        from zoneinfo import ZoneInfo
        tz_et = ZoneInfo("America/New_York")
    except Exception:
        tz_et = timezone(timedelta(hours=-5))
    start_et = datetime.combine(d, dtime(0, 0, 0), tzinfo=tz_et)
    end_et = datetime.combine(d + timedelta(days=1), dtime(0, 0, 0), tzinfo=tz_et)
    return (
        start_et.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00"),
        end_et.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00"),
    )


def _ro_uri(path: Path) -> str:
    return f"file:{Path(path).resolve().as_posix()}?mode=ro"


def query_trades_for_date(
    target_date: str,
    mem_db: Path = DEFAULT_MEM_DB,
    ctrl_db: Path = DEFAULT_CTRL_DB,
) -> dict:
    start_utc, end_utc = et_day_utc_bounds(target_date)
    # Use 19-char UTC prefix for SQL bounds so naive SQLite CURRENT_TIMESTAMP rows at exact 00:00 ET are matched cleanly
    start_sql, end_sql = start_utc[:19], end_utc[:19]
    norm_created = "REPLACE(REPLACE(created_at, ' ', 'T'), 'Z', '+00:00')"
    norm_updated = "REPLACE(REPLACE(updated_at, ' ', 'T'), 'Z', '+00:00')"

    rows = []
    exp_rows = []
    if Path(mem_db).exists():
        with closing(sqlite3.connect(_ro_uri(mem_db), uri=True, timeout=30.0)) as conn:
            conn.execute("PRAGMA busy_timeout=30000;")
            c = conn.cursor()
            tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "trades" in tables:
                rows = c.execute(
                    f"SELECT order_id, symbol, side, quantity, price, status, catalyst_rationale, created_at "
                    f"FROM trades WHERE {norm_created} >= ? AND {norm_created} < ? ORDER BY {norm_created} ASC",
                    (start_sql, end_sql),
                ).fetchall()
            if "experimental_trades" in tables:
                exp_rows = c.execute(
                    f"SELECT order_id, symbol, side, quantity, price, status, strategy, created_at "
                    f"FROM experimental_trades WHERE {norm_created} >= ? AND {norm_created} < ? ORDER BY {norm_created} ASC",
                    (start_sql, end_sql),
                ).fetchall()

    b_rows = []
    if Path(ctrl_db).exists():
        try:
            with closing(sqlite3.connect(_ro_uri(ctrl_db), uri=True, timeout=30.0)) as c_conn:
                c_conn.execute("PRAGMA busy_timeout=30000;")
                cc = c_conn.cursor()
                c_tables = {r[0] for r in cc.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "broker_orders" in c_tables:
                    b_rows = cc.execute(
                        f"SELECT broker_id, asset, updated_at, payload "
                        f"FROM broker_orders WHERE {norm_updated} >= ? AND {norm_updated} < ? ORDER BY {norm_updated} ASC",
                        (start_sql, end_sql),
                    ).fetchall()
        except Exception as exc:
            LOG.warning("Failed querying control.db broker_orders for %s: %s", target_date, exc)

    return {
        "target_date": target_date,
        "start_utc": start_utc,
        "end_utc": end_utc,
        "trades": rows,
        "experimental_trades": exp_rows,
        "broker_orders": b_rows,
    }


def main(argv: Optional[list] = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    try:
        from zoneinfo import ZoneInfo
        today_et = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    except Exception:
        today_et = (datetime.now(timezone.utc) - timedelta(hours=5)).strftime("%Y-%m-%d")

    target_date = args[0] if args else today_et
    res = query_trades_for_date(target_date)
    rows = res["trades"]
    exp_rows = res["experimental_trades"]
    b_rows = res["broker_orders"]

    print(f"=== TRADES RECORDED ON {target_date} ({len(rows)}) ===")
    for r in rows:
        oid, sym, side, qty, px, status, rat, ts = r
        sym_s = str(sym or "UNKNOWN")
        side_s = str(side or "ORDER").upper()
        qty_f = float(qty or 0.0)
        px_f = float(px or 0.0)
        status_s = str(status or "unknown")
        rat_s = str(rat)[:50] if rat else ""
        print(f"[{ts or ''}] {side_s:4s} {qty_f:7.2f} {sym_s:5s} @ ${px_f:7.2f} | status: {status_s} | {rat_s}")

    print(f"\n=== EXPERIMENTAL TRADES ON {target_date} ({len(exp_rows)}) ===")
    for r in exp_rows:
        oid, sym, side, qty, px, status, strat, ts = r
        sym_s = str(sym or "UNKNOWN")
        side_s = str(side or "ORDER").upper()
        qty_f = float(qty or 0.0)
        px_f = float(px or 0.0)
        status_s = str(status or "unknown")
        strat_s = str(strat or "")
        print(f"[{ts or ''}] {side_s:4s} {qty_f:7.2f} {sym_s:5s} @ ${px_f:7.2f} | status: {status_s} | strat: {strat_s}")

    print(f"\n=== CONTROL.DB BROKER ORDERS ON {target_date} ({len(b_rows)}) ===")
    for bid, asset, upd, p_str in b_rows:
        p = json.loads(p_str or "{}") if isinstance(p_str, str) else {}
        sym_s = str(p.get("symbol") or p.get("chain_symbol") or asset or "UNKNOWN")
        legs = p.get("legs") if isinstance(p.get("legs"), list) else []
        leg0_side = legs[0].get("side") if legs and isinstance(legs[0], dict) else None
        side_s = str(p.get("side") or leg0_side or p.get("direction") or "order").upper()
        qty_f = float(p.get("quantity") or 0.0)
        px_raw = (
            p.get("average_price")
            if p.get("average_price") is not None
            else (p.get("price") if p.get("price") is not None else p.get("limit_price"))
        )
        px_f = float(px_raw or 0.0)
        st_s = str(p.get("state") or "unknown")
        print(f"[{upd or ''}] {side_s:5s} {qty_f:7.2f} {sym_s:6s} @ ${px_f:7.2f} | state: {st_s} | asset: {asset or 'equity'} | id: {bid}")


if __name__ == "__main__":
    main()
