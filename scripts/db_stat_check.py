import sqlite3
from contextlib import closing
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = REPO_ROOT / "database" / "trading_memory.db"


def main(db_path: Path = DEFAULT_DB) -> None:
    uri = f"file:{Path(db_path).resolve().as_posix()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=30.0)) as conn:
        conn.execute("PRAGMA busy_timeout=30000;")
        c = conn.cursor()

        tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}

        if "qlab_simulation_logs" in tables:
            c.execute("SELECT COUNT(*), COALESCE(SUM(total_paths), 0) FROM qlab_simulation_logs")
            count, total_paths = c.fetchone()
            print(f"Total Sweeps: {int(count or 0)} | Total Logged Paths: {int(total_paths or 0):,}")

            print("\nRecent 5 qlab_simulation_logs entries:")
            c.execute("SELECT id, timestamp, assets_simulated, total_paths, vram_used_gb, duration_sec FROM qlab_simulation_logs ORDER BY id DESC LIMIT 5")
            for r in c.fetchall():
                sid = r[0] if r[0] is not None else 0
                ts = str(r[1] or "n/a")
                assets = int(r[2] or 0)
                paths = int(r[3] or 0)
                vram = float(r[4] or 0.0)
                dur = float(r[5] or 0.0)
                print(f"Sweep #{sid}: {ts} | Assets: {assets} | Paths: {paths:,} | VRAM: {vram:.2f} GB | Duration: {dur:.2f}s")

        for tbl, label in [
            ("trades", "Total Core Trades Recorded"),
            ("experimental_trades", "Total Experimental Trades Recorded"),
            ("option_sim_anchors", "Option Pre-Trade Sim Anchors"),
            ("equity_sim_anchors", "Equity Pre-Trade Sim Anchors"),
        ]:
            if tbl in tables:
                quoted = '"' + tbl.replace('"', '""') + '"'
                cnt = int(c.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0] or 0)
                print(f"{label}: {cnt}")


if __name__ == "__main__":
    main()
