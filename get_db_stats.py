import sqlite3
from contextlib import closing
from pathlib import Path

QUARANTINED_TABLES = {"qlab_crypto_signals"}
REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_DB = REPO_ROOT / "database" / "trading_memory.db"


def main(db_path: Path = DEFAULT_DB) -> None:
    uri = f"file:{Path(db_path).resolve().as_posix()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=30.0)) as conn:
        conn.execute("PRAGMA busy_timeout=30000;")
        c = conn.cursor()
        c.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [r[0] for r in c.fetchall() if r[0] and r[0] not in QUARANTINED_TABLES]
        print("Tables in trading_memory.db:")
        for t in tables:
            quoted_t = '"' + str(t).replace('"', '""') + '"'
            count = int(c.execute(f"SELECT count(*) FROM {quoted_t}").fetchone()[0] or 0)
            print(f"  {t:30s}: {count:,}")

        if "qlab_simulation_logs" in tables:
            row = c.execute("SELECT COALESCE(SUM(total_paths), 0) FROM \"qlab_simulation_logs\"").fetchone()
            sum_paths = int((row[0] if row else 0) or 0)
            print(f"\nTotal Simulated Paths in DB: {sum_paths:,}")


if __name__ == "__main__":
    main()
