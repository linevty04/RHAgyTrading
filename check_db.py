import os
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
        cur = conn.cursor()

        tables = [
            r[0]
            for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            if r[0] and r[0] not in QUARANTINED_TABLES
        ]
        print("Tables in trading_memory.db:", tables)

        for t in tables:
            quoted_t = '"' + str(t).replace('"', '""') + '"'
            count = int(cur.execute(f"SELECT count(*) FROM {quoted_t}").fetchone()[0] or 0)
            print(f"Table '{t}': {count} rows")

        if "experimental_trades" in tables:
            print("\n--- Recent Experimental Trades ---")
            rows = cur.execute("SELECT * FROM \"experimental_trades\" ORDER BY rowid DESC LIMIT 10").fetchall()
            col_names = [d[0] for d in cur.description]
            print(col_names)
            for r in rows:
                print(r)

        if "experimental_positions" in tables:
            print("\n--- Experimental Positions ---")
            rows = cur.execute("SELECT * FROM \"experimental_positions\"").fetchall()
            col_names = [d[0] for d in cur.description]
            print(col_names)
            for r in rows:
                print(r)


if __name__ == "__main__":
    main()
