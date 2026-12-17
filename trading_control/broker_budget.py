"""Process-shared single synchronized SQLite token bucket with priority headroom.

Workers never hold a DB lock while sleeping, all priorities share one unified refill rate,
and callers reaching their wait deadline NEVER stampede or drop accumulated token debt (C11).
"""
import os
import random
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

BUCKET_CAPACITY = 2.5
# Minimum token balance that must remain AFTER consuming 1.0 token:
# - normal leaves >= 1.5 tokens reserved for high/controller/mutation
# - high/controller leaves >= 0.5 tokens reserved for mutation (orders & reviews)
# - mutation may consume down to 0.0 (and at most one bounded preemption when bucket is non-negative,
#   recording full debt without truncation)
PRIORITY_FLOORS = {
    'mutation': 0.0,
    'high': 0.5,
    'controller': 0.5,
    'normal': 1.0,
}
PRIORITY_WAIT_CAPS = {
    'mutation': 0.35,
    'high': 1.25,
    'controller': 1.25,
    'normal': 30.0,
}


class BrokerRateLimitTimeout(TimeoutError):
    """Raised when the synchronized broker token bucket wait deadline expires under contention."""


_INIT_LOCK = threading.Lock()
_INIT_PATHS = set()


def _ensure_bucket_schema(conn, db_key):
    if db_key in _INIT_PATHS:
        return
    try:
        conn.execute('PRAGMA journal_mode=WAL')
    except sqlite3.OperationalError:
        pass
    conn.execute(
        'CREATE TABLE IF NOT EXISTS token_bucket('
        'id INTEGER PRIMARY KEY, tokens REAL NOT NULL, updated_at REAL NOT NULL)'
    )
    with _INIT_LOCK:
        _INIT_PATHS.add(db_key)


def wait_for_slot(path, rate=2.0, priority='normal', timeout=None):
    """Acquire one token from the process-shared SQLite token bucket.

    - Preserves priority headroom (`mutation` > `high`/`controller` > `normal`).
    - Under contention, never allows all expired callers to blindly proceed or truncates token debt:
      - Non-mutation callers raise `BrokerRateLimitTimeout` when their wait budget expires.
      - A `mutation` caller may preempt ONCE when `tokens >= 0.0` at its wait cap, recording the
        FULL debt (`tokens - 1.0`) without clamping/dropping debt; if debt is already negative,
        subsequent callers must wait for refill or raise `BrokerRateLimitTimeout`.
    """
    eff_rps = max(0.5, float(rate))
    prio = str(priority or 'normal').strip().lower()
    is_normal = prio not in ('high', 'mutation', 'controller')
    is_mutation = (prio == 'mutation')
    floor = PRIORITY_FLOORS.get(prio, 1.5)
    max_wait = max(0.0, float(timeout)) if timeout is not None else PRIORITY_WAIT_CAPS.get(prio, 15.0)
    req_tokens = floor + 1.0

    db_path = Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_key = os.path.abspath(str(db_path))
    deadline = time.monotonic() + max_wait
    sqlite_timeout = min(30.0, max(1.0, max_wait + 1.0))
    busy_ms = int(sqlite_timeout * 1000)

    while True:
        sleep_s = 0.0
        with closing(sqlite3.connect(db_path, timeout=sqlite_timeout, isolation_level=None)) as c:
            c.execute(f'PRAGMA busy_timeout={busy_ms}')
            _ensure_bucket_schema(c, db_key)
            for schema_attempt in range(2):
                try:
                    c.execute('BEGIN IMMEDIATE')
                    now = time.time()
                    row = c.execute('SELECT tokens, updated_at FROM token_bucket WHERE id=1').fetchone()
                    if row is None:
                        tokens = BUCKET_CAPACITY
                    else:
                        dt = max(0.0, min(60.0, now - float(row[1])))
                        tokens = min(BUCKET_CAPACITY, float(row[0]) + dt * eff_rps)

                    if tokens >= req_tokens:
                        c.execute(
                            'INSERT OR REPLACE INTO token_bucket(id, tokens, updated_at) VALUES (1, ?, ?)',
                            (tokens - 1.0, now),
                        )
                        c.execute('COMMIT')
                        return

                    remaining = deadline - time.monotonic()
                    if remaining <= 0.002:
                        if is_mutation and tokens >= 0.0:
                            # Bounded single-slot mutation preemption: record FULL debt (never cap/drop debt)
                            # so subsequent callers must wait until the borrowed token genuinely refills.
                            c.execute(
                                'INSERT OR REPLACE INTO token_bucket(id, tokens, updated_at) VALUES (1, ?, ?)',
                                (tokens - 1.0, now),
                            )
                            c.execute('COMMIT')
                            return
                        c.execute('ROLLBACK')
                        raise BrokerRateLimitTimeout(
                            f'Broker rate-limit wait timeout ({max_wait:.3f}s) for priority={prio} '
                            f'at rate={eff_rps:.2f} rps (tokens={tokens:.3f}, required={req_tokens:.3f})'
                        )

                    need_s = (req_tokens - tokens) / eff_rps
                    sleep_s = min(need_s, remaining)
                    c.execute('ROLLBACK')
                    break
                except BrokerRateLimitTimeout:
                    raise
                except sqlite3.OperationalError as exc:
                    if c.in_transaction:
                        c.execute('ROLLBACK')
                    if schema_attempt == 0 and 'no such table' in str(exc).lower():
                        with _INIT_LOCK:
                            _INIT_PATHS.discard(db_key)
                        _ensure_bucket_schema(c, db_key)
                        continue
                    raise
                except Exception:
                    if c.in_transaction:
                        c.execute('ROLLBACK')
                    raise

        if is_normal:
            rem_now = max(0.0, deadline - time.monotonic())
            sleep_s = min(rem_now, sleep_s + random.uniform(0.0, 0.008))
        else:
            rem_now = max(0.0, deadline - time.monotonic())
            sleep_s = min(rem_now, sleep_s + random.uniform(0.0, 0.003))
        if sleep_s > 0.0:
            time.sleep(max(0.001, sleep_s))
