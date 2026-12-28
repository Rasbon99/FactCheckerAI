import os
import re
import sqlite3
import sys
from pathlib import Path

import dotenv

from log import Logger

dotenv.load_dotenv("key.env", override=False)

logger = Logger("verify_quarters").get_logger()

QUARTERS = ("q1", "q2", "q3", "q4")
TABLES = ["experiments", "claims", "sources", "answers"]
EXPECTED_EXPERIMENTS = {
    "q1": 5 * 12 * 500 * 10,  # 300,000
    "q2": 2 * 12 * 500 * 10,  # 120,000
    "q3": 5 * 12 * 500 * 10,  # 300,000
    "q4": 2 * 12 * 500 * 10,  # 120,000
}


def _rep_sort_key(db_path: Path) -> tuple[int, str]:
    """Sort rep_1..rep_10 numerically instead of lexicographically."""
    match = re.search(r"(\d+)$", db_path.parent.name)
    return (int(match.group(1)) if match else 10**9, db_path.parent.name)


def get_row_counts(db_path: Path) -> dict[str, int]:
    counts = {}
    with sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True) as conn:
        existing = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        for table in TABLES:
            if table in existing:
                counts[table] = conn.execute(
                    f'SELECT COUNT(*) FROM "{table}"'
                ).fetchone()[0]
            else:
                counts[table] = 0
    return counts


def verify_quarter(quarter: str, runs_dir: Path, merged_dir: Path) -> bool:
    rep_dbs = sorted(
        (runs_dir / quarter).glob("rep_*/fact_checker.db"), key=_rep_sort_key
    )
    merged_db = merged_dir / f"{quarter}.db"

    logger.info(f"=== {quarter.upper()} ({len(rep_dbs)} replicates) ===")
    if not rep_dbs:
        logger.error(f"  [FAIL] No replicate DBs found in {runs_dir / quarter}")
        return False
    if not merged_db.exists():
        logger.error(f"  [FAIL] Missing merged DB: {merged_db}")
        return False

    # 1. Sum row counts across all replicate DBs
    rep_totals = {t: 0 for t in TABLES}
    for rep_db in rep_dbs:
        c = get_row_counts(rep_db)
        for t in TABLES:
            rep_totals[t] += c[t]

    # 2. Get row counts from merged DB
    merged_counts = get_row_counts(merged_db)

    # 3. Compare table by table
    all_ok = True
    for t in TABLES:
        match = rep_totals[t] == merged_counts[t]
        status = "OK" if match else "MISMATCH"
        if not match:
            all_ok = False
        logger.info(
            f"  [{status}] {t:<12} | reps sum: {rep_totals[t]:>9,} | merged: {merged_counts[t]:>9,}"
        )

    # 4. Check against expected experiments total
    exp_expected = EXPECTED_EXPERIMENTS[quarter]
    exp_actual = merged_counts["experiments"]
    exp_status = "OK" if exp_actual == exp_expected else "CHECK"
    logger.info(
        f"  [{exp_status}] expected experiments: {exp_expected:,} | actual: {exp_actual:,}"
    )

    # 5. Check if answers difference matches Error rows + run integrity check
    with sqlite3.connect(f"file:{merged_db.resolve()}?mode=ro", uri=True) as conn:
        error_rows = conn.execute(
            "SELECT COUNT(*) FROM experiments WHERE predicted_label = 'Error'"
        ).fetchone()[0]
        integrity = conn.execute("PRAGMA integrity_check;").fetchone()[0]

    diff = merged_counts["experiments"] - merged_counts["answers"]
    logger.info(
        f"  [INFO] experiments - answers = {diff:,} | Error rows in experiments = {error_rows:,}"
    )
    logger.info(f"  [INFO] PRAGMA integrity_check: {integrity}")

    verified = all_ok and integrity == "ok"
    if verified:
        logger.info(f"  >>> {quarter.upper()} MERGE VERIFIED")
    else:
        logger.error(f"  >>> {quarter.upper()} MERGE VERIFICATION FAILED")

    return verified


def verify_all_quarters(
    runs_dir: str | Path | None = None, merged_dir: str | Path | None = None
) -> bool:
    runs_root = Path(runs_dir or os.getenv("ANALYSIS_RUNS_DIR", "Outputs/runs"))
    merged_root = Path(merged_dir or os.getenv("ANALYSIS_DB_DIR", "Outputs"))

    results = [verify_quarter(q, runs_root, merged_root) for q in QUARTERS]
    return all(results)


if __name__ == "__main__":
    ok = verify_all_quarters()
    sys.exit(0 if ok else 1)
