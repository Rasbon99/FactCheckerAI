import os
import re
import sqlite3
from pathlib import Path

import dotenv

from log import Logger

dotenv.load_dotenv("key.env", override=False)

logger = Logger("merge_quarters").get_logger()

QUARTERS = ("q1", "q2", "q3", "q4")
TABLES_TO_MERGE = ["experiments", "claims", "sources", "answers"]


def _rep_sort_key(db_path: Path) -> tuple[int, str]:
    """Sort rep_1..rep_10 numerically instead of lexicographically."""
    match = re.search(r"(\d+)$", db_path.parent.name)
    return (int(match.group(1)) if match else 10**9, db_path.parent.name)


def get_tables_to_merge(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
          AND name NOT LIKE 'sqlite_%'
        ORDER BY name
        """).fetchall()
    existing = {r[0] for r in rows}

    # Preserve the expected order first, then include any extra user tables if present
    ordered = [t for t in TABLES_TO_MERGE if t in existing]
    extras = sorted(existing - set(ordered))
    return ordered + extras


def merge_quarter(quarter: str, runs_dir: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target_db = out_dir / f"{quarter}.db"
    if target_db.exists():
        target_db.unlink()

    rep_dbs = sorted(
        (runs_dir / quarter).glob("rep_*/fact_checker.db"), key=_rep_sort_key
    )
    if not rep_dbs:
        raise FileNotFoundError(
            f"No replicate DBs found for {quarter} in {runs_dir / quarter}"
        )

    dest_conn = sqlite3.connect(target_db)
    try:
        # Disable foreign key enforcement during bulk multi-DB copy, then verify
        dest_conn.execute("PRAGMA foreign_keys = OFF;")

        src0 = sqlite3.connect(f"file:{rep_dbs[0].resolve()}?mode=ro", uri=True)
        try:
            tables = get_tables_to_merge(src0)
            if not tables:
                raise RuntimeError(f"No user tables found in {rep_dbs[0]}")

            for table in tables:
                schema_row = src0.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name=?",
                    (table,),
                ).fetchone()
                if schema_row and schema_row[0]:
                    dest_conn.execute(schema_row[0])

                # Copy indexes and triggers for this table if defined
                extra_objs = src0.execute(
                    """
                    SELECT sql FROM sqlite_master
                    WHERE type IN ('index', 'trigger')
                      AND tbl_name = ?
                      AND sql IS NOT NULL
                    """,
                    (table,),
                ).fetchall()
                for (obj_sql,) in extra_objs:
                    dest_conn.execute(obj_sql)
        finally:
            src0.close()

        dest_conn.commit()
        row_counts = {t: 0 for t in tables}

        for rep_db in rep_dbs:
            dest_conn.execute("ATTACH DATABASE ? AS rep", (str(rep_db.resolve()),))
            try:
                for table in tables:
                    in_rep = dest_conn.execute(
                        "SELECT 1 FROM rep.sqlite_master WHERE type='table' AND name=?",
                        (table,),
                    ).fetchone()
                    if not in_rep:
                        continue

                    cols = [
                        r[1]
                        for r in dest_conn.execute(
                            f'PRAGMA rep.table_info("{table}")'
                        ).fetchall()
                    ]
                    col_list = ", ".join(f'"{c}"' for c in cols)
                    dest_conn.execute(
                        f'INSERT INTO main."{table}" ({col_list}) '
                        f'SELECT {col_list} FROM rep."{table}"'
                    )
                    count = dest_conn.execute(
                        f'SELECT COUNT(*) FROM rep."{table}"'
                    ).fetchone()[0]
                    row_counts[table] += count
            finally:
                dest_conn.commit()
                dest_conn.execute("DETACH DATABASE rep")

        dest_conn.execute("PRAGMA foreign_keys = ON;")
        fk_violations = dest_conn.execute("PRAGMA foreign_key_check;").fetchall()
        if fk_violations:
            logger.warning(
                f"[{quarter}] {len(fk_violations)} foreign key check issue(s) found."
            )

        summary = ", ".join(f"{t}={row_counts[t]:,}" for t in tables)
        logger.info(
            f"[{quarter}] Merged {len(rep_dbs)} replicates -> {target_db} ({summary})"
        )
    finally:
        dest_conn.close()

    return target_db


def merge_all_quarters(
    runs_dir: str | Path | None = None, out_dir: str | Path | None = None
) -> None:
    runs_root = Path(runs_dir or os.getenv("ANALYSIS_RUNS_DIR", "Outputs/runs"))
    merged_root = Path(out_dir or os.getenv("ANALYSIS_DB_DIR", "Outputs"))

    for q in QUARTERS:
        q_dir = runs_root / q
        if not q_dir.exists():
            logger.warning(f"[{q}] Skipping: directory not found ({q_dir})")
            continue
        merge_quarter(q, runs_root, merged_root)


if __name__ == "__main__":
    merge_all_quarters()
