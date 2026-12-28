import os
import sqlite3
from pathlib import Path
from typing import Any, cast

import pandas as pd

from Evaluation.Utils.data_loader import load_experiments
from log import Logger

logger = Logger("error_claim_inspector").get_logger()


def classify_error(msg: str | None) -> str:
    if not msg or pd.isna(msg):
        return "Empty / Missing Error Details"
    m = str(msg).lower()
    if "noentities" in m or "0 entities" in m:
        return "NER: Zero Entities"
    if any(
        k in m
        for k in ("context length", "token", "max_tokens", "too long", "exceeds", "413")
    ):
        return "Token / Context Limit"
    if any(k in m for k in ("json", "parse", "decode", "expecting value", "schema")):
        return "JSON / Output Parsing"
    if any(k in m for k in ("timeout", "timed out", "connection", "502", "503", "504")):
        return "Network / Timeout"
    if any(k in m for k in ("neo4j", "cypher", "graph", "database", "sqlite")):
        return "Database / Graph Error"
    if any(k in m for k in ("empty", "none", "null")):
        return "Empty Model Response"
    return "Other"


def fetch_claim_texts(
    db_dir: Path, quarter_claim_ids: dict[str, set[str]]
) -> dict[tuple[str, str], tuple[str, str]]:
    """Fetch (text, title) from each quarter's `claims` table for the given claim IDs."""
    claims_map: dict[tuple[str, str], tuple[str, str]] = {}
    for q, cids in quarter_claim_ids.items():
        db_path = db_dir / f"{q}.db"
        if not db_path.exists() or not cids:
            continue
        cid_list = list(cids)
        with sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True) as conn:
            # Batch in chunks of 500 to stay well under SQLite's parameter limit
            for i in range(0, len(cid_list), 500):
                chunk = cid_list[i : i + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT id, text, title FROM claims WHERE id IN ({placeholders})",
                    chunk,
                ).fetchall()
                for cid, text, title in rows:
                    claims_map[(q, str(cid))] = (text or "", title or "")
    return claims_map


def inspect_error_repeatability(db_dir: str | Path = "Outputs", save_csv: bool = True):
    logger.info("Loading experiment data...")
    df = load_experiments()
    errors_df = df[df["is_error"]].copy()

    if errors_df.empty:
        logger.info("No error rows found.")
        return

    errors_df["meta_str"] = errors_df["use_metadata"].apply(
        lambda v: "N/A" if pd.isna(cast(Any, v)) else ("ON" if v else "OFF")
    )
    errors_df["error_category"] = errors_df["error_details"].map(classify_error)

    # 1. Claim repeatability distribution (1 to 10 replicate failures)
    claim_grp_cols = [
        "quarter",
        "system_type",
        "dataset_name",
        "experiment_type",
        "meta_str",
        "dataset_claim_id",
    ]

    claim_summary = (
        errors_df.groupby(claim_grp_cols, dropna=False)
        .agg(
            failed_replicates=("replicate", "nunique"),
            categories=("error_category", lambda s: ", ".join(sorted(set(s)))),
            sample_error=("error_details", lambda s: str(s.iloc[0])[:140]),
            sample_claim_id=("claim_id", "first"),
        )
        .reset_index()
    )

    logger.info("\n=== Replicate Failure Distribution ===")
    rep_counts = (
        claim_summary["failed_replicates"]
        .value_counts()
        .sort_index()
        .reset_index(name="num_unique_claims")
    )
    rep_counts.columns = ["failed_in_N_replicates", "num_unique_claims"]
    rep_counts["total_error_rows"] = (
        rep_counts["failed_in_N_replicates"] * rep_counts["num_unique_claims"]
    )
    print(rep_counts.to_string(index=False))

    logger.info("\n=== Repeatability Breakdown by Error Category ===")
    cat_repeat = (
        claim_summary.groupby(["categories", "failed_replicates"])
        .size()
        .unstack(fill_value=0)
    )
    print(cat_repeat.to_string())

    # 2. Cross-quarter overlap: do the same dataset_claim_ids fail across Q1–Q4?
    logger.info(
        "\n=== Cross-Quarter Overlap (Same Claim Failing in Multiple Quarters) ==="
    )
    cross_q = (
        errors_df.groupby(["dataset_name", "dataset_claim_id"], dropna=False)
        .agg(
            quarters_failed=("quarter", "nunique"),
            total_error_rows=("replicate", "size"),
            categories=("error_category", lambda s: ", ".join(sorted(set(s)))),
        )
        .reset_index()
    )
    print(
        cross_q["quarters_failed"]
        .value_counts()
        .sort_index()
        .rename_axis("failed_in_N_quarters")
        .reset_index(name="num_unique_dataset_claims")
        .to_string(index=False)
    )

    # 3. Fetch actual claim `text` and `title` from SQLite `claims` table via `claim_id`
    quarter_claim_ids: dict[str, set[str]] = {}
    for q, cid in zip(claim_summary["quarter"], claim_summary["sample_claim_id"]):
        quarter_claim_ids.setdefault(str(q), set()).add(str(cid))

    claims_map = fetch_claim_texts(Path(db_dir), quarter_claim_ids)

    claim_summary["claim_text"] = claim_summary.apply(
        lambda r: claims_map.get(
            (str(r["quarter"]), str(r["sample_claim_id"])), ("N/A", "")
        )[0],
        axis=1,
    )
    claim_summary["claim_title"] = claim_summary.apply(
        lambda r: claims_map.get(
            (str(r["quarter"]), str(r["sample_claim_id"])), ("", "N/A")
        )[1],
        axis=1,
    )

    # 4. Print top multi-replicate failing claims
    top_repeaters = claim_summary[claim_summary["failed_replicates"] >= 5].sort_values(
        by=["failed_replicates", "quarter", "dataset_name"],
        ascending=[False, True, True],
    )

    logger.info(
        f"\n=== Top Multi-Replicate Failing Claims (>=5/10 Replicates, Count: {len(top_repeaters)}) ==="
    )
    for _, row in top_repeaters.head(15).iterrows():
        print(
            f"\n[{row['quarter']}] {row['dataset_name']} ({row['experiment_type']}, META:{row['meta_str']}) "
            f"| dataset_claim_id={row['dataset_claim_id']} | Failed: {row['failed_replicates']}/10"
        )
        print(f"  Category:     {row['categories']}")
        print(f"  Sample Error: {row['sample_error']}")
        print(f"  Claim Text:   {row['claim_text'][:180]}")

    if save_csv:
        out_dir = Path(os.getenv("ANALYSIS_OUTPUT_DIR", "Outputs/analysis_results"))
        out_dir.mkdir(parents=True, exist_ok=True)
        claim_summary.to_csv(out_dir / "error_claim_repeatability.csv", index=False)
        top_repeaters.to_csv(out_dir / "error_top_repeat_claims.csv", index=False)
        cross_q.to_csv(out_dir / "error_cross_quarter_claims.csv", index=False)
        logger.info(f"\nSaved claim repeatability CSVs to {out_dir}")


if __name__ == "__main__":
    inspect_error_repeatability()
