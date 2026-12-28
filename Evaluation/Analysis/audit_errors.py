import os
from pathlib import Path
from typing import Any, cast

import pandas as pd

from Evaluation.Utils.data_loader import load_experiments
from log import Logger

logger = Logger("error_audit").get_logger()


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


def audit_errors(save_csv: bool = True):
    logger.info("Loading normalized experiment data for error audit...")
    df = load_experiments()

    errors_df = df[df["is_error"]].copy()
    total_rows = len(df)
    total_errors = len(errors_df)

    logger.info(
        f"Total Error rows: {total_errors:,} / {total_rows:,} "
        f"({total_errors / total_rows * 100:.3f}%)"
    )

    if errors_df.empty:
        logger.info("No Error rows found.")
        return

    df["meta_str"] = df["use_metadata"].apply(
        lambda v: "N/A" if pd.isna(cast(Any, v)) else ("ON" if v else "OFF")
    )
    errors_df["meta_str"] = errors_df["use_metadata"].apply(
        lambda v: "N/A" if pd.isna(cast(Any, v)) else ("ON" if v else "OFF")
    )
    errors_df["error_category"] = errors_df["error_details"].map(classify_error)

    # 1. Errors by quarter and system
    logger.info("\n=== Errors by Quarter & System ===")
    by_q_sys = (
        errors_df.groupby(["quarter", "system_type"], dropna=False)
        .size()
        .reset_index(name="error_count")
    )
    print(by_q_sys.to_string(index=False))

    # 2. Error taxonomy by quarter & system
    logger.info("\n=== Error Taxonomy by Quarter ===")
    taxonomy = (
        errors_df.groupby(["quarter", "system_type", "error_category"], dropna=False)
        .size()
        .reset_index(name="error_count")
        .sort_values(["quarter", "error_count"], ascending=[True, False])
    )
    print(taxonomy.to_string(index=False))

    # 3. Cell-level breakdown (error rate per 5,000-row cell)
    cell_cols = [
        "quarter",
        "system_type",
        "dataset_name",
        "experiment_type",
        "meta_str",
    ]
    cell_totals = (
        df.groupby(cell_cols, dropna=False).size().reset_index(name="total_claims")
    )
    cell_errors = (
        errors_df.groupby(cell_cols + ["error_category"], dropna=False)
        .size()
        .reset_index(name="error_count")
    )
    cell_summary = cell_errors.merge(cell_totals, on=cell_cols, how="left")
    cell_summary["error_rate_pct"] = (
        cell_summary["error_count"] / cell_summary["total_claims"] * 100
    ).round(2)

    logger.info("\n=== Top 15 Cells by Error Rate ===")
    print(
        cell_summary.sort_values("error_rate_pct", ascending=False)
        .head(15)
        .to_string(index=False)
    )

    # 4. Top unique raw error messages
    logger.info("\n=== Top 15 Raw Error Messages ===")
    raw_msgs = (
        errors_df["error_details"]
        .fillna("NULL")
        .astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.slice(0, 140)
        .value_counts()
        .head(15)
    )
    for msg, cnt in raw_msgs.items():
        print(f"  [{cnt:>4}] {msg}")

    # 5. Replicate repeatability (deterministic claim failures vs. stochastic errors)
    repeat_claims = (
        errors_df.groupby(
            [
                "quarter",
                "system_type",
                "dataset_name",
                "experiment_type",
                "meta_str",
                "dataset_claim_id",
            ],
            dropna=False,
        )["replicate"]
        .nunique()
        .reset_index(name="replicates_failed")
    )
    always_fail = (repeat_claims["replicates_failed"] == 10).sum()
    once_fail = (repeat_claims["replicates_failed"] == 1).sum()
    logger.info(
        f"\nUnique (cell, claim) pairs with >=1 error: {len(repeat_claims):,} "
        f"| Failed in 10/10 replicates: {always_fail:,} "
        f"| Failed in only 1/10 replicate: {once_fail:,}"
    )

    if save_csv:
        out_dir = Path(os.getenv("ANALYSIS_OUTPUT_DIR", "Outputs/analysis_results"))
        out_dir.mkdir(parents=True, exist_ok=True)
        taxonomy.to_csv(out_dir / "error_taxonomy.csv", index=False)
        cell_summary.to_csv(out_dir / "error_audit_by_cell.csv", index=False)
        repeat_claims.to_csv(out_dir / "error_repeat_claims.csv", index=False)
        logger.info(f"Saved error audit CSVs to {out_dir}")


if __name__ == "__main__":
    audit_errors()
