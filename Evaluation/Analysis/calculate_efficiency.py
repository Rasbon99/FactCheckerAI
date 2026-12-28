import os
from pathlib import Path
from typing import Any, cast

import pandas as pd

from Evaluation.Utils.data_loader import load_experiments
from log import Logger

logger = Logger("efficiency").get_logger()


def clean_float(val: float, decimals: int = 4) -> float:
    """Snap IEEE-754 near-zero noise to 0.0 and round cleanly for CSV/Excel export."""
    if pd.isna(val) or abs(val) < 1e-12:
        return 0.0
    return round(float(val), decimals)


def calculate_efficiency(save_csv: bool = True):
    logger.info("Loading efficiency data from Parquet cache...")
    df = load_experiments()

    if df.empty:
        logger.warning("No valid experiment data found!")
        return

    total_rows = len(df)
    logger.info(f"Loaded {total_rows:,} fact-checking trials.")

    group_cols = [
        "quarter",
        "llm_model",
        "embedding_model",
        "system_type",
        "dataset_name",
        "environment",
        "experiment_type",
        "use_metadata",
    ]

    stage_cols = [
        "latency_preprocessor",
        "latency_retrieval",
        "latency_generation",
        "tokens_preprocessor",
        "tokens_retrieval",
        "tokens_generation",
        "calls_preprocessor",
        "calls_retrieval",
        "calls_generation",
        "total_latency",
        "total_tokens",
        "total_calls",
    ]

    # Ensure stage columns are numeric and NaN-safe
    for col in stage_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    summary_rows = []
    total_analyzed = 0

    for keys, group in df.groupby(group_cols, dropna=False):
        (
            quarter,
            llm_model,
            embed_model,
            sys_type,
            ds_name,
            env,
            exp_type,
            use_meta,
        ) = keys

        group_size = len(group)
        total_analyzed += group_size
        meta_str = (
            "N/A" if pd.isna(cast(Any, use_meta)) else ("ON" if use_meta else "OFF")
        )

        # Compute per-replicate summary stats, then aggregate across replicates
        rep_grouped = group.groupby("replicate", dropna=False)
        rep_means = rep_grouped[stage_cols].mean()
        rep_lat_median = rep_grouped["total_latency"].median()
        rep_lat_p95 = rep_grouped["total_latency"].quantile(0.95)
        rep_tok_median = rep_grouped["total_tokens"].median()

        row: dict[str, Any] = {
            "quarter": quarter,
            "llm_model": llm_model,
            "embedding_model": embed_model,
            "system_type": sys_type,
            "dataset_name": ds_name,
            "environment": env,
            "experiment_type": exp_type,
            "use_metadata": meta_str,
            "n_claims": group_size,
            "n_replicates": len(rep_means),
        }

        for col in stage_cols:
            decimals = 2 if "tokens" in col else 4
            row[f"{col}_mean"] = clean_float(rep_means[col].mean(), decimals)
            row[f"{col}_std"] = clean_float(rep_means[col].std(ddof=1), decimals)

        row["total_latency_median"] = clean_float(rep_lat_median.mean(), 4)
        row["total_latency_p95"] = clean_float(rep_lat_p95.mean(), 4)
        row["total_tokens_median"] = clean_float(rep_tok_median.mean(), 2)

        summary_rows.append(row)

        logger.info(
            f"[{quarter}] {sys_type} | {ds_name} | {exp_type} | META: {meta_str} | "
            f"Latency: {row['total_latency_mean']:.2f}±{row['total_latency_std']:.2f}s "
            f"(p50={row['total_latency_median']:.2f}s, p95={row['total_latency_p95']:.2f}s) | "
            f"Tokens: {row['total_tokens_mean']:.1f}±{row['total_tokens_std']:.1f} | "
            f"Calls: {row['total_calls_mean']:.2f}"
        )

    if total_analyzed != total_rows:
        logger.warning(
            f"Discrepancy detected: Loaded {total_rows:,} trials, analyzed {total_analyzed:,}."
        )

    if save_csv:
        out_dir = Path(os.getenv("ANALYSIS_OUTPUT_DIR", "Outputs/analysis_results"))
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "efficiency_summary.csv"
        pd.DataFrame(summary_rows).to_csv(out_path, index=False)
        logger.info(f"Saved efficiency summary to {out_path}")


if __name__ == "__main__":
    calculate_efficiency()
