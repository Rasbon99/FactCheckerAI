import os
from pathlib import Path

import pandas as pd

from Evaluation.Setup.build_quarter_tables import (
    EXP_ORDER,
    SYSTEM_ORDER,
    load_master_tables,
)
from log import Logger

logger = Logger("compare_results").get_logger()


def clean_series(series: pd.Series, decimals: int = 4) -> pd.Series:
    """Round a numeric Series cleanly and snap -0.0 / IEEE-754 noise to 0.0."""
    rounded = pd.to_numeric(series, errors="coerce").round(decimals)
    return rounded.where(rounded.abs() >= 1e-12, 0.0)


def sort_canonical(
    df: pd.DataFrame, extra_cols: list[str] | None = None
) -> pd.DataFrame:
    """Sort rows in canonical dataset, metadata, perturbation, and system order."""
    out = df.copy()
    sort_cols: list[str] = []

    if extra_cols:
        sort_cols.extend([c for c in extra_cols if c in out.columns])
    if "dataset_name" in out.columns:
        sort_cols.append("dataset_name")
    if "use_metadata" in out.columns:
        sort_cols.append("use_metadata")
    if "experiment_type" in out.columns:
        out["_exp_ord"] = (
            out["experiment_type"]
            .map({e: i for i, e in enumerate(EXP_ORDER)})
            .fillna(99)
        )
        sort_cols.append("_exp_ord")
    if "perturbation" in out.columns:
        out["_pert_ord"] = (
            out["perturbation"].map({e: i for i, e in enumerate(EXP_ORDER)}).fillna(99)
        )
        sort_cols.append("_pert_ord")
    if "system_type" in out.columns:
        out["_sys_ord"] = (
            out["system_type"]
            .map({s: i for i, s in enumerate(SYSTEM_ORDER)})
            .fillna(99)
        )
        sort_cols.append("_sys_ord")

    out = out.sort_values(sort_cols).drop(
        columns=[c for c in ("_exp_ord", "_pert_ord", "_sys_ord") if c in out.columns]
    )
    return out.reset_index(drop=True)


def build_quarter_pair_diff(
    df: pd.DataFrame, q_base: str, q_new: str, comparison_name: str
) -> pd.DataFrame:
    keys = ["system_type", "dataset_name", "use_metadata", "experiment_type"]
    metric_cols = ["accuracy_mean", "macro_f1_mean"]
    has_lat = "total_latency_mean" in df.columns
    has_tok = "total_tokens_mean" in df.columns
    if has_lat:
        metric_cols.append("total_latency_mean")
    if has_tok:
        metric_cols.append("total_tokens_mean")

    a = df.loc[df["quarter"] == q_base, keys + metric_cols].copy()
    b = df.loc[df["quarter"] == q_new, keys + metric_cols].copy()
    merged = a.merge(b, on=keys, how="inner", suffixes=("_base", "_new"))

    out = pd.DataFrame(
        {
            "comparison": comparison_name,
            "q_base": q_base,
            "q_new": q_new,
            "system_type": merged["system_type"],
            "dataset_name": merged["dataset_name"],
            "use_metadata": merged["use_metadata"],
            "experiment_type": merged["experiment_type"],
            "acc_base": clean_series(merged["accuracy_mean_base"], 4),
            "acc_new": clean_series(merged["accuracy_mean_new"], 4),
            "delta_acc": clean_series(
                merged["accuracy_mean_new"] - merged["accuracy_mean_base"], 4
            ),
            "macro_f1_base": clean_series(merged["macro_f1_mean_base"], 4),
            "macro_f1_new": clean_series(merged["macro_f1_mean_new"], 4),
            "delta_macro_f1": clean_series(
                merged["macro_f1_mean_new"] - merged["macro_f1_mean_base"], 4
            ),
        }
    )

    if has_lat:
        out["lat_base_s"] = clean_series(merged["total_latency_mean_base"], 2)
        out["lat_new_s"] = clean_series(merged["total_latency_mean_new"], 2)
        out["delta_lat_s"] = clean_series(
            merged["total_latency_mean_new"] - merged["total_latency_mean_base"], 2
        )
    if has_tok:
        out["tok_base"] = clean_series(merged["total_tokens_mean_base"], 1)
        out["tok_new"] = clean_series(merged["total_tokens_mean_new"], 1)
        out["delta_tokens"] = clean_series(
            merged["total_tokens_mean_new"] - merged["total_tokens_mean_base"], 1
        )

    return sort_canonical(out, extra_cols=["comparison"])


def build_metadata_diff(df: pd.DataFrame) -> pd.DataFrame:
    av = df.loc[df["dataset_name"] == "AVERITEC"].copy()
    keys = ["quarter", "system_type", "experiment_type"]
    metric_cols = ["accuracy_mean", "macro_f1_mean"]
    has_lat = "total_latency_mean" in av.columns
    has_tok = "total_tokens_mean" in av.columns
    if has_lat:
        metric_cols.append("total_latency_mean")
    if has_tok:
        metric_cols.append("total_tokens_mean")

    off_df = av.loc[av["use_metadata"] == "OFF", keys + metric_cols]
    on_df = av.loc[av["use_metadata"] == "ON", keys + metric_cols]
    merged = off_df.merge(on_df, on=keys, how="inner", suffixes=("_off", "_on"))

    out = pd.DataFrame(
        {
            "quarter": merged["quarter"],
            "system_type": merged["system_type"],
            "experiment_type": merged["experiment_type"],
            "acc_off": clean_series(merged["accuracy_mean_off"], 4),
            "acc_on": clean_series(merged["accuracy_mean_on"], 4),
            "delta_acc_on_minus_off": clean_series(
                merged["accuracy_mean_on"] - merged["accuracy_mean_off"], 4
            ),
            "macro_f1_off": clean_series(merged["macro_f1_mean_off"], 4),
            "macro_f1_on": clean_series(merged["macro_f1_mean_on"], 4),
            "delta_f1_on_minus_off": clean_series(
                merged["macro_f1_mean_on"] - merged["macro_f1_mean_off"], 4
            ),
        }
    )

    if has_lat:
        out["lat_off_s"] = clean_series(merged["total_latency_mean_off"], 2)
        out["lat_on_s"] = clean_series(merged["total_latency_mean_on"], 2)
        out["delta_lat_s"] = clean_series(
            merged["total_latency_mean_on"] - merged["total_latency_mean_off"], 2
        )
    if has_tok:
        out["tok_off"] = clean_series(merged["total_tokens_mean_off"], 1)
        out["tok_on"] = clean_series(merged["total_tokens_mean_on"], 1)
        out["delta_tokens"] = clean_series(
            merged["total_tokens_mean_on"] - merged["total_tokens_mean_off"], 1
        )

    return sort_canonical(out, extra_cols=["quarter"])


def build_robustness_drops(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["quarter", "system_type", "dataset_name", "use_metadata"]
    metric_cols = ["accuracy_mean", "macro_f1_mean"]
    std_df = df.loc[df["experiment_type"] == "standard", keys + metric_cols]

    parts: list[pd.DataFrame] = []
    for pert in ["noisy", "conflicting", "missing"]:
        p_df = df.loc[df["experiment_type"] == pert, keys + metric_cols]
        merged = std_df.merge(p_df, on=keys, how="inner", suffixes=("_std", "_pert"))
        part = pd.DataFrame(
            {
                "quarter": merged["quarter"],
                "dataset_name": merged["dataset_name"],
                "use_metadata": merged["use_metadata"],
                "system_type": merged["system_type"],
                "perturbation": pert,
                "acc_standard": clean_series(merged["accuracy_mean_std"], 4),
                "acc_perturbed": clean_series(merged["accuracy_mean_pert"], 4),
                "delta_acc": clean_series(
                    merged["accuracy_mean_pert"] - merged["accuracy_mean_std"], 4
                ),
                "f1_standard": clean_series(merged["macro_f1_mean_std"], 4),
                "f1_perturbed": clean_series(merged["macro_f1_mean_pert"], 4),
                "delta_f1": clean_series(
                    merged["macro_f1_mean_pert"] - merged["macro_f1_mean_std"], 4
                ),
            }
        )
        parts.append(part)

    return sort_canonical(pd.concat(parts, ignore_index=True), extra_cols=["quarter"])


def build_side_by_side_quarters(df: pd.DataFrame) -> pd.DataFrame:
    """Compare Q1 | Q2 | Q3 | Q4 side-by-side for every (dataset, meta, perturbation, system)."""
    idx_cols = ["dataset_name", "use_metadata", "experiment_type", "system_type"]
    piv_acc = (
        df.pivot(index=idx_cols, columns="quarter", values="accuracy_mean")
        .round(4)
        .add_prefix("acc_")
    )
    piv_f1 = (
        df.pivot(index=idx_cols, columns="quarter", values="macro_f1_mean")
        .round(4)
        .add_prefix("f1_")
    )
    out = pd.concat([piv_acc, piv_f1], axis=1).reset_index()
    return sort_canonical(out)


def compare_results():
    base_dir = Path(os.getenv("ANALYSIS_OUTPUT_DIR", "Outputs/analysis_results"))
    comp_dir = base_dir / "comparisons"
    comp_dir.mkdir(parents=True, exist_ok=True)

    eff, _ = load_master_tables(base_dir)

    # 1. LLM Ablation (Q1 -> Q3 on bge-base; Q2 -> Q4 on nomic)
    llm_ablation = pd.concat(
        [
            build_quarter_pair_diff(
                eff, "q1", "q3", "LLM: llama33-70b (q1) -> gpt-oss-120b (q3) [bge]"
            ),
            build_quarter_pair_diff(
                eff, "q2", "q4", "LLM: llama33-70b (q2) -> gpt-oss-120b (q4) [nomic]"
            ),
        ],
        ignore_index=True,
    )
    llm_ablation.to_csv(comp_dir / "compare_llm_ablation.csv", index=False)

    # 2. Embedder Ablation (Q1 -> Q2 on llama; Q3 -> Q4 on gpt-oss)
    emb_ablation = pd.concat(
        [
            build_quarter_pair_diff(
                eff, "q1", "q2", "Embedder: bge-base (q1) -> nomic (q2) [llama33-70b]"
            ),
            build_quarter_pair_diff(
                eff, "q3", "q4", "Embedder: bge-base (q3) -> nomic (q4) [gpt-oss-120b]"
            ),
        ],
        ignore_index=True,
    )
    emb_ablation.to_csv(comp_dir / "compare_embedder_ablation.csv", index=False)

    # 3. Metadata Ablation (AVeriTeC ON vs OFF)
    meta_ablation = build_metadata_diff(eff)
    meta_ablation.to_csv(comp_dir / "compare_metadata_ablation.csv", index=False)

    # 4. Perturbation Robustness Drops (vs standard)
    robustness = build_robustness_drops(eff)
    robustness.to_csv(comp_dir / "compare_robustness_drops.csv", index=False)

    # 5. Full Q1–Q4 Side-by-Side Matrix
    side_by_side = build_side_by_side_quarters(eff)
    side_by_side.to_csv(comp_dir / "compare_quarters_side_by_side.csv", index=False)

    logger.info(f"Saved all 5 comparison tables to {comp_dir}")

    # Console digest of headline deltas
    logger.info("\n=== Headline LLM Ablation (Standard, Q1 -> Q3) ===")
    llm_cols = [
        "system_type",
        "dataset_name",
        "use_metadata",
        "acc_base",
        "acc_new",
        "delta_acc",
        "delta_macro_f1",
    ]
    llm_mask = (llm_ablation["q_base"] == "q1") & (
        llm_ablation["experiment_type"] == "standard"
    )
    print(llm_ablation.loc[llm_mask, llm_cols].to_string(index=False))

    logger.info("\n=== Headline Embedder Ablation (Standard, Q1 -> Q2 & Q3 -> Q4) ===")
    emb_cols = [
        "comparison",
        "system_type",
        "dataset_name",
        "use_metadata",
        "acc_base",
        "acc_new",
        "delta_acc",
        "delta_macro_f1",
    ]
    emb_mask = emb_ablation["experiment_type"] == "standard"
    print(emb_ablation.loc[emb_mask, emb_cols].to_string(index=False))


if __name__ == "__main__":
    compare_results()
