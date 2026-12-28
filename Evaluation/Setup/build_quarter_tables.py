import os
from pathlib import Path

import pandas as pd

from log import Logger

logger = Logger("quarter_tables").get_logger()

QUARTERS = ["q1", "q2", "q3", "q4"]
SYSTEM_ORDER = [
    "FoxAI-GraphRAG",
    "PromptStuffing",
    "HybridRAG",
    "SparseRAG",
    "LLM-Only",
]
EXP_ORDER = ["standard", "noisy", "conflicting", "missing"]
SLICES = [
    ("fever", "FEVER", "N/A"),
    ("averitec_meta_off", "AVERITEC", "OFF"),
    ("averitec_meta_on", "AVERITEC", "ON"),
]
MERGE_KEYS = [
    "quarter",
    "llm_model",
    "embedding_model",
    "system_type",
    "dataset_name",
    "environment",
    "experiment_type",
    "use_metadata",
]


def load_master_tables(base_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    eff = pd.read_csv(base_dir / "effectiveness_summary.csv")
    per_class = pd.read_csv(base_dir / "effectiveness_per_class.csv")

    for df in (eff, per_class):
        df["use_metadata"] = df["use_metadata"].fillna("N/A")

    efy_path = base_dir / "efficiency_summary.csv"
    if efy_path.exists():
        efy = pd.read_csv(efy_path)
        efy["use_metadata"] = efy["use_metadata"].fillna("N/A")
        efy_cols = [
            c
            for c in [
                "total_latency_mean",
                "total_latency_std",
                "total_tokens_mean",
                "total_tokens_std",
                "total_calls_mean",
            ]
            if c in efy.columns
        ]
        eff = eff.merge(efy[MERGE_KEYS + efy_cols], on=MERGE_KEYS, how="left")
    else:
        logger.warning(
            "efficiency_summary.csv not found; exporting effectiveness only."
        )

    return eff, per_class


def format_extrema(df: pd.DataFrame, col: str, mode: str = "max") -> tuple[str, float]:
    """Return tie-safe (system_label, value) for max or min of `col`."""
    val = df[col].max() if mode == "max" else df[col].min()
    tied = df[df[col] == val]["system_type"].tolist()
    tied = [s for s in SYSTEM_ORDER if s in tied] + [
        s for s in tied if s not in SYSTEM_ORDER
    ]
    label = ", ".join(tied) if len(tied) <= 2 else f"{tied[0]} (+{len(tied) - 1} tied)"
    return label, round(float(val), 4)


def build_readable_matrix(slice_df: pd.DataFrame) -> pd.DataFrame:
    """Wide matrix across Q1–Q4: rows = (quarter, llm, embedder, system), cols = metrics."""
    df = slice_df.copy()
    df["acc_str"] = df.apply(
        lambda r: f"{r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f}", axis=1
    )
    df["f1_str"] = df.apply(
        lambda r: f"{r['macro_f1_mean']:.4f} ± {r['macro_f1_std']:.4f}", axis=1
    )

    metric_specs = [("acc_str", "Acc"), ("f1_str", "MacroF1")]
    if "total_latency_mean" in df.columns:
        df["lat_str"] = df["total_latency_mean"].map(
            lambda x: "" if pd.isna(x) else f"{x:.2f}s"
        )
        metric_specs.append(("lat_str", "Lat"))
    if "total_tokens_mean" in df.columns:
        df["tok_str"] = df["total_tokens_mean"].map(
            lambda x: "" if pd.isna(x) else f"{x:.0f}"
        )
        metric_specs.append(("tok_str", "Tok"))

    idx_cols = ["quarter", "llm_model", "embedding_model", "system_type"]
    ordered_exps = [e for e in EXP_ORDER if e in df["experiment_type"].unique()]

    blocks = []
    for col, prefix in metric_specs:
        piv = df.pivot(index=idx_cols, columns="experiment_type", values=col)
        piv = piv.reindex(columns=ordered_exps)
        piv.columns = [f"{prefix}_{c}" for c in piv.columns]
        blocks.append(piv)

    out = pd.concat(blocks, axis=1).reset_index()
    out["_q_ord"] = (
        out["quarter"].map({q: i for i, q in enumerate(QUARTERS)}).fillna(99)
    )
    out["_s_ord"] = (
        out["system_type"].map({s: i for i, s in enumerate(SYSTEM_ORDER)}).fillna(99)
    )
    return (
        out.sort_values(["_q_ord", "_s_ord"])
        .drop(columns=["_q_ord", "_s_ord"])
        .reset_index(drop=True)
    )


def sort_per_class(pc_df: pd.DataFrame) -> pd.DataFrame:
    """Sort stacked Q1–Q4 per-class rows cleanly by quarter, perturbation, system, and class."""
    out = pc_df.copy()
    out["_q_ord"] = (
        out["quarter"].map({q: i for i, q in enumerate(QUARTERS)}).fillna(99)
    )
    out["_e_ord"] = (
        out["experiment_type"].map({e: i for i, e in enumerate(EXP_ORDER)}).fillna(99)
    )
    out["_s_ord"] = (
        out["system_type"].map({s: i for i, s in enumerate(SYSTEM_ORDER)}).fillna(99)
    )
    return (
        out.sort_values(["_q_ord", "_e_ord", "_s_ord", "class_label"])
        .drop(columns=["_q_ord", "_e_ord", "_s_ord"])
        .reset_index(drop=True)
    )


def build_best_worst(eff_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for q in QUARTERS:
        q_df = eff_df[eff_df["quarter"] == q]
        if q_df.empty:
            continue

        for slice_name, ds, meta in SLICES:
            s_df = q_df[(q_df["dataset_name"] == ds) & (q_df["use_metadata"] == meta)]
            for exp in EXP_ORDER:
                e_df = s_df[s_df["experiment_type"] == exp]
                if e_df.empty:
                    continue

                best_acc_sys, best_acc = format_extrema(e_df, "accuracy_mean", "max")
                worst_acc_sys, worst_acc = format_extrema(e_df, "accuracy_mean", "min")
                best_f1_sys, best_f1 = format_extrema(e_df, "macro_f1_mean", "max")
                worst_f1_sys, worst_f1 = format_extrema(e_df, "macro_f1_mean", "min")

                grounded = e_df[e_df["system_type"] != "LLM-Only"]
                best_g_acc_sys, best_g_acc = format_extrema(
                    grounded, "accuracy_mean", "max"
                )
                best_g_f1_sys, best_g_f1 = format_extrema(
                    grounded, "macro_f1_mean", "max"
                )

                row = {
                    "quarter": q,
                    "slice": slice_name,
                    "experiment_type": exp,
                    "n_systems": len(e_df),
                    "best_acc_system": best_acc_sys,
                    "best_acc": best_acc,
                    "best_grounded_acc_system": best_g_acc_sys,
                    "best_grounded_acc": best_g_acc,
                    "worst_acc_system": worst_acc_sys,
                    "worst_acc": worst_acc,
                    "best_macro_f1_system": best_f1_sys,
                    "best_macro_f1": best_f1,
                    "best_grounded_f1_system": best_g_f1_sys,
                    "best_grounded_f1": best_g_f1,
                    "worst_macro_f1_system": worst_f1_sys,
                    "worst_macro_f1": worst_f1,
                }

                if "total_latency_mean" in e_df.columns:
                    fast_sys, fast_lat = format_extrema(
                        e_df, "total_latency_mean", "min"
                    )
                    slow_sys, slow_lat = format_extrema(
                        e_df, "total_latency_mean", "max"
                    )
                    row["fastest_system"] = fast_sys
                    row["fastest_lat_s"] = round(fast_lat, 2)
                    row["slowest_system"] = slow_sys
                    row["slowest_lat_s"] = round(slow_lat, 2)

                rows.append(row)

    return pd.DataFrame(rows)


def build_quarter_tables():
    base_dir = Path(os.getenv("ANALYSIS_OUTPUT_DIR", "Outputs/analysis_results"))
    quarters_root = base_dir / "quarters"
    quarters_root.mkdir(parents=True, exist_ok=True)

    eff, per_class = load_master_tables(base_dir)

    for slice_name, ds, meta in SLICES:
        s_eff = eff[(eff["dataset_name"] == ds) & (eff["use_metadata"] == meta)]
        s_pc = per_class[
            (per_class["dataset_name"] == ds) & (per_class["use_metadata"] == meta)
        ]

        matrix_df = build_readable_matrix(s_eff)
        pc_df = sort_per_class(s_pc)

        matrix_df.to_csv(quarters_root / f"{slice_name}_matrix.csv", index=False)
        pc_df.to_csv(quarters_root / f"{slice_name}_per_class.csv", index=False)
        logger.info(
            f"Saved {slice_name}_matrix.csv ({len(matrix_df)} rows) & "
            f"{slice_name}_per_class.csv ({len(pc_df)} rows)"
        )

    bw_df = build_best_worst(eff)
    bw_df.to_csv(quarters_root / "best_worst.csv", index=False)
    logger.info(f"Saved best_worst.csv ({len(bw_df)} rows) -> {quarters_root}")


if __name__ == "__main__":
    build_quarter_tables()
