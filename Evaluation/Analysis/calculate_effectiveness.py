import os
from pathlib import Path
from typing import Any, cast

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from Evaluation.Utils.data_loader import load_experiments
from log import Logger

logger = Logger("effectiveness").get_logger()


def clean_float(val: float, decimals: int = 4) -> float:
    """Snap IEEE-754 near-zero noise to 0.0 and round cleanly for CSV/Excel export."""
    if pd.isna(val) or abs(val) < 1e-12:
        return 0.0
    return round(float(val), decimals)


def calculate_effectiveness(save_csv: bool = True):
    logger.info("Loading normalized experiment data from Parquet cache...")
    df = load_experiments()

    # Filter out missing ground truth
    df = df[df["gt_norm"].notna() & (~df["gt_norm"].isin(["", "Not Provided"]))].copy()

    if df.empty:
        logger.warning("No valid experiment data found!")
        return

    logger.info(f"Loaded {len(df):,} fact-checking trials.")

    # Uppercase normalized labels (hyphen mismatch already fixed in data_loader)
    df["gt_upper"] = df["gt_norm"].str.strip().str.upper()
    df["pred_upper"] = df["pred_norm"].fillna("ERROR").str.strip().str.upper()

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

    summary_rows = []
    per_class_rows = []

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

        meta_str = (
            "N/A" if pd.isna(cast(Any, use_meta)) else ("ON" if use_meta else "OFF")
        )

        dataset_upper = str(ds_name).upper()
        if "AVERITEC" in dataset_upper:
            expected_labels = [
                "SUPPORTED",
                "REFUTED",
                "NOT ENOUGH EVIDENCE",
                "CONFLICTING EVIDENCE/CHERRYPICKING",
            ]
        elif "FEVER" in dataset_upper:
            expected_labels = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]
        else:
            expected_labels = sorted(
                list(set(group["gt_upper"]).union(set(group["pred_upper"])))
            )

        # Per-replicate metrics (mean ± std across rep_1..10)
        rep_accs, rep_macro_f1s, rep_weighted_f1s, rep_errs = [], [], [], []
        class_metrics: dict[str, dict[str, list[float]]] = {
            lbl: {"precision": [], "recall": [], "f1": []} for lbl in expected_labels
        }

        for _, rep_df in group.groupby("replicate", dropna=False):
            y_t = rep_df["gt_upper"].tolist()
            y_p = rep_df["pred_upper"].tolist()

            rep_accs.append(accuracy_score(y_t, y_p))
            rep_macro_f1s.append(
                f1_score(
                    y_t, y_p, labels=expected_labels, average="macro", zero_division=0
                )
            )
            rep_weighted_f1s.append(
                f1_score(
                    y_t,
                    y_p,
                    labels=expected_labels,
                    average="weighted",
                    zero_division=0,
                )
            )
            rep_errs.append(rep_df["is_error"].mean())

            rep_report = cast(
                dict[str, Any],
                classification_report(
                    y_t,
                    y_p,
                    labels=expected_labels,
                    output_dict=True,
                    zero_division=0,
                ),
            )
            for lbl in expected_labels:
                class_metrics[lbl]["precision"].append(rep_report[lbl]["precision"])
                class_metrics[lbl]["recall"].append(rep_report[lbl]["recall"])
                class_metrics[lbl]["f1"].append(rep_report[lbl]["f1-score"])

        acc_mean = clean_float(pd.Series(rep_accs).mean())
        acc_std = clean_float(pd.Series(rep_accs).std(ddof=1))
        macro_f1_mean = clean_float(pd.Series(rep_macro_f1s).mean())
        macro_f1_std = clean_float(pd.Series(rep_macro_f1s).std(ddof=1))
        weighted_f1_mean = clean_float(pd.Series(rep_weighted_f1s).mean())
        weighted_f1_std = clean_float(pd.Series(rep_weighted_f1s).std(ddof=1))
        err_mean = clean_float(pd.Series(rep_errs).mean())

        # Pooled classification report & invalid label audit
        y_true = group["gt_upper"].tolist()
        y_pred = group["pred_upper"].tolist()

        cleaned_y_pred = []
        hallucinated_labels = set()
        for pred in y_pred:
            if pred in expected_labels:
                cleaned_y_pred.append(pred)
            elif pred == "ERROR":
                cleaned_y_pred.append("ERROR")
            else:
                cleaned_y_pred.append("INVALID_PREDICTION")
                hallucinated_labels.add(pred)

        pooled_report_dict = cast(
            dict[str, Any],
            classification_report(
                y_true,
                cleaned_y_pred,
                labels=expected_labels,
                output_dict=True,
                zero_division=0,
            ),
        )
        pooled_report_str = classification_report(
            y_true, cleaned_y_pred, labels=expected_labels, zero_division=0
        )

        logger.info(
            f"[{quarter}] {sys_type} | {ds_name} | {exp_type} | META: {meta_str} | "
            f"Acc: {acc_mean:.4f} ± {acc_std:.4f} | Macro-F1: {macro_f1_mean:.4f} ± {macro_f1_std:.4f} | "
            f"Err: {err_mean*100:.2f}% (n={len(group):,})"
        )
        logger.debug("\n%s", pooled_report_str)

        if hallucinated_labels:
            invalid_count = cleaned_y_pred.count("INVALID_PREDICTION")
            logger.warning(
                f"[{quarter}] {sys_type} ({ds_name}/{exp_type}): {invalid_count} invalid labels: {hallucinated_labels}"
            )

        base_meta = {
            "quarter": quarter,
            "llm_model": llm_model,
            "embedding_model": embed_model,
            "system_type": sys_type,
            "dataset_name": ds_name,
            "environment": env,
            "experiment_type": exp_type,
            "use_metadata": meta_str,
            "n_claims": len(group),
            "n_replicates": len(rep_accs),
        }

        summary_rows.append(
            {
                **base_meta,
                "accuracy_mean": acc_mean,
                "accuracy_std": acc_std,
                "macro_f1_mean": macro_f1_mean,
                "macro_f1_std": macro_f1_std,
                "weighted_f1_mean": weighted_f1_mean,
                "weighted_f1_std": weighted_f1_std,
                "error_rate": err_mean,
                "invalid_label_count": cleaned_y_pred.count("INVALID_PREDICTION"),
            }
        )

        for lbl in expected_labels:
            support_total = int(pooled_report_dict[lbl]["support"])
            per_class_rows.append(
                {
                    **base_meta,
                    "class_label": lbl,
                    "support_total": support_total,
                    "support_per_rep": support_total // max(len(rep_accs), 1),
                    "precision_mean": clean_float(
                        pd.Series(class_metrics[lbl]["precision"]).mean()
                    ),
                    "precision_std": clean_float(
                        pd.Series(class_metrics[lbl]["precision"]).std(ddof=1)
                    ),
                    # Recall == per-class accuracy (TP / (TP + FN))
                    "per_class_accuracy_mean": clean_float(
                        pd.Series(class_metrics[lbl]["recall"]).mean()
                    ),
                    "per_class_accuracy_std": clean_float(
                        pd.Series(class_metrics[lbl]["recall"]).std(ddof=1)
                    ),
                    "f1_mean": clean_float(pd.Series(class_metrics[lbl]["f1"]).mean()),
                    "f1_std": clean_float(
                        pd.Series(class_metrics[lbl]["f1"]).std(ddof=1)
                    ),
                }
            )

    if save_csv:
        out_dir = Path(os.getenv("ANALYSIS_OUTPUT_DIR", "Outputs/analysis_results"))
        out_dir.mkdir(parents=True, exist_ok=True)

        summary_path = out_dir / "effectiveness_summary.csv"
        pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

        per_class_path = out_dir / "effectiveness_per_class.csv"
        pd.DataFrame(per_class_rows).to_csv(per_class_path, index=False)

        logger.info(f"Saved effectiveness summary to {summary_path}")
        logger.info(f"Saved per-class effectiveness to {per_class_path}")


if __name__ == "__main__":
    calculate_effectiveness()
