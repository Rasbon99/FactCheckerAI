import os
import sqlite3
from pathlib import Path
import dotenv
import pandas as pd

dotenv.load_dotenv("key.env", override=False)

QUARTERS = ("q1", "q2", "q3", "q4")


def normalize_label(label: str | None) -> str | None:
    if label is None:
        return None
    cleaned = label.strip()
    if cleaned == "Conflicting Evidence/Cherry-picking":
        return "Conflicting Evidence/Cherrypicking"
    return cleaned


def load_experiments(
    db_dir: str | Path | None = None,
    use_cache: bool = True,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Loads the `experiments` table from Outputs/q1.db..q4.db in read-only mode,
    applies standard normalization, and optionally caches to Parquet.
    """
    base_dir = Path(db_dir or os.getenv("ANALYSIS_DB_DIR", "Outputs"))
    cache_dir = base_dir / "analysis_cache"
    cache_file = cache_dir / "all_experiments.parquet"

    if use_cache and not force_refresh and cache_file.exists():
        return pd.read_parquet(cache_file)

    dfs = []
    for q in QUARTERS:
        db_path = base_dir / f"{q}.db"
        if not db_path.exists():
            raise FileNotFoundError(f"Expected merged DB not found: {db_path}")

        with sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True) as conn:
            df_q = pd.read_sql_query("SELECT * FROM experiments", conn)
        df_q["source_db"] = q
        dfs.append(df_q)

    df = pd.concat(dfs, ignore_index=True)

    # Standardize labels & outcome flags
    df["gt_norm"] = df["ground_truth"].map(normalize_label)
    df["pred_norm"] = df["predicted_label"].map(normalize_label)
    df["is_error"] = df["predicted_label"] == "Error"
    df["is_correct"] = (~df["is_error"]) & (df["gt_norm"] == df["pred_norm"])

    # Aggregate stage metrics
    latency_cols = [c for c in df.columns if c.startswith("latency_")]
    token_cols = [c for c in df.columns if c.startswith("tokens_")]
    call_cols = [c for c in df.columns if c.startswith("calls_")]

    if latency_cols:
        df["total_latency"] = df[latency_cols].fillna(0).sum(axis=1)
    if token_cols:
        df["total_tokens"] = df[token_cols].fillna(0).sum(axis=1)
    if call_cols:
        df["total_calls"] = df[call_cols].fillna(0).sum(axis=1)

    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_file, index=False)

    return df


if __name__ == "__main__":
    df = load_experiments(force_refresh=True)
    print(f"Loaded {len(df):,} rows across {df['source_db'].nunique()} quarters.")
    print(df.groupby("source_db").size())
