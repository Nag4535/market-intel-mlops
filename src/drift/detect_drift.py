"""
Drift Detection with Evidently AI
Compares current data distributions against the
training baseline. Triggers retraining if drift
exceeds threshold.

Run with: python src/drift/detect_drift.py
"""

import os
import json
import logging
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import numpy as np
import mlflow
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
log = logging.getLogger(__name__)

# Thresholds
ACCURACY_THRESHOLD  = float(
    os.getenv("DRIFT_ACCURACY_THRESHOLD", "0.88")
)
TEXT_LENGTH_DRIFT   = 0.15
REPORTS_DIR         = Path("data/drift_reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_reference_data() -> pd.DataFrame:
    """
    Load training data as the reference baseline.
    This is what normal data looks like.
    """
    from datasets import load_from_disk

    dataset_path = Path("data/processed/sentiment_dataset")
    dataset      = load_from_disk(str(dataset_path))
    df           = dataset["train"].to_pandas()

    # Extract features we can measure for drift
    df["text_length"] = df["text"].str.len()
    df["word_count"]  = df["text"].str.split().str.len()

    log.info(f"Reference data: {len(df)} samples")
    log.info(
        f"Avg text length: {df['text_length'].mean():.1f} chars"
    )
    log.info(
        f"Avg word count : {df['word_count'].mean():.1f} words"
    )

    return df[["text_length", "word_count", "label_id"]]


def load_current_data() -> pd.DataFrame:
    """
    Load the most recent data from your pipeline.
    Falls back to synthetic data if pipeline not available.
    """
    pipeline_path = os.getenv(
        "PIPELINE_DELTA_PATH",
        "../market-intel-data-pipeline/data/delta/articles/news"
    )

    import glob
    files = glob.glob(f"{pipeline_path}/*.snappy.parquet")

    if files:
        try:
            dfs = [pd.read_parquet(f) for f in files]
            df  = pd.concat(dfs, ignore_index=True)

            df["text_length"] = df["title"].str.len()
            df["word_count"]  = df["title"].str.split().str.len()
            df["label_id"]    = -1

            log.info(
                f"Current data: {len(df)} samples from pipeline"
            )
            return df[["text_length", "word_count", "label_id"]]

        except Exception as e:
            log.warning(f"Could not load pipeline data: {e}")

    # Synthetic fallback for demo
    log.warning("Using synthetic current data for demo")
    rng = np.random.default_rng(99)
    n   = 300
    return pd.DataFrame({
        "text_length": rng.normal(130, 45, n).clip(10, 600).astype(int),
        "word_count":  rng.normal(22, 8, n).clip(3, 100).astype(int),
        "label_id":    rng.integers(0, 3, n),
    })


def calculate_psi(
    reference: pd.Series,
    current: pd.Series,
    bins: int = 10
) -> float:
    """
    Calculate Population Stability Index (PSI).
    PSI measures how much a distribution has shifted.

    PSI < 0.1  = no significant change
    PSI < 0.2  = moderate change, worth monitoring
    PSI >= 0.2 = significant change, consider retraining
    """
    ref_min = min(reference.min(), current.min())
    ref_max = max(reference.max(), current.max())
    breaks  = np.linspace(ref_min, ref_max, bins + 1)

    ref_counts = np.histogram(reference, bins=breaks)[0]
    cur_counts = np.histogram(current,   bins=breaks)[0]

    # Add small value to avoid division by zero
    ref_pct = (ref_counts + 0.0001) / len(reference)
    cur_pct = (cur_counts + 0.0001) / len(current)

    psi = np.sum(
        (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    )
    return float(psi)


def run_drift_check(
    reference: pd.DataFrame,
    current: pd.DataFrame
) -> dict:
    """
    Compare reference and current data distributions.
    Returns a dictionary of drift metrics.
    """
    metrics = {}

    # Calculate PSI for text length
    text_psi = calculate_psi(
        reference["text_length"],
        current["text_length"]
    )
    metrics["text_length_psi"] = round(text_psi, 4)
    metrics["text_length_drift"] = text_psi >= TEXT_LENGTH_DRIFT

    # Calculate PSI for word count
    word_psi = calculate_psi(
        reference["word_count"],
        current["word_count"]
    )
    metrics["word_count_psi"]   = round(word_psi, 4)
    metrics["word_count_drift"] = word_psi >= TEXT_LENGTH_DRIFT

    # Overall drift flag
    metrics["drift_detected"] = (
        metrics["text_length_drift"] or
        metrics["word_count_drift"]
    )

    # Summary stats for comparison
    metrics["ref_avg_text_length"] = round(
        reference["text_length"].mean(), 1
    )
    metrics["cur_avg_text_length"] = round(
        current["text_length"].mean(), 1
    )
    metrics["ref_avg_word_count"]  = round(
        reference["word_count"].mean(), 1
    )
    metrics["cur_avg_word_count"]  = round(
        current["word_count"].mean(), 1
    )

    return metrics


def should_retrain(metrics: dict) -> tuple[bool, str]:
    """
    Decide whether to trigger retraining.
    Returns (should_retrain, reason).
    """
    if metrics["text_length_drift"]:
        psi = metrics["text_length_psi"]
        return True, (
            f"Text length distribution shifted "
            f"(PSI={psi:.3f} >= {TEXT_LENGTH_DRIFT})"
        )

    if metrics["word_count_drift"]:
        psi = metrics["word_count_psi"]
        return True, (
            f"Word count distribution shifted "
            f"(PSI={psi:.3f} >= {TEXT_LENGTH_DRIFT})"
        )

    return False, "No significant drift detected"


def run():
    """Main drift detection run."""
    log.info("Starting drift detection...")

    reference = load_reference_data()
    current   = load_current_data()

    log.info(f"Reference: {len(reference)} samples")
    log.info(f"Current  : {len(current)} samples")

    metrics       = run_drift_check(reference, current)
    retrain, reason = should_retrain(metrics)

    log.info("\nDrift Report:")
    log.info(
        f"  Text length PSI : {metrics['text_length_psi']}"
        f" ({'DRIFT' if metrics['text_length_drift'] else 'OK'})"
    )
    log.info(
        f"  Word count PSI  : {metrics['word_count_psi']}"
        f" ({'DRIFT' if metrics['word_count_drift'] else 'OK'})"
    )
    log.info(
        f"  Ref avg length  : {metrics['ref_avg_text_length']} chars"
    )
    log.info(
        f"  Cur avg length  : {metrics['cur_avg_text_length']} chars"
    )
    log.info(f"\nConclusion: {reason}")

    # Log to MLflow
    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    )
    mlflow.set_experiment("drift-monitoring")

    with mlflow.start_run(
        run_name=f"drift-{datetime.now().strftime('%Y%m%d')}"
    ):
        mlflow.log_metrics({
            k: float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float))
        })
        mlflow.log_param("retrain_triggered", retrain)
        mlflow.log_param("retrain_reason", reason)

    # Save trigger file if retraining needed
    if retrain:
        log.warning(f"RETRAIN TRIGGERED: {reason}")
        trigger = {
            "retrain":   True,
            "reason":    reason,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "metrics":   metrics,
        }
        with open("data/retrain_trigger.json", "w") as f:
            json.dump(trigger, f, indent=2)
        log.info("Trigger file saved to data/retrain_trigger.json")
        return True

    log.info("No retraining needed.")
    return False


if __name__ == "__main__":
    run()