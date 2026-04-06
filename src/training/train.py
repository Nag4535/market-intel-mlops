"""
FinBERT Fine-Tuning Script
Fine-tunes ProsusAI/finbert for 3-class financial
sentiment classification using Apple MPS GPU.
All experiments tracked in MLflow.

Run with: python src/training/train.py
"""

import os
import json
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import mlflow
import mlflow.pytorch
import torch
from datasets import load_from_disk
from dotenv import load_dotenv
from sklearn.metrics import classification_report
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    DataCollatorWithPadding,
)
import evaluate

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
log = logging.getLogger(__name__)

# ── Config from .env ──────────────────────────────────────
BASE_MODEL     = os.getenv("BASE_MODEL", "ProsusAI/finbert")
NUM_LABELS     = int(os.getenv("NUM_LABELS", "3"))
MAX_SEQ_LENGTH = int(os.getenv("MAX_SEQ_LENGTH", "128"))
BATCH_SIZE     = int(os.getenv("BATCH_SIZE", "8"))
NUM_EPOCHS     = int(os.getenv("NUM_EPOCHS", "3"))
LEARNING_RATE  = float(os.getenv("LEARNING_RATE", "2e-5"))
WARMUP_RATIO   = float(os.getenv("WARMUP_RATIO", "0.1"))
WEIGHT_DECAY   = float(os.getenv("WEIGHT_DECAY", "0.01"))

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}

DATA_PATH  = Path("data/processed/sentiment_dataset")
OUTPUT_DIR = Path("models/finbert-finetuned")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ── Device selection ──────────────────────────────────────
def get_device() -> str:
    """
    Automatically pick the best available device.
    MPS = Apple Silicon GPU (fastest on your M5)
    CUDA = NVIDIA GPU
    CPU = slowest fallback
    """
    if torch.backends.mps.is_available():
        log.info("Using Apple MPS GPU - your M5 chip!")
        return "mps"
    elif torch.cuda.is_available():
        log.info(f"Using CUDA GPU")
        return "cuda"
    else:
        log.warning("No GPU found - using CPU (slower)")
        return "cpu"


# ── Metrics ───────────────────────────────────────────────
accuracy_metric = evaluate.load("accuracy")
f1_metric       = evaluate.load("f1")


def compute_metrics(eval_pred):
    """
    Calculate accuracy and F1 score during training.
    Called automatically after each epoch by the Trainer.
    """
    logits, labels = eval_pred
    predictions    = np.argmax(logits, axis=-1)

    accuracy = accuracy_metric.compute(
        predictions=predictions,
        references=labels
    )
    f1 = f1_metric.compute(
        predictions=predictions,
        references=labels,
        average="weighted"
    )
    return {
        "accuracy":    accuracy["accuracy"],
        "f1_weighted": f1["f1"],
    }


# ── Tokenisation ──────────────────────────────────────────
def tokenize_dataset(dataset, tokenizer):
    """
    Convert raw text into token IDs that FinBERT
    can understand. Like translating English into
    the model's internal language.
    """
    def tokenize(batch):
        result = tokenizer(
        batch["text"],
        truncation=True,
        padding=False,
        max_length=MAX_SEQ_LENGTH,
    )
        result["labels"] = batch["label_id"]
        return result
    return dataset.map(
    tokenize,
    batched=True,
    remove_columns=["text", "label", "source"]
)

# ── Main training function ────────────────────────────────
def train():
    device = get_device()

    # ── MLflow setup ──────────────────────────────────────
    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    )
    mlflow.set_experiment(
        os.getenv("MLFLOW_EXPERIMENT_NAME", "finbert-sentiment")
    )

    run_name = f"finbert-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    log.info(f"Starting MLflow run: {run_name}")

    with mlflow.start_run(run_name=run_name) as run:

        # Log all hyperparameters to MLflow
        mlflow.log_params({
            "base_model":      BASE_MODEL,
            "max_seq_length":  MAX_SEQ_LENGTH,
            "batch_size":      BATCH_SIZE,
            "num_epochs":      NUM_EPOCHS,
            "learning_rate":   LEARNING_RATE,
            "warmup_ratio":    WARMUP_RATIO,
            "weight_decay":    WEIGHT_DECAY,
            "device":          device,
        })

        # ── Load dataset ──────────────────────────────────
        log.info("Loading dataset...")
        dataset = load_from_disk(str(DATA_PATH))
        log.info(f"Train: {len(dataset['train'])} samples")
        log.info(f"Val  : {len(dataset['validation'])} samples")
        log.info(f"Test : {len(dataset['test'])} samples")

        mlflow.log_params({
            "train_size": len(dataset["train"]),
            "val_size":   len(dataset["validation"]),
            "test_size":  len(dataset["test"]),
        })

        # ── Load FinBERT ───────────────────────────────────
        log.info(f"Loading {BASE_MODEL}...")
        log.info("This downloads ~500MB the first time...")

        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        model     = AutoModelForSequenceClassification.from_pretrained(
            BASE_MODEL,
            num_labels=NUM_LABELS,
            id2label=ID2LABEL,
            label2id=LABEL2ID,
            ignore_mismatched_sizes=True,
        )
        model = model.to(device)

        total_params = sum(p.numel() for p in model.parameters())
        log.info(f"Model loaded! Parameters: {total_params:,}")

        # ── Tokenise dataset ──────────────────────────────
        log.info("Tokenising dataset...")
        tokenized     = tokenize_dataset(dataset, tokenizer)
        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

        # ── Training arguments ────────────────────────────
        training_args = TrainingArguments(
            output_dir=str(OUTPUT_DIR / "checkpoints"),
            num_train_epochs=NUM_EPOCHS,
            per_device_train_batch_size=BATCH_SIZE,
            per_device_eval_batch_size=BATCH_SIZE * 2,
            learning_rate=LEARNING_RATE,
            warmup_ratio=WARMUP_RATIO,
            weight_decay=WEIGHT_DECAY,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1_weighted",
            greater_is_better=True,
            logging_steps=50,
            report_to="none",
            # MPS specific settings
            use_mps_device=(device == "mps"),
            fp16=False,
            dataloader_num_workers=0,
            seed=42,
        )

        # ── Trainer ───────────────────────────────────────
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized["train"],
            eval_dataset=tokenized["validation"],
            tokenizer=tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            callbacks=[
                EarlyStoppingCallback(early_stopping_patience=2)
            ],
        )

        # ── Train! ────────────────────────────────────────
        log.info("Starting training!")
        log.info(f"This will take ~30-45 mins on M5 MPS GPU")
        log.info("Watch MLflow at http://localhost:5000")

        train_result = trainer.train()

        # Log training metrics
        mlflow.log_metrics({
            "train_loss": train_result.training_loss,
            "train_runtime": train_result.metrics[
                "train_runtime"
            ],
        })

        # ── Evaluate on validation set ────────────────────
        log.info("Evaluating on validation set...")
        val_metrics = trainer.evaluate(tokenized["validation"])

        mlflow.log_metrics({
            "val_accuracy":    val_metrics["eval_accuracy"],
            "val_f1_weighted": val_metrics["eval_f1_weighted"],
            "val_loss":        val_metrics["eval_loss"],
        })

        log.info(f"Validation Accuracy: {val_metrics['eval_accuracy']:.4f}")
        log.info(f"Validation F1      : {val_metrics['eval_f1_weighted']:.4f}")

        # ── Evaluate on test set ───────────────────────────
        log.info("Evaluating on test set...")
        test_preds  = trainer.predict(tokenized["test"])
        test_labels = test_preds.label_ids
        test_pred_ids = np.argmax(
            test_preds.predictions, axis=-1
        )

        test_accuracy = (test_pred_ids == test_labels).mean()
        report = classification_report(
            test_labels,
            test_pred_ids,
            target_names=["negative", "neutral", "positive"],
            output_dict=True,
        )

        mlflow.log_metrics({
            "test_accuracy":    test_accuracy,
            "test_f1_weighted": report["weighted avg"]["f1-score"],
            "test_f1_negative": report["negative"]["f1-score"],
            "test_f1_neutral":  report["neutral"]["f1-score"],
            "test_f1_positive": report["positive"]["f1-score"],
        })

        log.info(f"\nTest Results:")
        log.info(f"Accuracy: {test_accuracy:.4f}")
        log.info(
            f"F1 Score: {report['weighted avg']['f1-score']:.4f}"
        )
        log.info(f"\nDetailed Report:")
        log.info(classification_report(
            test_labels,
            test_pred_ids,
            target_names=["negative", "neutral", "positive"]
        ))

        # ── Save model ────────────────────────────────────
        model_save_path = OUTPUT_DIR / "final"
        trainer.save_model(str(model_save_path))
        tokenizer.save_pretrained(str(model_save_path))
        log.info(f"Model saved to {model_save_path}")

        # Log model to MLflow
        mlflow.pytorch.log_model(
            pytorch_model=model,
            artifact_path="model",
            registered_model_name=os.getenv(
                "MLFLOW_MODEL_NAME",
                "market-intel-sentiment"
            ),
        )

        log.info(f"\nTraining complete!")
        log.info(f"MLflow run ID: {run.info.run_id}")
        log.info(f"View results : http://localhost:5000")

        return run.info.run_id


if __name__ == "__main__":
    train()