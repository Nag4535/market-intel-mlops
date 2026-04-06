"""
Dataset Preparation
Downloads the Financial PhraseBank dataset from HuggingFace.
This is a gold-standard dataset of 5000 financial sentences
labeled by financial domain experts as:
  - positive (good news for the company/stock)
  - negative (bad news for the company/stock)  
  - neutral  (factual, no clear direction)

Run with: python src/training/prepare_dataset.py
"""

import json
import logging
from pathlib import Path
from datasets import load_dataset, DatasetDict, Dataset
from sklearn.model_selection import train_test_split
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
log = logging.getLogger(__name__)

# Label mappings
LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}

# Where to save the prepared dataset
SAVE_PATH = Path("data/processed/sentiment_dataset")
SAVE_PATH.mkdir(parents=True, exist_ok=True)


def load_phrasebank() -> pd.DataFrame:
    """
    Load the Financial PhraseBank dataset.
    sentences_allagree means we only use sentences
    where ALL human annotators agreed on the label.
    This gives us the highest quality training data.
    """
    log.info("Downloading Financial PhraseBank from HuggingFace...")
    log.info("This may take a minute...")

    dataset = load_dataset(
        "financial_phrasebank",
        "sentences_allagree",
        trust_remote_code=True,
    )

    df = dataset["train"].to_pandas()
    df = df.rename(columns={
        "sentence": "text",
        "label": "label_id"
    })
    df["label"] = df["label_id"].map({
        0: "negative",
        1: "neutral",
        2: "positive"
    })
    df["source"] = "financial_phrasebank"

    log.info(f"Loaded {len(df)} samples from Financial PhraseBank")
    log.info(f"Label distribution:")
    log.info(f"\n{df['label'].value_counts()}")

    return df[["text", "label", "label_id", "source"]]


def clean_text(text: str) -> str:
    """Basic text cleaning."""
    if not isinstance(text, str):
        return ""
    # Remove extra whitespace
    text = " ".join(text.split())
    return text.strip()


def build_dataset() -> DatasetDict:
    """
    Load, clean and split the dataset into
    train (80%), validation (10%), test (10%).
    """
    df = load_phrasebank()

    # Clean all text
    df["text"] = df["text"].apply(clean_text)

    # Remove empty texts
    df = df[df["text"].str.len() > 10]

    # Remove duplicates
    df = df.drop_duplicates(subset=["text"])

    log.info(f"After cleaning: {len(df)} samples")

    # Split into train/validation/test
    # stratify=df["label"] ensures equal label
    # distribution in each split
    train_df, temp_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df["label"],
        random_state=42,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        stratify=temp_df["label"],
        random_state=42,
    )

    log.info(f"Train size     : {len(train_df)}")
    log.info(f"Validation size: {len(val_df)}")
    log.info(f"Test size      : {len(test_df)}")

    # Convert to HuggingFace DatasetDict format
    dataset = DatasetDict({
        "train": Dataset.from_pandas(
            train_df.reset_index(drop=True)
        ),
        "validation": Dataset.from_pandas(
            val_df.reset_index(drop=True)
        ),
        "test": Dataset.from_pandas(
            test_df.reset_index(drop=True)
        ),
    })

    # Save to disk
    dataset.save_to_disk(str(SAVE_PATH))
    log.info(f"Dataset saved to {SAVE_PATH}")

    # Save label mappings
    with open("data/processed/label_mappings.json", "w") as f:
        json.dump({
            "label2id": LABEL2ID,
            "id2label": ID2LABEL
        }, f, indent=2)

    log.info("Label mappings saved!")
    log.info("\nSample training examples:")
    for i in range(3):
        log.info(f"  Text : {dataset['train'][i]['text']}")
        log.info(f"  Label: {dataset['train'][i]['label']}")
        log.info("")

    return dataset


if __name__ == "__main__":
    dataset = build_dataset()
    log.info("Dataset preparation complete!")
    log.info("Next step: run src/training/train.py")