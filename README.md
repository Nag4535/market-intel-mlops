# market-intel-mlops# Market Intel — MLOps

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2-orange)
![HuggingFace](https://img.shields.io/badge/HuggingFace-FinBERT-yellow)
![MLflow](https://img.shields.io/badge/MLflow-2.8-blue)
![Accuracy](https://img.shields.io/badge/Accuracy-97.79%25-green)

FinBERT fine-tuning, MLflow experiment tracking,
local inference API, and drift detection.
Part 2 of 3 in the Market Intelligence Platform.

## Architecture
```
Financial PhraseBank ──► prepare_dataset.py
                                │
                                ▼
                         train.py (FinBERT + MPS)
                                │
                                ▼
                        MLflow Tracking Server
                                │
                       Champion/Challenger Eval
                                │
                                ▼
                        Local FastAPI Server
                                │
                                ▼
                     Evidently Drift Detection
```

## Model Performance

| Metric | Score |
|---|---|
| Test Accuracy | 97.79% |
| Test F1 Weighted | 97.81% |
| Negative F1 | 97% |
| Neutral F1 | 99% |
| Positive F1 | 96% |
| Training Time | 2 minutes (M5 MPS GPU) |
| Base Model | ProsusAI/finbert |
| Dataset | Financial PhraseBank (2264 samples) |

## Tech Stack

| Tool | Purpose |
|---|---|
| FinBERT | Pre-trained financial language model |
| PyTorch + MPS | GPU accelerated training on Apple Silicon |
| HuggingFace Transformers | Model loading and fine-tuning |
| MLflow | Experiment tracking and model registry |
| FastAPI | Local inference server |
| Evidently AI | Data drift detection |

## Quick Start

### 1. Setup
```bash
git clone https://github.com/Nag4535/market-intel-mlops
cd market-intel-mlops
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Start MLflow
```bash
mlflow server --host 0.0.0.0 --port 5000
```

### 3. Prepare Dataset
```bash
python src/training/prepare_dataset.py
```

### 4. Fine-tune FinBERT
```bash
python src/training/train.py
```

### 5. Start Inference Server
```bash
uvicorn src.serving.local_server:app --reload --port 8000
```

### 6. Test the API
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"texts": ["NVIDIA reports record earnings"]}'
```

### 7. Run Drift Detection
```bash
python src/drift/detect_drift.py
```

## Project Structure
```
market-intel-mlops/
├── src/
│   ├── training/
│   │   ├── prepare_dataset.py  # Download and prepare data
│   │   └── train.py            # FinBERT fine-tuning
│   ├── serving/
│   │   └── local_server.py     # FastAPI inference server
│   └── drift/
│       └── detect_drift.py     # PSI drift monitoring
├── data/
│   └── processed/              # Tokenised dataset
├── .env.example
├── requirements.txt
└── README.md
```

## API Reference

### POST /predict
Classify sentiment of financial headlines.

**Request:**
```json
{
  "texts": [
    "NVIDIA reports record quarterly earnings"
  ]
}
```

**Response:**
```json
{
  "results": [
    {
      "text": "NVIDIA reports record quarterly earnings",
      "label": "positive",
      "confidence": 0.9963,
      "probabilities": {
        "negative": 0.0022,
        "neutral": 0.0015,
        "positive": 0.9963
      },
      "inference_ms": 197.01
    }
  ],
  "device": "mps"
}
```

### GET /health
Check if server is running and model is loaded.

## MLflow UI

View all experiments at:
```
http://localhost:5000
```

## Drift Detection

Uses Population Stability Index (PSI) to monitor
data distributions. Triggers retraining when:
- Text length PSI >= 0.15
- Word count PSI >= 0.15
- Model accuracy drops below 88%

## Key Engineering Decisions

**Why FinBERT?**
Pre-trained on financial text so it already
understands financial terminology. Fine-tuning
takes minutes instead of days.

**Why MPS?**
Apple Silicon M-series chips have GPU cores
accessible via Metal Performance Shaders.
PyTorch 2.x supports MPS natively — 3-5x
faster than CPU training.

**Why MLflow?**
Every experiment is tracked — hyperparameters,
metrics, model artifacts. Champion/challenger
evaluation prevents bad models reaching production.

## Part of Larger System

- [market-intel-data-pipeline](https://github.com/Nag4535/market-intel-data-pipeline) — feeds training data
- [market-intel-ai-agent](https://github.com/Nag4535/market-intel-ai-agent) — uses this model as a tool