"""
Local Inference Server
Serves your fine-tuned FinBERT model via FastAPI.
Send a headline, get back a sentiment prediction.

Run with: uvicorn src.serving.local_server:app --reload --port 8000
Test with: curl -X POST http://localhost:8000/predict \
           -H "Content-Type: application/json" \
           -d '{"texts": ["NVIDIA stock surges after earnings"]}'
"""

import time
import logging
import torch
import torch.nn.functional as F
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
log = logging.getLogger(__name__)

# ── App setup ─────────────────────────────────────────────
app = FastAPI(
    title="Market Intel Sentiment API",
    description="FinBERT financial sentiment classifier",
    version="1.0.0",
)

# ── Label mapping ─────────────────────────────────────────
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}

# ── Model path ────────────────────────────────────────────
MODEL_PATH = Path("models/finbert-finetuned/final")

# ── Global model state ────────────────────────────────────
# We load the model once at startup and reuse it
# for every request — loading takes ~5 seconds so
# we never want to load it per request
state = {
    "model":     None,
    "tokenizer": None,
    "device":    None,
}


def get_device() -> str:
    """Pick best available device."""
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"


# ── Load model on startup ─────────────────────────────────
@app.on_event("startup")
async def load_model():
    """
    Load the model when the server starts.
    This runs once and keeps the model in memory
    for fast predictions on every request.
    """
    device = get_device()
    log.info(f"Loading model on {device}...")

    if not MODEL_PATH.exists():
        log.warning(
            f"Fine-tuned model not found at {MODEL_PATH}"
        )
        log.warning("Using base ProsusAI/finbert instead")
        model_path = "ProsusAI/finbert"
    else:
        model_path = str(MODEL_PATH)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model     = AutoModelForSequenceClassification.from_pretrained(
        model_path
    )
    model = model.to(device)
    model.eval()

    state["model"]     = model
    state["tokenizer"] = tokenizer
    state["device"]    = device

    log.info(f"Model ready on {device}!")


# ── Request / Response schemas ────────────────────────────
class PredictRequest(BaseModel):
    texts: list[str]


class SingleResult(BaseModel):
    text:          str
    label:         str
    confidence:    float
    probabilities: dict[str, float]
    inference_ms:  float


class PredictResponse(BaseModel):
    results: list[SingleResult]
    device:  str


# ── Inference function ────────────────────────────────────
def run_inference(texts: list[str]) -> list[dict]:
    """
    Run the model on a list of texts.
    Returns label, confidence and full probabilities
    for each text.
    """
    model     = state["model"]
    tokenizer = state["tokenizer"]
    device    = state["device"]

    start = time.perf_counter()

    # Tokenise all texts at once (batch processing)
    inputs = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Run through the model
    with torch.no_grad():
        outputs = model(**inputs)

    # Convert logits to probabilities
    probs        = F.softmax(outputs.logits, dim=-1)
    predicted_ids = torch.argmax(probs, dim=-1)

    elapsed_ms = (time.perf_counter() - start) * 1000

    results = []
    for i, text in enumerate(texts):
        pred_id    = predicted_ids[i].item()
        pred_label = ID2LABEL[pred_id]
        confidence = probs[i][pred_id].item()

        results.append({
            "text":       text[:300],
            "label":      pred_label,
            "confidence": round(confidence, 4),
            "probabilities": {
                ID2LABEL[j]: round(probs[i][j].item(), 4)
                for j in range(len(ID2LABEL))
            },
            "inference_ms": round(elapsed_ms / len(texts), 2),
        })

    return results


# ── API Endpoints ─────────────────────────────────────────

@app.get("/")
def root():
    """Root endpoint — confirms server is running."""
    return {
        "name":    "Market Intel Sentiment API",
        "status":  "running",
        "model":   str(MODEL_PATH),
        "docs":    "/docs",
    }


@app.get("/health")
def health():
    """Health check endpoint."""
    return {
        "status":       "ok",
        "model_loaded": state["model"] is not None,
        "device":       state["device"],
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Predict sentiment for a list of financial texts.
    Send up to 32 texts in one request.
    """
    if not request.texts:
        raise HTTPException(
            status_code=400,
            detail="texts list cannot be empty"
        )
    if len(request.texts) > 32:
        raise HTTPException(
            status_code=400,
            detail="Maximum 32 texts per request"
        )
    if state["model"] is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded yet"
        )

    try:
        results = run_inference(request.texts)
        return PredictResponse(
            results=[SingleResult(**r) for r in results],
            device=state["device"],
        )
    except Exception as e:
        log.error(f"Inference error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )