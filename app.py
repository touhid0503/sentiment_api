import os
import numpy as np
import keras
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH = "sentiment_analysis_model.keras"
TOKENIZER_PATH = "tokenizer.json"
MAX_LEN = 100
NUM_CLASSES = 4

LABELS = {
    0: "very negative",
    1: "negative",
    2: "positive",
    3: "very positive",
}

# ── Global state ──────────────────────────────────────────────────────────────
model = None
tokenizer = None


# ── Lifespan: load model AFTER port opens (fixes Render port timeout) ─────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, tokenizer
    model = keras.saving.load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, "r", encoding="utf-8") as f:
        tokenizer = tokenizer_from_json(f.read())
    yield  # app runs here


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Sentiment Analysis API",
    description="4-class sentiment prediction using a Bidirectional LSTM",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    text: str
    label: str
    label_index: int
    confidence: float
    probabilities: dict[str, float]


class BatchRequest(BaseModel):
    texts: list[str]


class BatchResponse(BaseModel):
    results: list[PredictResponse]


def preprocess(texts: list[str]) -> np.ndarray:
    sequences = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(sequences, maxlen=MAX_LEN, padding="post", truncating="post")
    return padded.astype(np.float32)


def build_response(text: str, probs: np.ndarray) -> PredictResponse:
    idx = int(np.argmax(probs))
    return PredictResponse(
        text=text,
        label=LABELS[idx],
        label_index=idx,
        confidence=float(probs[idx]),
        probabilities={LABELS[i]: float(probs[i]) for i in range(NUM_CLASSES)},
    )


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "model": MODEL_PATH}


@app.get("/health", tags=["Health"])
def health():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict(req: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty")
    inputs = preprocess([req.text])
    probs = model.predict(inputs, verbose=0)[0]
    return build_response(req.text, probs)


@app.post("/predict/batch", response_model=BatchResponse, tags=["Inference"])
def predict_batch(req: BatchRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    if not req.texts:
        raise HTTPException(status_code=422, detail="texts list must not be empty")
    if len(req.texts) > 64:
        raise HTTPException(status_code=422, detail="max 64 texts per batch")
    inputs = preprocess(req.texts)
    all_probs = model.predict(inputs, verbose=0)
    results = [build_response(t, p) for t, p in zip(req.texts, all_probs)]
    return BatchResponse(results=results)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
