import os
import json
import numpy as np
import keras
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH = "sentiment_analysis_model.keras"
TOKENIZER_PATH = "tokenizer.json"  # see note below if you don't have this
MAX_LEN = 100
VOCAB_SIZE = 20_000
NUM_CLASSES = 4

# Label map — adjust to match your training labels
LABELS = {
    0: "very negative",
    1: "negative",
    2: "positive",
    3: "very positive",
}

# ── Load model ────────────────────────────────────────────────────────────────
model = keras.saving.load_model(MODEL_PATH)

# ── Load tokenizer ────────────────────────────────────────────────────────────
# If you saved with Keras Tokenizer:
#   tokenizer.get_config() -> json  (see how to save below)
# If you used a HuggingFace tokenizer, swap this block accordingly.
try:
    with open(TOKENIZER_PATH, "r", encoding="utf-8") as f:
        tokenizer = tokenizer_from_json(f.read())
except FileNotFoundError:
    raise RuntimeError(
        f"Tokenizer file '{TOKENIZER_PATH}' not found. "
        "Save your tokenizer during training:\n\n"
        "  import json\n"
        "  with open('tokenizer.json', 'w') as f:\n"
        "      f.write(tokenizer.to_json())\n"
    )

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Sentiment Analysis API",
    description="4-class sentiment prediction using a Bidirectional LSTM",
    version="1.0.0",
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
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty")
    inputs = preprocess([req.text])
    probs = model.predict(inputs, verbose=0)[0]
    return build_response(req.text, probs)


@app.post("/predict/batch", response_model=BatchResponse, tags=["Inference"])
def predict_batch(req: BatchRequest):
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
