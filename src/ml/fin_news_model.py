'''
fin_news_model.py
==============
Utility wrapper around the fine‑tuned financial news sentiment model.
The model files (config.json, model.safetensors, tokenizer files) are expected
under ``src/ml/fin_news_model_weights`` which is created by unzipping the
``fin_news_model.zip`` archive.
'''

import os
from pathlib import Path
from typing import Dict, List

# Resolve the directory containing the model weights (relative to this file)
_WEIGHTS_ROOT = Path(__file__).parent / "fin_news_model_weights"
_MODEL_DIR = (
    _WEIGHTS_ROOT / "fin_news_model"
    if (_WEIGHTS_ROOT / "fin_news_model" / "config.json").exists()
    else _WEIGHTS_ROOT
)

# Load tokenizer and model lazily – this ensures the heavy objects are created
# only once per process.
_tokenizer = None
_model = None


def _is_lightweight_mode() -> bool:
    return os.getenv("LIGHTWEIGHT_PRODUCTION", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def _load_model():
    global _tokenizer, _model
    if _is_lightweight_mode():
        raise RuntimeError("fin_news_model is disabled in LIGHTWEIGHT_PRODUCTION mode.")
    if _tokenizer is None or _model is None:
        if not _MODEL_DIR.exists():
            raise FileNotFoundError(f"Fin‑news model directory not found: {_MODEL_DIR}")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(_MODEL_DIR)
        _model = AutoModelForSequenceClassification.from_pretrained(
            _MODEL_DIR,
            dtype=torch.float32,
        )
        _model.eval()
    return _tokenizer, _model


def predict_sentiment(text: str) -> Dict[str, object]:
    """Return sentiment prediction for a single piece of text.

    The returned dictionary contains:
        - ``label``: ``bearish``, ``neutral`` or ``bullish``
        - ``confidence``: probability of the predicted label (0‑1 float)
        - ``scores``: raw class probabilities for all three classes
    """
    import torch

    tokenizer, model = _load_model()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits.squeeze().cpu()
    probs = torch.softmax(logits, dim=0).tolist()
    label_idx = int(torch.argmax(logits).item())
    label_map = {0: "bearish", 1: "neutral", 2: "bullish"}
    return {
        "label": label_map[label_idx],
        "confidence": probs[label_idx],
        "scores": {label_map[i]: prob for i, prob in enumerate(probs)},
    }


def batch_predict(texts: List[str]) -> List[Dict[str, object]]:
    """Predict sentiment for a list of texts efficiently (batched)."""
    if not texts:
        return []
    import torch

    tokenizer, model = _load_model()
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits.cpu()
    probs = torch.softmax(logits, dim=1).tolist()
    results = []
    label_map = {0: "bearish", 1: "neutral", 2: "bullish"}
    for prob_row in probs:
        label_idx = int(max(range(len(prob_row)), key=prob_row.__getitem__))
        results.append({
            "label": label_map[label_idx],
            "confidence": prob_row[label_idx],
            "scores": {label_map[i]: prob for i, prob in enumerate(prob_row)},
        })
    return results
