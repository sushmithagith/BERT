"""
predict.py
----------
Inference script for the BERT-based Fake News Detector.

Loads the trained model, tokenizer, and label encoder from artifacts/
and provides a `predict_news(text)` function for single-text prediction.

Can also be run from the command line:
    python predict.py "Some news article text here"
"""

import os
import sys

import torch
import torch.nn.functional as F

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from src.model import BERTFakeNewsClassifier
from src.utils import load_pickle, load_model_checkpoint
from src.data_preprocessing import clean_text

ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")

MODEL_PATH = os.path.join(ARTIFACTS_DIR, "model.pth")
TOKENIZER_PATH = os.path.join(ARTIFACTS_DIR, "tokenizer.pkl")
LABEL_ENCODER_PATH = os.path.join(ARTIFACTS_DIR, "label_encoder.pkl")

BERT_MODEL_NAME = "bert-base-uncased"
MAX_LEN = 128

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_model = None
_tokenizer = None
_label_encoder = None


def load_artifacts():
    """
    Lazily load and cache the model, tokenizer, and label encoder.

    Returns:
        tuple: (model, tokenizer, label_encoder). Any element may be
        None if the corresponding artifact file is missing.
    """
    global _model, _tokenizer, _label_encoder

    if _tokenizer is None:
        try:
            from transformers import BertTokenizer
            _tokenizer = load_pickle(TOKENIZER_PATH)
            if _tokenizer is None:
                print("[WARNING] tokenizer.pkl not found. Loading default BERT tokenizer.")
                _tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_NAME)
        except Exception as e:
            print(f"[ERROR] Failed to load tokenizer: {e}")
            _tokenizer = None

    if _label_encoder is None:
        try:
            _label_encoder = load_pickle(LABEL_ENCODER_PATH)
        except Exception as e:
            print(f"[ERROR] Failed to load label encoder: {e}")
            _label_encoder = None

    if _model is None:
        try:
            model = BERTFakeNewsClassifier(bert_model_name=BERT_MODEL_NAME, num_classes=2)
            if os.path.exists(MODEL_PATH):
                model = load_model_checkpoint(model, MODEL_PATH, device=str(_device))
                print("[INFO] Trained model weights loaded successfully.")
            else:
                print(
                    "[WARNING] artifacts/model.pth not found. "
                    "Using untrained BERT weights (predictions will be unreliable). "
                    "Please run train.py first."
                )
                model.to(_device)
                model.eval()
            _model = model
        except Exception as e:
            print(f"[ERROR] Failed to load model: {e}")
            _model = None

    return _model, _tokenizer, _label_encoder


@torch.no_grad()
def predict_news(text: str) -> dict:
    """
    Predict whether a given news text is FAKE or REAL.

    Args:
        text (str): Raw news article text or headline.

    Returns:
        dict: {
            "label": "FAKE" | "REAL" | "ERROR",
            "confidence": float (0-100),
            "probabilities": {"FAKE": float, "REAL": float},
            "error": str (only present on error)
        }
    """
    try:
        if not text or not isinstance(text, str) or not text.strip():
            return {
                "label": "ERROR",
                "confidence": 0.0,
                "probabilities": {"FAKE": 0.0, "REAL": 0.0},
                "error": "Input text is empty.",
            }

        model, tokenizer, label_encoder = load_artifacts()

        if model is None or tokenizer is None:
            return {
                "label": "ERROR",
                "confidence": 0.0,
                "probabilities": {"FAKE": 0.0, "REAL": 0.0},
                "error": "Model or tokenizer artifacts are missing. Please run train.py first.",
            }

        cleaned = clean_text(text)
        if not cleaned.strip():
            cleaned = text.lower()

        encoding = tokenizer(
            cleaned,
            add_special_tokens=True,
            max_length=MAX_LEN,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].to(_device)
        attention_mask = encoding["attention_mask"].to(_device)

        model.eval()
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]

        pred_idx = int(probs.argmax())
        confidence = float(probs[pred_idx]) * 100.0

        # Map index -> human-readable label
        # By convention from training: 0 = FAKE, 1 = REAL
        if label_encoder is not None:
            try:
                decoded = label_encoder.inverse_transform([pred_idx])[0]
                label_map = {0: "FAKE", 1: "REAL"}
                label = label_map.get(int(decoded), "FAKE" if pred_idx == 0 else "REAL")
            except Exception:
                label = "FAKE" if pred_idx == 0 else "REAL"
        else:
            label = "FAKE" if pred_idx == 0 else "REAL"

        return {
            "label": label,
            "confidence": round(confidence, 2),
            "probabilities": {
                "FAKE": round(float(probs[0]) * 100.0, 2),
                "REAL": round(float(probs[1]) * 100.0, 2),
            },
        }

    except Exception as e:
        return {
            "label": "ERROR",
            "confidence": 0.0,
            "probabilities": {"FAKE": 0.0, "REAL": 0.0},
            "error": str(e),
        }


if __name__ == "__main__":
    if len(sys.argv) > 1:
        input_text = " ".join(sys.argv[1:])
    else:
        input_text = (
            "Scientists at NASA confirm the discovery of water on Mars "
            "after analyzing soil samples collected by the rover."
        )

    result = predict_news(input_text)
    print("=" * 60)
    print(f"Input Text: {input_text}")
    print(f"Prediction: {result.get('label')}")
    print(f"Confidence: {result.get('confidence')}%")
    print(f"Probabilities: {result.get('probabilities')}")
    if "error" in result:
        print(f"Error: {result['error']}")
    print("=" * 60)
