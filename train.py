"""
train.py
--------
End-to-end training script for the BERT-based Fake News Detector.

Steps:
1. Download (if needed) and load the Kaggle Fake News dataset.
2. Clean and preprocess the text data.
3. Tokenize using the BERT tokenizer.
4. Train a BERTFakeNewsClassifier model with PyTorch.
5. Evaluate the model on a held-out test set.
6. Save the trained model, tokenizer, and label encoder to artifacts/.

Run:
    python train.py
"""

import os
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from transformers import BertTokenizer

# ---------------------------------------------------------------------
# Path setup (relative paths only - works locally, on Streamlit Cloud, GitHub)
# ---------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from src.data_preprocessing import load_dataset, preprocess_dataframe, get_dataset_stats
from src.model import BERTFakeNewsClassifier
from src.utils import (
    FakeNewsDataset,
    download_kaggle_dataset,
    save_pickle,
    save_model_checkpoint,
)

DATA_DIR = os.path.join(BASE_DIR, "data")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(ARTIFACTS_DIR, exist_ok=True)


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return the best available torch device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_one_epoch(model, data_loader, optimizer, criterion, device):
    """
    Train the model for a single epoch.

    Returns:
        tuple: (average loss, accuracy) for the epoch.
    """
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for batch in data_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = criterion(logits, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.detach().cpu().numpy())

    avg_loss = total_loss / max(len(data_loader), 1)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc


@torch.no_grad()
def evaluate(model, data_loader, criterion, device):
    """
    Evaluate the model on a validation/test set.

    Returns:
        dict: Dictionary containing loss and classification metrics.
    """
    model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []

    for batch in data_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = criterion(logits, labels)
        total_loss += loss.item()

        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / max(len(data_loader), 1)
    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds).tolist()
    report = classification_report(all_labels, all_preds, output_dict=True, zero_division=0)

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": cm,
        "classification_report": report,
    }


def main(args):
    print("=" * 60)
    print("FAKE NEWS DETECTION - BERT TRAINING PIPELINE")
    print("=" * 60)

    set_seed(42)
    device = get_device()
    print(f"[INFO] Using device: {device}")

    # -----------------------------------------------------------------
    # 1. Load / Download Dataset
    # -----------------------------------------------------------------
    merged_path = os.path.join(DATA_DIR, "dataset.csv")
    fake_path = os.path.join(DATA_DIR, "Fake.csv")
    true_path = os.path.join(DATA_DIR, "True.csv")

    if not (os.path.exists(merged_path) or (os.path.exists(fake_path) and os.path.exists(true_path))):
        print("[INFO] Dataset not found locally. Attempting Kaggle download...")
        download_kaggle_dataset(
            dataset_slug="clmentbisaillon/fake-and-real-news-dataset",
            download_path=DATA_DIR,
        )

    try:
        df = load_dataset(DATA_DIR)
    except Exception as e:
        print(f"[ERROR] {e}")
        print(
            "[INFO] Creating a small synthetic sample dataset so the "
            "pipeline can still run end-to-end for demonstration."
        )
        df = pd.DataFrame({
            "text": [
                "Scientists confirm water boils at 100 degrees celsius at sea level",
                "Aliens land in New York and take over the government overnight",
                "The central bank raised interest rates by 0.25 percent today",
                "Man claims eating chocolate cures all diseases instantly forever",
                "Local government announces new public transport schedule for the city",
                "Celebrity secretly replaced by robot clone says anonymous insider",
                "Stock markets close higher after positive earnings reports",
                "Drinking bleach cures coronavirus according to fake viral post",
            ] * 20,
            "label": [1, 0, 1, 0, 1, 0, 1, 0] * 20,
        })
        df.to_csv(merged_path, index=False)

    print(f"[INFO] Raw dataset shape: {df.shape}")

    # -----------------------------------------------------------------
    # 2. Preprocess
    # -----------------------------------------------------------------
    df = preprocess_dataframe(df, sample_size=args.sample_size)
    print(f"[INFO] Preprocessed dataset shape: {df.shape}")

    stats = get_dataset_stats(df)
    print(f"[INFO] Dataset stats: {json.dumps(stats, indent=2)}")
    save_pickle(stats, os.path.join(ARTIFACTS_DIR, "dataset_stats.pkl"))

    # -----------------------------------------------------------------
    # 3. Label Encoding
    # -----------------------------------------------------------------
    label_encoder = LabelEncoder()
    df["label"] = label_encoder.fit_transform(df["label"])
    save_pickle(label_encoder, os.path.join(ARTIFACTS_DIR, "label_encoder.pkl"))

    # -----------------------------------------------------------------
    # 4. Train/Val/Test Split
    # -----------------------------------------------------------------
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label"]
    )
    train_df, val_df = train_test_split(
        train_df, test_size=0.1, random_state=42, stratify=train_df["label"]
    )

    print(f"[INFO] Train size: {len(train_df)} | Val size: {len(val_df)} | Test size: {len(test_df)}")

    # -----------------------------------------------------------------
    # 5. Tokenizer
    # -----------------------------------------------------------------
    print(f"[INFO] Loading tokenizer: {args.bert_model}")
    tokenizer = BertTokenizer.from_pretrained(args.bert_model)
    save_pickle(tokenizer, os.path.join(ARTIFACTS_DIR, "tokenizer.pkl"))

    train_dataset = FakeNewsDataset(train_df["text"], train_df["label"], tokenizer, max_len=args.max_len)
    val_dataset = FakeNewsDataset(val_df["text"], val_df["label"], tokenizer, max_len=args.max_len)
    test_dataset = FakeNewsDataset(test_df["text"], test_df["label"], tokenizer, max_len=args.max_len)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # -----------------------------------------------------------------
    # 6. Model, Loss, Optimizer
    # -----------------------------------------------------------------
    print(f"[INFO] Initializing model: {args.bert_model}")
    model = BERTFakeNewsClassifier(bert_model_name=args.bert_model, num_classes=2)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # -----------------------------------------------------------------
    # 7. Training Loop
    # -----------------------------------------------------------------
    best_val_f1 = 0.0
    history = []

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - start_time

        print(
            f"[Epoch {epoch}/{args.epochs}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Val F1: {val_metrics['f1_score']:.4f} | Time: {elapsed:.1f}s"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["accuracy"],
            "val_f1": val_metrics["f1_score"],
        })

        if val_metrics["f1_score"] >= best_val_f1:
            best_val_f1 = val_metrics["f1_score"]
            save_model_checkpoint(model, os.path.join(ARTIFACTS_DIR, "model.pth"))
            print(f"[INFO] New best model saved (Val F1: {best_val_f1:.4f})")

    save_pickle(history, os.path.join(ARTIFACTS_DIR, "training_history.pkl"))

    # -----------------------------------------------------------------
    # 8. Final Evaluation on Test Set (using best saved model)
    # -----------------------------------------------------------------
    print("[INFO] Loading best model for final test evaluation...")
    best_model = BERTFakeNewsClassifier(bert_model_name=args.bert_model, num_classes=2)
    state_dict = torch.load(os.path.join(ARTIFACTS_DIR, "model.pth"), map_location=device)
    best_model.load_state_dict(state_dict)
    best_model.to(device)

    test_metrics = evaluate(best_model, test_loader, criterion, device)
    print("=" * 60)
    print("FINAL TEST METRICS")
    print("=" * 60)
    print(f"Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall:    {test_metrics['recall']:.4f}")
    print(f"F1 Score:  {test_metrics['f1_score']:.4f}")
    print(f"Confusion Matrix: {test_metrics['confusion_matrix']}")

    save_pickle(test_metrics, os.path.join(ARTIFACTS_DIR, "test_metrics.pkl"))

    print("=" * 60)
    print("[SUCCESS] Training pipeline complete. Artifacts saved to 'artifacts/'.")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train BERT Fake News Classifier")
    parser.add_argument("--bert_model", type=str, default="bert-base-uncased")
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument(
        "--sample_size", type=int, default=2000,
        help="Total number of samples to use (balanced across classes). "
             "Set to 0 to use the full dataset.",
    )
    args = parser.parse_args()

    main(args)
