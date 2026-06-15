"""
utils.py
--------
Utility/helper functions used across the project:
- Dataset download from Kaggle
- PyTorch Dataset class for tokenized text
- Checkpoint saving/loading helpers
- Plotting helpers for EDA and evaluation
"""

import os
import pickle
import zipfile

import torch
from torch.utils.data import Dataset


class FakeNewsDataset(Dataset):
    """
    PyTorch Dataset wrapping tokenized text data for BERT.
    """

    def __init__(self, texts, labels, tokenizer, max_len: int = 128):
        """
        Args:
            texts (list or pd.Series): List of input text samples.
            labels (list or pd.Series): Corresponding integer labels.
            tokenizer: HuggingFace tokenizer instance.
            max_len (int): Maximum sequence length for padding/truncation.
        """
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "label": torch.tensor(label, dtype=torch.long),
        }


def download_kaggle_dataset(dataset_slug: str, download_path: str) -> bool:
    """
    Download a dataset from Kaggle using the Kaggle API.

    Requires a valid kaggle.json credentials file to be configured
    (placed in ~/.kaggle/kaggle.json or KAGGLE_USERNAME / KAGGLE_KEY
    environment variables set).

    Args:
        dataset_slug (str): Kaggle dataset identifier,
            e.g. "clmentbisaillon/fake-and-real-news-dataset".
        download_path (str): Directory to download and extract files into.

    Returns:
        bool: True if download succeeded, False otherwise.
    """
    try:
        os.makedirs(download_path, exist_ok=True)

        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(dataset_slug, path=download_path, unzip=True)

        return True

    except Exception as e:
        print(f"[WARNING] Kaggle download failed: {e}")
        print(
            "Please manually download the dataset from Kaggle and place "
            "'Fake.csv' and 'True.csv' (or 'dataset.csv') inside the data/ folder."
        )
        return False


def save_pickle(obj, path: str) -> None:
    """
    Save a Python object to disk using pickle.

    Args:
        obj: Object to serialize.
        path (str): Destination file path.
    """
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(obj, f)
    except Exception as e:
        raise RuntimeError(f"Error saving pickle file at {path}: {e}")


def load_pickle(path: str):
    """
    Load a Python object from a pickle file.

    Args:
        path (str): Path to the pickle file.

    Returns:
        The deserialized object, or None if the file does not exist.
    """
    try:
        if not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        raise RuntimeError(f"Error loading pickle file at {path}: {e}")


def save_model_checkpoint(model: torch.nn.Module, path: str) -> None:
    """
    Save a PyTorch model's state_dict to disk.

    Args:
        model (torch.nn.Module): Trained model instance.
        path (str): Destination path (e.g. 'artifacts/model.pth').
    """
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(model.state_dict(), path)
    except Exception as e:
        raise RuntimeError(f"Error saving model checkpoint at {path}: {e}")


def load_model_checkpoint(model: torch.nn.Module, path: str, device: str = "cpu"):
    """
    Load a PyTorch model's state_dict from disk into the given model.

    Args:
        model (torch.nn.Module): Model instance with matching architecture.
        path (str): Path to the saved .pth file.
        device (str): Device to map the loaded weights to.

    Returns:
        torch.nn.Module: Model with loaded weights, or the original
        (untrained) model if the checkpoint file is not found.
    """
    try:
        if not os.path.exists(path):
            print(f"[WARNING] Model checkpoint not found at {path}.")
            return model

        state_dict = torch.load(path, map_location=device)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        return model

    except Exception as e:
        raise RuntimeError(f"Error loading model checkpoint from {path}: {e}")
