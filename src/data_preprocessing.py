"""
data_preprocessing.py
----------------------
Handles dataset loading, cleaning, and preprocessing for the
Fake News Detection BERT project.
"""

import os
import re
import string
import pandas as pd


def clean_text(text: str) -> str:
    """
    Clean raw text by lowercasing, removing URLs, HTML tags,
    punctuation, numbers, and extra whitespace.

    Args:
        text (str): Raw input text.

    Returns:
        str: Cleaned text.
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)   # URLs
    text = re.sub(r"<.*?>", " ", text)                   # HTML tags
    text = re.sub(r"\[.*?\]", " ", text)                 # bracketed text
    text = re.sub(r"\d+", " ", text)                     # numbers
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()             # extra whitespace

    return text


def load_dataset(data_dir: str) -> pd.DataFrame:
    """
    Load and combine the Fake and True news CSV files from the
    Kaggle Fake News dataset, or load a pre-merged dataset.csv if present.

    Expects either:
        - data_dir/dataset.csv  (columns: text, label)
        - data_dir/Fake.csv and data_dir/True.csv (Kaggle raw format)

    Args:
        data_dir (str): Path to the data directory.

    Returns:
        pd.DataFrame: Combined dataframe with 'text' and 'label' columns.
    """
    merged_path = os.path.join(data_dir, "dataset.csv")
    fake_path = os.path.join(data_dir, "Fake.csv")
    true_path = os.path.join(data_dir, "True.csv")

    try:
        if os.path.exists(merged_path):
            df = pd.read_csv(merged_path)
            if "text" not in df.columns or "label" not in df.columns:
                raise ValueError(
                    "dataset.csv must contain 'text' and 'label' columns."
                )
            return df

        if os.path.exists(fake_path) and os.path.exists(true_path):
            fake_df = pd.read_csv(fake_path)
            true_df = pd.read_csv(true_path)

            fake_df["label"] = 0  # 0 = FAKE
            true_df["label"] = 1  # 1 = REAL

            # Combine title + text if both exist
            for df_ in (fake_df, true_df):
                if "title" in df_.columns and "text" in df_.columns:
                    df_["text"] = (
                        df_["title"].fillna("") + " " + df_["text"].fillna("")
                    )
                elif "title" in df_.columns and "text" not in df_.columns:
                    df_["text"] = df_["title"].fillna("")

            combined = pd.concat(
                [fake_df[["text", "label"]], true_df[["text", "label"]]],
                axis=0,
                ignore_index=True,
            )

            # Save merged dataset for future runs
            combined.to_csv(merged_path, index=False)
            return combined

        raise FileNotFoundError(
            "No dataset found. Place 'dataset.csv' (with 'text' and 'label' "
            "columns) or 'Fake.csv' and 'True.csv' inside the data/ folder."
        )

    except Exception as e:
        raise RuntimeError(f"Error loading dataset: {e}")


def preprocess_dataframe(df: pd.DataFrame, sample_size: int = None) -> pd.DataFrame:
    """
    Apply text cleaning, drop nulls/duplicates, and optionally sample
    the dataframe to keep training fast.

    Args:
        df (pd.DataFrame): Raw dataframe with 'text' and 'label' columns.
        sample_size (int, optional): Number of rows to sample (balanced).

    Returns:
        pd.DataFrame: Cleaned and preprocessed dataframe.
    """
    try:
        df = df.copy()
        df = df.dropna(subset=["text", "label"])
        df = df.drop_duplicates(subset=["text"])
        df["text"] = df["text"].apply(clean_text)
        df = df[df["text"].str.strip().str.len() > 0]
        df["label"] = df["label"].astype(int)

        if sample_size is not None and sample_size > 0:
            n_per_class = sample_size // df["label"].nunique()
            sampled_parts = []
            for _, group in df.groupby("label"):
                sampled_parts.append(group.sample(min(len(group), n_per_class), random_state=42))
            df = pd.concat(sampled_parts, axis=0, ignore_index=True)

        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        return df

    except Exception as e:
        raise RuntimeError(f"Error during preprocessing: {e}")


def get_dataset_stats(df: pd.DataFrame) -> dict:
    """
    Compute basic statistics about the dataset for EDA purposes.

    Args:
        df (pd.DataFrame): Preprocessed dataframe.

    Returns:
        dict: Dictionary of summary statistics.
    """
    try:
        stats = {
            "total_samples": len(df),
            "fake_count": int((df["label"] == 0).sum()),
            "real_count": int((df["label"] == 1).sum()),
            "avg_text_length": float(df["text"].apply(lambda x: len(x.split())).mean()),
            "max_text_length": int(df["text"].apply(lambda x: len(x.split())).max()),
            "min_text_length": int(df["text"].apply(lambda x: len(x.split())).min()),
        }
        return stats
    except Exception as e:
        raise RuntimeError(f"Error computing dataset stats: {e}")
