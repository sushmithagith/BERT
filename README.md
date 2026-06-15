# 📰 Fake News Detector — BERT + PyTorch + Streamlit

An end-to-end **Fake News Detection** system built with a fine-tuned
**BERT (`bert-base-uncased`)** model, **PyTorch**, and a beautiful
**Streamlit** UI featuring real-time predictions, confidence scores,
EDA, and full model evaluation.

---

## 🚀 Features

- 🔍 **Real-time Fake/Real news classification** with confidence scores
- 📊 **EDA dashboard** — class distribution, text length histograms, samples
- 📈 **Model evaluation** — accuracy, precision, recall, F1, confusion matrix, training history
- 🎨 **Custom Streamlit UI** — gradient backgrounds, cards, metrics, sidebar nav, footer
- 🧠 **PyTorch + HuggingFace Transformers** BERT classifier
- ⚙️ **Production-ready** structure with relative paths (works locally, on GitHub, and Streamlit Cloud)

---

## 📁 Project Structure

```
FakeNewsDetector-BERT/
│
├── app.py                     # Streamlit web app
├── train.py                   # Training pipeline
├── predict.py                 # Inference script
├── requirements.txt
├── README.md
├── .gitignore
│
├── artifacts/                  # Saved model & preprocessing objects
│   ├── model.pth
│   ├── tokenizer.pkl
│   └── label_encoder.pkl
│
├── src/
│   ├── data_preprocessing.py   # Cleaning & dataset loading
│   ├── model.py                # BERT classifier architecture
│   └── utils.py                # Dataset class, checkpoint helpers
│
├── notebooks/
│   └── experimentation.ipynb
│
├── assets/
│   ├── logo.png
│   └── background.png
│
└── data/
    └── dataset.csv             # Kaggle Fake News dataset (or Fake.csv/True.csv)
```

---

## 📦 Dataset

This project uses the **Kaggle Fake and Real News Dataset**:
👉 https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

The dataset contains two CSV files:
- `Fake.csv` — fake news articles
- `True.csv` — real news articles

### Option 1 — Automatic download (Kaggle API)

1. Create a Kaggle account and generate an API token (`kaggle.json`) from
   **Account → Create New API Token**.
2. Place `kaggle.json` in `~/.kaggle/kaggle.json` (Linux/Mac) or
   `C:\Users\<you>\.kaggle\kaggle.json` (Windows), **or** set environment
   variables `KAGGLE_USERNAME` and `KAGGLE_KEY`.
3. Run `python train.py` — it will auto-download and extract the dataset
   into `data/`.

### Option 2 — Manual download

1. Download `Fake.csv` and `True.csv` from the Kaggle link above.
2. Place both files inside the `data/` folder.
3. Run `python train.py`.

If no dataset is found, `train.py` automatically falls back to a small
synthetic sample dataset so the pipeline can still run end-to-end for
demonstration purposes.

---

## 🛠️ Local Setup

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd FakeNewsDetector-BERT

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate     # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the model (downloads dataset if Kaggle API is configured)
python train.py

# 5. Run the Streamlit app
streamlit run app.py
```

The app will be available at `http://localhost:8501`.

---

## 🧠 Training Options

`train.py` supports command-line arguments:

```bash
python train.py --epochs 3 --batch_size 16 --max_len 128 --lr 2e-5 --sample_size 4000
```

| Argument        | Default              | Description                                  |
|-----------------|----------------------|-----------------------------------------------|
| `--bert_model`  | `bert-base-uncased`  | HuggingFace model name                        |
| `--max_len`     | `128`                | Max token sequence length                     |
| `--batch_size`  | `8`                  | Training batch size                           |
| `--epochs`      | `2`                  | Number of training epochs                     |
| `--lr`          | `2e-5`               | Learning rate                                 |
| `--sample_size` | `2000`               | Balanced sample size (0 = use full dataset)   |

Training saves the following to `artifacts/`:
- `model.pth` — best model state_dict (by validation F1)
- `tokenizer.pkl` — BERT tokenizer
- `label_encoder.pkl` — sklearn LabelEncoder
- `dataset_stats.pkl`, `training_history.pkl`, `test_metrics.pkl`

---

## ☁️ Deploying to Streamlit Community Cloud

1. Push this project to a **public GitHub repository**.
2. Go to [share.streamlit.io](https://share.streamlit.io) and create a new app.
3. Select your repo, branch, and set the main file path to `app.py`.
4. Streamlit Cloud will install dependencies from `requirements.txt` automatically.

### Important notes for cloud deployment

- **Model size**: `bert-base-uncased` and the trained `model.pth` (~400MB)
  can be large. If GitHub rejects large files, consider:
  - Using [Git LFS](https://git-lfs.com/) for `artifacts/model.pth`, or
  - Hosting the model file externally (e.g., HuggingFace Hub, S3) and
    downloading it at startup inside `predict.py`.
- **CPU-only inference**: Streamlit Cloud runs on CPU. The app automatically
  detects this (`torch.cuda.is_available()`) and falls back to CPU — no
  changes needed.
- **First load time**: The first prediction may take longer as BERT weights
  and tokenizer are loaded into memory and cached via `st.cache_resource`.
- **Missing artifacts**: If `artifacts/model.pth` is missing, the app still
  runs (using untrained BERT weights with a clear warning) instead of crashing.

---

## 🔬 Inference via Script

```bash
python predict.py "Breaking: Scientists discover a new planet capable of supporting life"
```

Output:
```
============================================================
Input Text: Breaking: Scientists discover a new planet capable of supporting life
Prediction: REAL
Confidence: 87.42%
Probabilities: {'FAKE': 12.58, 'REAL': 87.42}
============================================================
```

---

## 📊 Model Architecture

```
Input Text
   │
   ▼
BERT Tokenizer (WordPiece, max_len=128)
   │
   ▼
bert-base-uncased (pretrained encoder)
   │
   ▼
Pooler Output (768-d)
   │
   ▼
Dropout (p=0.3)
   │
   ▼
Linear(768 → 2)
   │
   ▼
Softmax → [FAKE probability, REAL probability]
```

---

## 🧪 Tech Stack

- **PyTorch** — model training & inference
- **HuggingFace Transformers** — `bert-base-uncased` model & tokenizer
- **scikit-learn** — train/test split, label encoding, evaluation metrics
- **Streamlit** — interactive web UI
- **Plotly** — interactive charts (EDA & evaluation)
- **Pandas / NumPy** — data manipulation

---

## ⚠️ Disclaimer

This project is for **educational and research purposes only**. The model's
predictions should not be used as the sole basis for determining the
veracity of news content.
