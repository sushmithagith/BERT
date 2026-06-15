"""
app.py
------
Streamlit web application for the BERT-based Fake News Detector.

Pages:
- Home: Overview and project introduction
- Predict: Enter news text and get a FAKE/REAL prediction with confidence
- EDA: Exploratory data analysis on the dataset
- Model Evaluation: Display saved evaluation metrics
- About: Project information

Run:
    streamlit run app.py
"""

import os
import sys

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------------------------
# Path setup (relative paths only)
# ---------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from src.data_preprocessing import load_dataset, preprocess_dataframe, get_dataset_stats
from src.utils import load_pickle

ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
DATA_DIR = os.path.join(BASE_DIR, "data")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

MODEL_PATH = os.path.join(ARTIFACTS_DIR, "model.pth")
TOKENIZER_PATH = os.path.join(ARTIFACTS_DIR, "tokenizer.pkl")
LABEL_ENCODER_PATH = os.path.join(ARTIFACTS_DIR, "label_encoder.pkl")

# ---------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Fake News Detector | BERT",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------
# Custom CSS - Gradient background, cards, footer, responsive layout
# ---------------------------------------------------------------------
CUSTOM_CSS = """
<style>
/* Main app gradient background */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    color: #f5f5f5;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e1e2f 0%, #2b2b45 100%);
    border-right: 1px solid rgba(255,255,255,0.08);
}

section[data-testid="stSidebar"] * {
    color: #f5f5f5 !important;
}

/* Headings */
h1, h2, h3, h4 {
    color: #ffffff !important;
    font-weight: 700 !important;
}

/* Card style */
.custom-card {
    background: rgba(255, 255, 255, 0.06);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    border: 1px solid rgba(255, 255, 255, 0.1);
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.25);
    backdrop-filter: blur(6px);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.custom-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.35);
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.06);
    border-radius: 14px;
    padding: 1rem;
    border: 1px solid rgba(255, 255, 255, 0.08);
}

div[data-testid="stMetric"] label {
    color: #c9c9e8 !important;
}

/* Prediction result boxes */
.result-real {
    background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
    padding: 1.5rem;
    border-radius: 16px;
    text-align: center;
    color: #06281f;
    font-weight: 800;
    font-size: 1.6rem;
    box-shadow: 0 8px 32px rgba(56, 239, 125, 0.3);
}

.result-fake {
    background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
    padding: 1.5rem;
    border-radius: 16px;
    text-align: center;
    color: #2b0707;
    font-weight: 800;
    font-size: 1.6rem;
    box-shadow: 0 8px 32px rgba(235, 51, 73, 0.3);
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 1.5rem;
    font-weight: 600;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    transform: scale(1.03);
    box-shadow: 0 6px 20px rgba(118, 75, 162, 0.4);
    color: white;
}

/* Text area */
textarea {
    background-color: rgba(255,255,255,0.07) !important;
    color: #f5f5f5 !important;
    border-radius: 10px !important;
}

/* Footer */
.footer {
    text-align: center;
    padding: 1.5rem 0;
    margin-top: 2rem;
    border-top: 1px solid rgba(255,255,255,0.1);
    color: #b0b0d0;
    font-size: 0.9rem;
}

/* Hero header */
.hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #f6d365 0%, #fda085 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0;
}

.hero-subtitle {
    color: #c9c9e8;
    font-size: 1.1rem;
    margin-top: 0.3rem;
}

/* Badge */
.badge {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    background: rgba(255,255,255,0.1);
    color: #f5f5f5;
    font-size: 0.8rem;
    margin-right: 0.4rem;
    border: 1px solid rgba(255,255,255,0.15);
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------
# Helper / Caching Functions
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_artifacts_status():
    """Check which artifacts are available."""
    return {
        "model": os.path.exists(MODEL_PATH),
        "tokenizer": os.path.exists(TOKENIZER_PATH),
        "label_encoder": os.path.exists(LABEL_ENCODER_PATH),
    }


@st.cache_data(show_spinner=False)
def load_eda_data():
    """Load and preprocess the dataset for EDA, with error handling."""
    try:
        df = load_dataset(DATA_DIR)
        df = preprocess_dataframe(df, sample_size=2000)
        stats = get_dataset_stats(df)
        return df, stats, None
    except Exception as e:
        return None, None, str(e)


@st.cache_data(show_spinner=False)
def load_test_metrics():
    """Load saved test evaluation metrics if available."""
    try:
        metrics = load_pickle(os.path.join(ARTIFACTS_DIR, "test_metrics.pkl"))
        return metrics
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_training_history():
    """Load saved training history if available."""
    try:
        history = load_pickle(os.path.join(ARTIFACTS_DIR, "training_history.pkl"))
        return history
    except Exception:
        return None


@st.cache_resource(show_spinner=True)
def get_prediction_fn():
    """Lazily import the predict module (which loads heavy ML artifacts)."""
    try:
        from predict import predict_news
        return predict_news
    except Exception as e:
        st.session_state["predict_import_error"] = str(e)
        return None


# ---------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------
with st.sidebar:
    logo_path = os.path.join(ASSETS_DIR, "logo.png")
    if os.path.exists(logo_path):
        st.image(logo_path, use_container_width=True)
    else:
        st.markdown("## 📰 FakeNews AI")

    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["🏠 Home", "🔍 Predict", "📊 EDA", "📈 Model Evaluation", "ℹ️ About"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    status = get_artifacts_status()
    st.markdown("**Artifact Status**")
    st.markdown(f"{'✅' if status['model'] else '⚠️'} Model")
    st.markdown(f"{'✅' if status['tokenizer'] else '⚠️'} Tokenizer")
    st.markdown(f"{'✅' if status['label_encoder'] else '⚠️'} Label Encoder")

    if not all(status.values()):
        st.warning("Some artifacts are missing. Run `python train.py` to generate them.")


# ---------------------------------------------------------------------
# PAGE: HOME
# ---------------------------------------------------------------------
if page == "🏠 Home":
    st.markdown('<p class="hero-title">📰 Fake News Detector</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">Powered by BERT (bert-base-uncased) + PyTorch + Streamlit</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<span class="badge">PyTorch</span>'
        '<span class="badge">HuggingFace Transformers</span>'
        '<span class="badge">BERT</span>'
        '<span class="badge">Streamlit</span>'
        '<span class="badge">scikit-learn</span>',
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div class="custom-card">
                <h3>🔍 Real-Time Detection</h3>
                <p>Paste any news headline or article and get an instant
                FAKE / REAL classification using a fine-tuned BERT model.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="custom-card">
                <h3>📊 Confidence Scores</h3>
                <p>Every prediction comes with a probability breakdown so you
                can gauge how confident the model is in its decision.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            """
            <div class="custom-card">
                <h3>📈 Transparent Evaluation</h3>
                <p>Explore dataset statistics, training history, and full
                evaluation metrics including precision, recall, and F1.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### How it works")
    st.markdown(
        """
        <div class="custom-card">
        <ol>
            <li><b>Data Cleaning:</b> Raw news text is lowercased, stripped of URLs/HTML/punctuation.</li>
            <li><b>Tokenization:</b> Cleaned text is tokenized using the BERT WordPiece tokenizer.</li>
            <li><b>Model:</b> A fine-tuned <code>bert-base-uncased</code> encoder + linear classification head predicts FAKE vs REAL.</li>
            <li><b>Output:</b> The app returns the predicted label along with a confidence score.</li>
        </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------
# PAGE: PREDICT
# ---------------------------------------------------------------------
elif page == "🔍 Predict":
    st.markdown('<p class="hero-title">🔍 Fake News Prediction</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">Enter a news headline or article body below.</p>',
        unsafe_allow_html=True,
    )

    status = get_artifacts_status()
    if not status["model"]:
        st.error(
            "⚠️ Trained model artifact (`artifacts/model.pth`) not found. "
            "Please run `python train.py` first to train and save the model."
        )

    sample_texts = {
        "Select a sample...": "",
        "Sample - Likely Real": (
            "The Federal Reserve announced on Wednesday that it would raise "
            "interest rates by a quarter percentage point, citing concerns "
            "over inflation and a tightening labor market."
        ),
        "Sample - Likely Fake": (
            "Secret government documents reveal that the moon landing was "
            "filmed in a Hollywood studio and NASA has been hiding the truth "
            "for over fifty years, according to anonymous whistleblowers."
        ),
    }

    selected_sample = st.selectbox("Quick samples", list(sample_texts.keys()))

    user_input = st.text_area(
        "News Text",
        value=sample_texts.get(selected_sample, ""),
        height=180,
        placeholder="Paste a news article or headline here...",
    )

    col_btn, _ = st.columns([1, 4])
    with col_btn:
        predict_clicked = st.button("🚀 Analyze", use_container_width=True)

    if predict_clicked:
        if not user_input or not user_input.strip():
            st.warning("Please enter some text to analyze.")
        else:
            with st.spinner("Analyzing text with BERT..."):
                try:
                    predict_news = get_prediction_fn()
                    if predict_news is None:
                        raise RuntimeError(
                            st.session_state.get(
                                "predict_import_error",
                                "Prediction module failed to load.",
                            )
                        )
                    result = predict_news(user_input)
                except Exception as e:
                    result = {"label": "ERROR", "error": str(e),
                              "confidence": 0.0,
                              "probabilities": {"FAKE": 0.0, "REAL": 0.0}}

            if result.get("label") == "ERROR":
                st.error(f"❌ Prediction failed: {result.get('error', 'Unknown error')}")
            else:
                label = result["label"]
                confidence = result["confidence"]
                probs = result["probabilities"]

                st.markdown("<br>", unsafe_allow_html=True)

                if label == "REAL":
                    st.markdown(
                        f'<div class="result-real">✅ Prediction: REAL NEWS<br>'
                        f'Confidence: {confidence}%</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="result-fake">🚨 Prediction: FAKE NEWS<br>'
                        f'Confidence: {confidence}%</div>',
                        unsafe_allow_html=True,
                    )

                st.markdown("<br>", unsafe_allow_html=True)

                # Probability bar chart
                prob_df = pd.DataFrame({
                    "Class": ["FAKE", "REAL"],
                    "Probability": [probs["FAKE"], probs["REAL"]],
                })
                fig = px.bar(
                    prob_df, x="Class", y="Probability", color="Class",
                    color_discrete_map={"FAKE": "#eb3349", "REAL": "#38ef7d"},
                    text="Probability", range_y=[0, 100],
                    title="Prediction Probability Breakdown",
                )
                fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
                fig.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#f5f5f5",
                    showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)

                col1, col2 = st.columns(2)
                with col1:
                    st.metric("FAKE Probability", f"{probs['FAKE']}%")
                with col2:
                    st.metric("REAL Probability", f"{probs['REAL']}%")


# ---------------------------------------------------------------------
# PAGE: EDA
# ---------------------------------------------------------------------
elif page == "📊 EDA":
    st.markdown('<p class="hero-title">📊 Exploratory Data Analysis</p>', unsafe_allow_html=True)

    df, stats, error = load_eda_data()

    if error:
        st.error(f"⚠️ Could not load dataset: {error}")
        st.info(
            "Place the Kaggle Fake News dataset files (`Fake.csv` and `True.csv`, "
            "or a merged `dataset.csv` with `text` and `label` columns) inside the "
            "`data/` directory, or run `python train.py` to auto-download."
        )
    else:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Samples", f"{stats['total_samples']:,}")
        with col2:
            st.metric("Fake News", f"{stats['fake_count']:,}")
        with col3:
            st.metric("Real News", f"{stats['real_count']:,}")
        with col4:
            st.metric("Avg. Word Count", f"{stats['avg_text_length']:.1f}")

        st.markdown("<br>", unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            class_counts = pd.DataFrame({
                "Label": ["FAKE", "REAL"],
                "Count": [stats["fake_count"], stats["real_count"]],
            })
            fig_pie = px.pie(
                class_counts, names="Label", values="Count",
                color="Label",
                color_discrete_map={"FAKE": "#eb3349", "REAL": "#38ef7d"},
                title="Class Distribution",
                hole=0.4,
            )
            fig_pie.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#f5f5f5",
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col2:
            df_plot = df.copy()
            df_plot["word_count"] = df_plot["text"].apply(lambda x: len(x.split()))
            df_plot["Label"] = df_plot["label"].map({0: "FAKE", 1: "REAL"})

            fig_hist = px.histogram(
                df_plot, x="word_count", color="Label",
                color_discrete_map={"FAKE": "#eb3349", "REAL": "#38ef7d"},
                nbins=40, title="Text Length Distribution (words)",
                opacity=0.75, barmode="overlay",
            )
            fig_hist.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#f5f5f5",
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        st.markdown("### Sample Data")
        sample_df = df[["text", "label"]].head(10).copy()
        sample_df["label"] = sample_df["label"].map({0: "FAKE", 1: "REAL"})
        st.dataframe(sample_df, use_container_width=True)


# ---------------------------------------------------------------------
# PAGE: MODEL EVALUATION
# ---------------------------------------------------------------------
elif page == "📈 Model Evaluation":
    st.markdown('<p class="hero-title">📈 Model Evaluation</p>', unsafe_allow_html=True)

    test_metrics = load_test_metrics()
    history = load_training_history()

    if test_metrics is None:
        st.warning(
            "⚠️ No evaluation metrics found. Please run `python train.py` "
            "to train the model and generate `artifacts/test_metrics.pkl`."
        )
    else:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Accuracy", f"{test_metrics['accuracy'] * 100:.2f}%")
        with col2:
            st.metric("Precision", f"{test_metrics['precision'] * 100:.2f}%")
        with col3:
            st.metric("Recall", f"{test_metrics['recall'] * 100:.2f}%")
        with col4:
            st.metric("F1 Score", f"{test_metrics['f1_score'] * 100:.2f}%")

        st.markdown("<br>", unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            cm = test_metrics["confusion_matrix"]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=["Predicted FAKE", "Predicted REAL"],
                    y=["Actual FAKE", "Actual REAL"],
                    colorscale="Viridis",
                    text=cm,
                    texttemplate="%{text}",
                    showscale=True,
                )
            )
            fig_cm.update_layout(
                title="Confusion Matrix",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#f5f5f5",
            )
            st.plotly_chart(fig_cm, use_container_width=True)

        with col2:
            if history:
                hist_df = pd.DataFrame(history)
                fig_hist = go.Figure()
                fig_hist.add_trace(go.Scatter(
                    x=hist_df["epoch"], y=hist_df["train_acc"],
                    mode="lines+markers", name="Train Accuracy",
                    line=dict(color="#667eea"),
                ))
                fig_hist.add_trace(go.Scatter(
                    x=hist_df["epoch"], y=hist_df["val_acc"],
                    mode="lines+markers", name="Validation Accuracy",
                    line=dict(color="#38ef7d"),
                ))
                fig_hist.update_layout(
                    title="Training History - Accuracy",
                    xaxis_title="Epoch",
                    yaxis_title="Accuracy",
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#f5f5f5",
                )
                st.plotly_chart(fig_hist, use_container_width=True)
            else:
                st.info("No training history found.")

        st.markdown("### Classification Report")
        report_df = pd.DataFrame(test_metrics["classification_report"]).transpose()
        st.dataframe(report_df, use_container_width=True)


# ---------------------------------------------------------------------
# PAGE: ABOUT
# ---------------------------------------------------------------------
elif page == "ℹ️ About":
    st.markdown('<p class="hero-title">ℹ️ About This Project</p>', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="custom-card">
        <h3>Fake News Detection using BERT</h3>
        <p>
        This project fine-tunes a pretrained <b>bert-base-uncased</b> transformer
        model from HuggingFace on the Kaggle <i>Fake and Real News Dataset</i> to
        classify news articles as <b>FAKE</b> or <b>REAL</b>.
        </p>
        <ul>
            <li><b>Framework:</b> PyTorch + HuggingFace Transformers</li>
            <li><b>Frontend:</b> Streamlit</li>
            <li><b>Preprocessing:</b> Regex-based cleaning, deduplication, scikit-learn LabelEncoder</li>
            <li><b>Evaluation:</b> Accuracy, Precision, Recall, F1, Confusion Matrix</li>
        </ul>
        <p>
        All artifacts (model weights, tokenizer, label encoder, metrics) are stored
        in the <code>artifacts/</code> directory and loaded using relative paths,
        making the project portable across local machines, GitHub, and Streamlit
        Community Cloud.
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="custom-card">
        <h3>Project Structure</h3>
        <pre>
FakeNewsDetector-BERT/
├── app.py              # Streamlit UI
├── train.py            # Training pipeline
├── predict.py          # Inference logic
├── src/                # Core modules
├── artifacts/          # Saved model, tokenizer, metrics
├── data/               # Dataset files
└── assets/             # UI images
        </pre>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="footer">
        Built with ❤️ using <b>PyTorch</b>, <b>HuggingFace Transformers</b> &amp; <b>Streamlit</b><br>
        © 2026 Fake News Detector Project — For educational purposes only.
    </div>
    """,
    unsafe_allow_html=True,
)
