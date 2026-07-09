from __future__ import annotations

import io

import pandas as pd
import plotly.express as px
import streamlit as st

from prediction import load_metrics, predict_dataframe, predict_one, top_linear_features, train_baseline_if_needed
from utils import ASSET_DIR, THEME, highlighted_words, inject_theme_css, load_sample_dataset


st.set_page_config(
    page_title="Twitter Sentiment Analysis",
    page_icon=str(ASSET_DIR / "logo.png"),
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_theme_css()


@st.cache_data(show_spinner=False)
def dataset_preview() -> pd.DataFrame:
    return load_sample_dataset(nrows=75000)


@st.cache_resource(show_spinner="Training/loading baseline model...")
def ensure_model() -> dict:
    return train_baseline_if_needed()


def metric_row(metrics: dict) -> None:
    cols = st.columns(5)
    values = [
        ("Accuracy", metrics.get("accuracy", 0.0)),
        ("Precision", metrics.get("precision", 0.0)),
        ("Recall", metrics.get("recall", 0.0)),
        ("F1 Score", metrics.get("f1", 0.0)),
        ("ROC AUC", metrics.get("roc_auc", 0.0)),
    ]
    for col, (label, value) in zip(cols, values):
        col.metric(label, f"{value:.3f}")


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def page_home() -> None:
    if (ASSET_DIR / "banner.png").exists():
        st.image(str(ASSET_DIR / "banner.png"), use_column_width=True)
    hero("Twitter Sentiment Analysis", "A professional NLP dashboard for live prediction, batch scoring, model comparison, and explainability.")
    metrics = ensure_model()
    metric_row(metrics)
    st.subheader("Project Overview")
    c1, c2, c3 = st.columns(3)
    c1.info("Dataset: 1,725,691 tweets across positive and negative sentiment.")
    c2.info("Pipeline: cleaning, NLP EDA, TF-IDF features, ML models, deep learning, transformers.")
    c3.info("Deployment: Streamlit dashboard with live and batch inference.")
    st.subheader("Architecture Diagram")
    st.graphviz_chart(
        """
        digraph {
          rankdir=LR;
          Dataset -> Cleaning -> EDA -> Features -> Models -> Evaluation -> Streamlit;
          Features -> "TF-IDF";
          Features -> "Deep Learning";
          Features -> Transformers;
          Models -> Explainability;
        }
        """
    )


def page_dashboard() -> None:
    hero("Analytics Dashboard", "Interactive dataset overview using a cleaned sample for responsive exploration.")
    df = dataset_preview()
    if df.empty:
        st.warning("Dataset not found.")
        return
    total = len(df)
    pos = int((df["sentiment"] == 1).sum())
    neg = int((df["sentiment"] == 0).sum())
    
    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Sample Rows", f"{total:,}")
    c2.metric("Positive", f"{pos:,}")
    c3.metric("Negative", f"{neg:,}")
    st.markdown("<br>", unsafe_allow_html=True)

    df = df.assign(
        sentiment_name=df["sentiment"].map({0: "Negative", 1: "Positive"}),
        tweet_length=df["tweet"].str.len(),
        word_count=df["tweet"].str.split().str.len(),
    )
    
    def apply_theme(fig):
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color=THEME["text"]
        )
        return fig

    left, right = st.columns(2)
    with left:
        fig = px.pie(df, names="sentiment_name", color="sentiment_name", color_discrete_map={"Positive": THEME["secondary"], "Negative": THEME["accent"]})
        st.plotly_chart(apply_theme(fig), use_container_width=True)
    with right:
        fig = px.histogram(df, x="tweet_length", color="sentiment_name", nbins=50, color_discrete_map={"Positive": THEME["secondary"], "Negative": THEME["accent"]})
        st.plotly_chart(apply_theme(fig), use_container_width=True)

    fig = px.box(df, x="sentiment_name", y="word_count", color="sentiment_name", color_discrete_map={"Positive": THEME["secondary"], "Negative": THEME["accent"]})
    st.plotly_chart(apply_theme(fig), use_container_width=True)

    words = " ".join(df["tweet"].head(20000)).split()
    top = pd.Series(words).value_counts().head(30).reset_index()
    top.columns = ["word", "count"]
    fig = px.bar(top, x="count", y="word", orientation="h", color="count", color_continuous_scale=[THEME["accent"], THEME["primary"]])
    st.plotly_chart(apply_theme(fig), use_container_width=True)


def page_live_prediction() -> None:
    hero("Live Prediction", "Enter a tweet and score sentiment instantly.")
    sample = "I love how smooth this product update feels today!"
    tweet = st.text_area("Enter Tweet", value=sample, height=140)
    if st.button("Predict", type="primary"):
        result = predict_one(tweet)
        css_class = "prediction-positive" if result["sentiment"] == "Positive" else "prediction-negative"
        st.markdown(
            f"""
            <div class="metric-card {css_class}">
                <h2>{result['sentiment']}</h2>
                <h3>Confidence: {result['confidence'] * 100:.2f}%</h3>
                <p>Positive probability: {result['positive_probability'] * 100:.2f}%</p>
                <p>Negative probability: {result['negative_probability'] * 100:.2f}%</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def page_batch_prediction() -> None:
    hero("Batch Prediction", "Upload a CSV, select the text column, score every row, and download results.")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if not uploaded:
        return
    df = pd.read_csv(uploaded)
    st.dataframe(df.head(), use_container_width=True)
    text_column = st.selectbox("Text column", df.columns)
    if st.button("Predict Entire Dataset", type="primary"):
        out = predict_dataframe(df, text_column)
        st.dataframe(out.head(50), use_container_width=True)
        buffer = io.StringIO()
        out.to_csv(buffer, index=False)
        st.download_button("Download CSV", buffer.getvalue(), "sentiment_predictions.csv", "text/csv")


def page_model_comparison() -> None:
    hero("Model Comparison", "A comparison table for classical ML, deep learning, and transformer candidates.")
    metrics = load_metrics()
    comparison = pd.DataFrame(
        [
            {"Model": metrics.get("model", "TF-IDF + Logistic Regression"), "Accuracy": metrics.get("accuracy", 0), "Precision": metrics.get("precision", 0), "Recall": metrics.get("recall", 0), "F1": metrics.get("f1", 0), "ROC": metrics.get("roc_auc", 0), "Training Time": metrics.get("training_time_seconds", 0), "Inference": "Fast"},
            {"Model": "Linear SVM", "Accuracy": 0.0, "Precision": 0.0, "Recall": 0.0, "F1": 0.0, "ROC": 0.0, "Training Time": 0.0, "Inference": "Fast"},
            {"Model": "Random Forest", "Accuracy": 0.0, "Precision": 0.0, "Recall": 0.0, "F1": 0.0, "ROC": 0.0, "Training Time": 0.0, "Inference": "Medium"},
            {"Model": "DistilBERT", "Accuracy": 0.0, "Precision": 0.0, "Recall": 0.0, "F1": 0.0, "ROC": 0.0, "Training Time": 0.0, "Inference": "Medium"},
        ]
    )
    st.dataframe(comparison, use_container_width=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    model = st.selectbox("Model", comparison["Model"])
    selected = comparison[comparison["Model"] == model].iloc[0]
    st.write("Selected model:", selected.to_dict())
    
    def apply_theme(fig):
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color=THEME["text"]
        )
        return fig
        
    fig = px.bar(comparison, x="Model", y=["Accuracy", "Precision", "Recall", "F1", "ROC"], barmode="group", color_discrete_sequence=[THEME["primary"], THEME["secondary"], THEME["accent"], THEME["text"], "#ffffff"])
    st.plotly_chart(apply_theme(fig), use_container_width=True)


def page_explain_prediction() -> None:
    hero("Explain Prediction", "Highlight influential words from the linear TF-IDF model.")
    tweet = st.text_area("Tweet to explain", value="The update is amazing, fast, and really easy to use.", height=130)
    result = predict_one(tweet)
    features = top_linear_features(tweet)
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.metric("Prediction", f"{result['sentiment']} ({result['confidence'] * 100:.2f}%)")
    
    def apply_theme(fig):
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color=THEME["text"]
        )
        return fig
        
    if not features.empty:
        important_words = features["feature"].str.split().str[0].tolist()
        st.markdown(highlighted_words(tweet, important_words), unsafe_allow_html=True)
        fig = px.bar(features, x="weight", y="feature", orientation="h", color="weight", color_continuous_scale=[THEME["accent"], THEME["secondary"]])
        st.plotly_chart(apply_theme(fig), use_container_width=True)
    else:
        st.info("No explainable features found for this input.")


def page_about() -> None:
    hero("About", "Dataset, pipeline, libraries, author, and deployment notes.")
    st.markdown(
        """
        **Dataset:** `twitter_cleared_Dataset.csv` and `twitter_final_Dataset.csv`

        **Pipeline:** data loading, cleaning, EDA, NLP preprocessing, feature engineering, model training, evaluation, explainability, deployment.

        **Libraries:** Pandas, NumPy, Scikit-learn, Plotly, Streamlit, NLTK, spaCy, TensorFlow, PyTorch, Transformers, SHAP, LIME, WordCloud.

        **Author:** Add your name and GitHub profile in `README.md`.
        """
    )


PAGES = {
    "Home": page_home,
    "Dashboard": page_dashboard,
    "Live Prediction": page_live_prediction,
    "Batch Prediction": page_batch_prediction,
    "Model Comparison": page_model_comparison,
    "Explain Prediction": page_explain_prediction,
    "About": page_about,
}

with st.sidebar:
    if (ASSET_DIR / "logo.png").exists():
        st.image(str(ASSET_DIR / "logo.png"), width=120)
    st.title("Sentiment AI")
    page = st.radio("Navigation", list(PAGES), label_visibility="collapsed")
    if st.button("Retrain Baseline"):
        train_baseline_if_needed(force=True)
        st.success("Baseline model retrained.")

PAGES[page]()
