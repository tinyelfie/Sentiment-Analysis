from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from utils import MODEL_DIR, clean_text, load_sample_dataset, sentiment_name


MODEL_PATH = MODEL_DIR / "best_model.pkl"
TOKENIZER_PATH = MODEL_DIR / "tokenizer.pkl"
ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"
METRICS_PATH = MODEL_DIR / "metrics.pkl"


def train_baseline_if_needed(force: bool = False) -> dict:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists() and ENCODER_PATH.exists() and not force:
        return load_metrics()

    df = load_sample_dataset(nrows=120000)
    if df.empty:
        raise FileNotFoundError("Dataset not found or empty. Add dataset/twitter_cleared_Dataset.csv.")

    x_train, x_test, y_train, y_test = train_test_split(
        df["tweet"],
        df["sentiment"].astype(int),
        test_size=0.2,
        random_state=42,
        stratify=df["sentiment"].astype(int),
    )

    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=70000,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=None)),
        ]
    )

    started = time.perf_counter()
    model.fit(x_train, y_train)
    train_time = time.perf_counter() - started

    preds = model.predict(x_test)
    proba = model.predict_proba(x_test)[:, 1]
    metrics = {
        "model": "TF-IDF + Logistic Regression",
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds)),
        "recall": float(recall_score(y_test, preds)),
        "f1": float(f1_score(y_test, preds)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "training_time_seconds": float(train_time),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
    }

    encoder = LabelEncoder()
    encoder.fit([0, 1])
    joblib.dump(model, MODEL_PATH)
    joblib.dump(model.named_steps["tfidf"], TOKENIZER_PATH)
    joblib.dump(encoder, ENCODER_PATH)
    joblib.dump(metrics, METRICS_PATH)
    return metrics


def load_model():
    if not MODEL_PATH.exists():
        train_baseline_if_needed()
    return joblib.load(MODEL_PATH)


def load_metrics() -> dict:
    if METRICS_PATH.exists():
        return joblib.load(METRICS_PATH)
    return {
        "model": "TF-IDF + Logistic Regression",
        "accuracy": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "roc_auc": 0.0,
        "training_time_seconds": 0.0,
    }


def predict_one(tweet: str) -> dict:
    model = load_model()
    cleaned = clean_text(tweet)
    if not cleaned:
        return {
            "tweet": tweet,
            "cleaned_tweet": cleaned,
            "label": 0,
            "sentiment": "Negative",
            "confidence": 0.0,
            "positive_probability": 0.0,
            "negative_probability": 0.0,
        }

    proba = model.predict_proba([cleaned])[0]
    label = int(np.argmax(proba))
    return {
        "tweet": tweet,
        "cleaned_tweet": cleaned,
        "label": label,
        "sentiment": sentiment_name(label),
        "confidence": float(proba[label]),
        "positive_probability": float(proba[1]),
        "negative_probability": float(proba[0]),
    }


def predict_dataframe(df: pd.DataFrame, text_column: str) -> pd.DataFrame:
    model = load_model()
    out = df.copy()
    out["cleaned_tweet"] = out[text_column].map(clean_text)
    valid = out["cleaned_tweet"].str.len() > 0
    out["prediction"] = "Invalid"
    out["confidence"] = 0.0
    out["positive_probability"] = 0.0
    if valid.any():
        proba = model.predict_proba(out.loc[valid, "cleaned_tweet"])
        labels = np.argmax(proba, axis=1)
        out.loc[valid, "prediction"] = [sentiment_name(label) for label in labels]
        out.loc[valid, "confidence"] = proba[np.arange(len(labels)), labels]
        out.loc[valid, "positive_probability"] = proba[:, 1]
    return out


def top_linear_features(tweet: str, top_n: int = 12) -> pd.DataFrame:
    model = load_model()
    if not hasattr(model.named_steps.get("clf"), "coef_"):
        return pd.DataFrame(columns=["feature", "weight"])
    cleaned = clean_text(tweet)
    vectorizer = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    row = vectorizer.transform([cleaned])
    scores = row.multiply(clf.coef_[0]).toarray()[0]
    feature_names = np.array(vectorizer.get_feature_names_out())
    nonzero = np.flatnonzero(scores)
    if len(nonzero) == 0:
        return pd.DataFrame(columns=["feature", "weight"])
    top_idx = nonzero[np.argsort(np.abs(scores[nonzero]))[-top_n:]][::-1]
    return pd.DataFrame({"feature": feature_names[top_idx], "weight": scores[top_idx]})
