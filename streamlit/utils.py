from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset"
MODEL_DIR = PROJECT_ROOT / "models"
ASSET_DIR = PROJECT_ROOT / "assets"

THEME = {
    "background": "#3D2B27",
    "surface": "#443C5E",
    "primary": "#BF7185",
    "secondary": "#A99FBF",
    "text": "#E2C2BC",
    "accent": "#BF7185",
}


URL_RE = re.compile(r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: object) -> str:
    """Normalize a tweet for inference without over-removing sentiment signal."""
    if text is None:
        return ""
    value = str(text)
    if value.strip().lower() in {"", "nan", "none", "null"}:
        return ""
    value = value.encode("latin1", errors="ignore").decode("utf-8", errors="ignore") if "Ã" in value or "â" in value or "ð" in value else value
    value = MENTION_RE.sub("", value)
    value = URL_RE.sub(" <URL> ", value)
    value = WHITESPACE_RE.sub(" ", value)
    return value.strip().lower()


def load_sample_dataset(nrows: int = 50000) -> pd.DataFrame:
    path = DATASET_DIR / "twitter_cleared_Dataset.csv"
    if not path.exists():
        return pd.DataFrame(columns=["tweet", "sentiment"])
    df = pd.read_csv(path, nrows=nrows)
    df = df[["tweet", "sentiment"]].copy()
    df["tweet"] = df["tweet"].map(clean_text)
    df["sentiment"] = pd.to_numeric(df["sentiment"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["tweet", "sentiment"])
    df = df[df["tweet"].str.len() > 0]
    return df


def sentiment_name(label: int | float | str) -> str:
    try:
        return "Positive" if int(float(label)) == 1 else "Negative"
    except Exception:
        return str(label)


def sentiment_emoji(label: int | float | str) -> str:
    return ":)" if sentiment_name(label) == "Positive" else ":("


def inject_theme_css() -> None:
    import streamlit as st

    st.markdown(
        f"""
        <style>
        :root {{
            --bg: {THEME['background']};
            --surface: {THEME['surface']};
            --primary: {THEME['primary']};
            --secondary: {THEME['secondary']};
            --text: {THEME['text']};
            --accent: {THEME['accent']};
        }}
        .stApp {{
            background: var(--bg);
            color: var(--text);
        }}
        .stApp > header {{
            background-color: transparent !important;
        }}
        [data-testid="stSidebar"] {{
            background: var(--surface);
            border-right: 1px solid rgba(226, 194, 188, 0.1);
        }}
        .stMarkdown, p, h1, h2, h3, h4, h5, h6, span, label, div[data-testid="stMetricLabel"] {{
            color: var(--text) !important;
        }}
        .hero {{
            border-radius: 18px;
            padding: 1.4rem 1.6rem;
            color: var(--text);
            background: linear-gradient(135deg, var(--primary), var(--surface));
            box-shadow: 0 18px 45px rgba(0, 0, 0, 0.20);
            margin-bottom: 1.5rem;
            border: 1px solid rgba(226, 194, 188, 0.1);
        }}
        .hero h1 {{
            color: var(--text) !important;
        }}
        .metric-card {{
            background: var(--surface);
            border-radius: 18px;
            padding: 1.1rem;
            box-shadow: 0 14px 34px rgba(0, 0, 0, 0.15);
            border: 1px solid rgba(226, 194, 188, 0.1);
            color: var(--text);
        }}
        .prediction-positive {{
            background: linear-gradient(135deg, rgba(169, 159, 191, 0.15), rgba(68, 60, 94, 0.6));
            border-left: 6px solid var(--secondary);
        }}
        .prediction-negative {{
            background: linear-gradient(135deg, rgba(191, 113, 133, 0.15), rgba(68, 60, 94, 0.6));
            border-left: 6px solid var(--accent);
        }}
        .word-chip {{
            display: inline-block;
            padding: 0.28rem 0.55rem;
            margin: 0.18rem;
            border-radius: 999px;
            background: rgba(226, 194, 188, 0.10);
            color: var(--text);
        }}
        div[data-testid="stMetric"] {{
            background: var(--surface);
            border-radius: 18px;
            padding: 1rem;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.15);
            border: 1px solid rgba(226, 194, 188, 0.1);
        }}
        div[data-testid="stMetricValue"] {{
            color: var(--text) !important;
        }}
        .stButton>button {{
            background-color: var(--primary);
            color: var(--background) !important;
            font-weight: bold;
            border: none;
            border-radius: 8px;
        }}
        .stButton>button:hover {{
            background-color: var(--secondary);
            color: var(--background) !important;
        }}
        /* Improve dataframe styling for dark theme */
        [data-testid="stDataFrame"] {{
            background-color: var(--surface);
            border-radius: 10px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def highlighted_words(text: str, important_words: Iterable[str]) -> str:
    escaped = html.escape(text)
    for word in sorted(set(important_words), key=len, reverse=True):
        if not word:
            continue
        pattern = re.compile(rf"\b({re.escape(html.escape(word))})\b", flags=re.IGNORECASE)
        escaped = pattern.sub(r"<mark>\1</mark>", escaped)
    return escaped
