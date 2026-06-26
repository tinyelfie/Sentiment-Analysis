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
    "background": "#FAFAFA",
    "surface": "#FFFFFF",
    "primary": "#5E60CE",
    "secondary": "#64DFDF",
    "text": "#343A40",
    "accent": "#FFB4C6",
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
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #ffffff 0%, #f4f4ff 100%);
            border-right: 1px solid rgba(94, 96, 206, 0.15);
        }}
        .hero {{
            border-radius: 18px;
            padding: 1.4rem 1.6rem;
            color: white;
            background: linear-gradient(135deg, var(--primary), #7678ed);
            box-shadow: 0 18px 45px rgba(94, 96, 206, 0.20);
            margin-bottom: 1rem;
        }}
        .metric-card {{
            background: var(--surface);
            border-radius: 18px;
            padding: 1.1rem;
            box-shadow: 0 14px 34px rgba(52, 58, 64, 0.08);
            border: 1px solid rgba(94, 96, 206, 0.08);
        }}
        .prediction-positive {{
            background: linear-gradient(135deg, rgba(100, 223, 223, 0.22), white);
            border-left: 6px solid var(--secondary);
        }}
        .prediction-negative {{
            background: linear-gradient(135deg, rgba(255, 180, 198, 0.24), white);
            border-left: 6px solid var(--accent);
        }}
        .word-chip {{
            display: inline-block;
            padding: 0.28rem 0.55rem;
            margin: 0.18rem;
            border-radius: 999px;
            background: rgba(94, 96, 206, 0.10);
            color: var(--text);
        }}
        div[data-testid="stMetric"] {{
            background: var(--surface);
            border-radius: 18px;
            padding: 1rem;
            box-shadow: 0 10px 28px rgba(52, 58, 64, 0.07);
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
