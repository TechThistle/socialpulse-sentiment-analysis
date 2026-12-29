import re
import html

def clean_text(text):
    """Clean a text sample consistently during training and prediction."""
    text = str(text)
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()

def find_text_column(df):
    preferred = ["clean_text", "text", "tweet", "review", "content", "sentence"]
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for name in preferred:
        if name in lower_map:
            return lower_map[name]
    # Fall back to the first object/string column.
    candidates = list(df.select_dtypes(include=["object", "string"]).columns)
    if candidates:
        return candidates[0]
    raise ValueError("Text column not found. Expected a column such as clean_text, text, tweet or review.")

def find_label_column(df):
    preferred = ["category", "sentiment", "label", "target", "class"]
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for name in preferred:
        if name in lower_map:
            return lower_map[name]
    raise ValueError("Label column not found. Expected a column such as category, sentiment or label.")

def normalize_label(value):
    """Map common Twitter dataset labels to Negative, Neutral, Positive."""
    value_str = str(value).strip().lower()
    mapping = {
        "-1": "Negative", "-1.0": "Negative", "negative": "Negative",
        "0": "Neutral", "0.0": "Neutral", "neutral": "Neutral",
        "1": "Positive", "1.0": "Positive", "positive": "Positive",
    }
    return mapping.get(value_str)
