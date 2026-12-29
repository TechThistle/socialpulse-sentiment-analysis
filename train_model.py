import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from preprocess import clean_text, find_text_column, find_label_column, normalize_label

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

LABELS = ["Negative", "Neutral", "Positive"]
MAX_WORDS = 30000
MAX_LEN = 100

def main():
    parser = argparse.ArgumentParser(description="Train the LSTM sentiment classifier.")
    parser.add_argument("--data", default="data/Twitter_Data.csv", help="Path to the CSV dataset")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}\n"
            "Copy your GitHub file 'Twitter_Data (1).csv' into the project's data folder "
            "and rename it to Twitter_Data.csv."
        )

    print("Loading dataset...")
    df = pd.read_csv(data_path)
    text_col = find_text_column(df)
    label_col = find_label_column(df)
    df = df[[text_col, label_col]].dropna().copy()
    df["text_clean"] = df[text_col].apply(clean_text)
    df["sentiment"] = df[label_col].apply(normalize_label)
    df = df.dropna(subset=["sentiment"])
    df = df[df["text_clean"].str.len() > 0]

    if df["sentiment"].nunique() < 3:
        raise ValueError("Training data must contain all three classes: -1, 0, 1 (or Negative, Neutral, Positive).")

    print("Rows used:", len(df))
    print("Class distribution:\n", df["sentiment"].value_counts())

    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(df["text_clean"].tolist())
    sequences = tokenizer.texts_to_sequences(df["text_clean"].tolist())
    X = pad_sequences(sequences, maxlen=MAX_LEN, padding="post", truncating="post")
    y = np.array([LABELS.index(label) for label in df["sentiment"]], dtype=np.int32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vocab_size = min(MAX_WORDS, len(tokenizer.word_index) + 1)
    model = Sequential([
        Embedding(input_dim=vocab_size, output_dim=128, mask_zero=True),
        Bidirectional(LSTM(64, return_sequences=False)),
        Dropout(0.35),
        Dense(64, activation="relu"),
        Dropout(0.25),
        Dense(3, activation="softmax")
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    early_stop = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    print("Training LSTM model...")
    history = model.fit(
        X_train, y_train,
        validation_split=0.15,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[early_stop],
        verbose=1
    )

    probabilities = model.predict(X_test, verbose=0)
    predictions = probabilities.argmax(axis=1)
    accuracy = float(accuracy_score(y_test, predictions))
    report = classification_report(y_test, predictions, labels=[0,1,2],
                                   target_names=LABELS, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_test, predictions, labels=[0,1,2])

    model.save(MODEL_DIR / "sentiment_model.keras")
    with open(MODEL_DIR / "tokenizer.pkl", "wb") as f:
        pickle.dump(tokenizer, f)

    metadata = {"labels": LABELS, "max_len": MAX_LEN, "vocab_size": vocab_size,
                "text_column": str(text_col), "label_column": str(label_col)}
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    metrics = {"accuracy": accuracy, "classification_report": report,
               "confusion_matrix": matrix.tolist(),
               "history": {"accuracy": [float(x) for x in history.history.get("accuracy", [])],
                           "val_accuracy": [float(x) for x in history.history.get("val_accuracy", [])],
                           "loss": [float(x) for x in history.history.get("loss", [])],
                           "val_loss": [float(x) for x in history.history.get("val_loss", [])]},
               "test_rows": int(len(y_test))}
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\nTest accuracy: {accuracy:.4f}")
    print("Saved model, tokenizer, metadata and evaluation metrics in the models/ folder.")
    print("Important: use the measured accuracy from this run in your report, not an assumed value.")

if __name__ == "__main__":
    main()
