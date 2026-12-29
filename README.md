# AI-Based Sentiment Analysis and Opinion Mining System

A group mini-project starter built around the existing Twitter sentiment dataset. It trains a three-class Bidirectional LSTM model and provides a Streamlit application for single-text analysis, CSV batch analysis and model evaluation.

## Features
- Three-class prediction: Negative, Neutral and Positive
- Text cleaning and tokenization
- Bidirectional LSTM deep-learning model
- Single text prediction with class probabilities
- Bulk CSV analysis and downloadable result file
- Evaluation: accuracy, precision, recall, F1-score and confusion matrix
- Training and validation accuracy visualization

## Project structure
```text
Sentiment_Analysis_Mini_Project/
├── app.py
├── train_model.py
├── preprocess.py
├── requirements.txt
├── README.md
├── data/
│   └── Twitter_Data.csv
└── models/
    ├── sentiment_model.keras   # created after training
    ├── tokenizer.pkl            # created after training
    ├── metadata.json            # created after training
    └── metrics.json             # created after training
```

## Dataset setup
Copy the existing repository dataset `Twitter_Data (1).csv` into `data/` and rename it to `Twitter_Data.csv`.

The training script detects common text columns (`clean_text`, `text`, `tweet`, `review`) and label columns (`category`, `sentiment`, `label`). It maps `-1/0/1` to Negative/Neutral/Positive.

## Setup (recommended: Python 3.10 or 3.11)
Create and activate a virtual environment, then run:

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

## Train the model
```bash
python train_model.py
```

Optional:
```bash
python train_model.py --epochs 8 --batch-size 128
```

Training creates model artifacts and evaluation metrics inside `models/`.

## Run the application
```bash
streamlit run app.py
```

## Important academic notes
- Run the training script before opening the application.
- Report only the accuracy and metrics produced by your own training run. Do not copy a claimed accuracy without reproducing it.
- The confidence value is the model's predicted class probability, not a calibrated guarantee.
- This is a text sentiment classifier; it does not reliably detect sarcasm, context outside the text, or every language/dialect.
- Keep the original dataset's license/usage terms with your submission and cite its source in the final report.
- Before final submission, test on unseen examples and document limitations.

## Suggested future work
Aspect-based sentiment analysis, multilingual support, explainability, and comparison with classical ML baselines.
