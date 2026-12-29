import html
import inspect
import json
import pickle
import sys
import tempfile
import types
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import tensorflow as tf
from tensorflow.keras.layers import Bidirectional, Dense, Dropout, Embedding, Input, LSTM
from tensorflow.keras.preprocessing.sequence import pad_sequences

from preprocess import clean_text, find_text_column

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "Twitter_Data.csv"

st.set_page_config(
    page_title="SocialPulse | Twitter Sentiment Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

SENTIMENTS = ["Positive", "Neutral", "Negative"]
COLORS = {"Positive": "#12A594", "Neutral": "#E2A336", "Negative": "#E5546C"}
PAGES = {
    "Dashboard": ":material/space_dashboard:",
    "Dataset Overview": ":material/inventory_2:",
    "Review Inspector": ":material/rate_review:",
    "Bulk CSV Audit": ":material/upload_file:",
    "Model Performance": ":material/monitoring:",
    "About Project": ":material/info:",
}


# ---------- Theme ----------
def apply_css(dark):
    if dark:
        t = dict(
            bg="#0A1224",
            card="#131F38",
            text="#F4F7FF",
            muted="#9DACC8",
            line="#243454",
            accent="#4C7DFF",
            soft="#1B2D55",
        )
    else:
        t = dict(
            bg="#F5F7FB",
            card="#FFFFFF",
            text="#14213D",
            muted="#5F6C85",
            line="#E3E8F1",
            accent="#2F5BD8",
            soft="#EAF0FD",
        )
    variables = "".join(f"--{k}:{v};" for k, v in t.items())
    st.markdown(
        "<style>@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700&family=Sora:wght@600;700&display=swap');"
        + f":root{{{variables}}}"
        + """
.stApp, [data-testid="stHeader"] {background:var(--bg); color:var(--text);}
.stApp :is(h1,h2,h3,p,label,button,input,textarea,td,th) {font-family:'Manrope',sans-serif;}
.stApp :is(h1,h2,h3,p,label,li), [data-testid="stHeader"] button {color:var(--text);}
.block-container {max-width:1400px; padding-top:3.5rem;}
section[data-testid="stSidebar"] {background:var(--card); border-right:1px solid var(--line);}
@media (min-width:768px) {
  section[data-testid="stSidebar"] {min-width:280px; max-width:280px;}
}
section[data-testid="stSidebar"] :is(.stElementContainer,.stButton,.stButton button) {width:100% !important;}
.stButton button, .stDownloadButton button, [data-testid="stFileUploader"] button {
  background:var(--card); color:var(--text); border:1px solid var(--line); border-radius:10px;}
.stButton button p, .stDownloadButton button p {color:inherit;}
.stButton button[kind="primary"] {background:var(--accent); border-color:var(--accent); color:#fff;}
section[data-testid="stSidebar"] .stButton button {justify-content:flex-start; border-color:transparent; padding:.65rem .8rem;}
section[data-testid="stSidebar"] .stButton button > div {justify-content:flex-start;}
section[data-testid="stSidebar"] .stButton button[kind="primary"] {background:var(--soft); color:var(--accent);}
.stButton button:hover, .stDownloadButton button:hover {border-color:var(--accent);}
[data-baseweb="select"] > div, [data-baseweb="textarea"], [data-baseweb="base-input"], textarea,
[data-testid="stFileUploaderDropzone"] {background:var(--card) !important; color:var(--text) !important; border-color:var(--line) !important;}
[data-baseweb="popover"] :is(div,ul,li) {background:var(--card); color:var(--text);}
[data-testid="stFileUploader"] :is(span,small,div), [data-baseweb="select"] svg {color:var(--text);}
textarea::placeholder {color:var(--muted) !important;}
[class*="st-key-card"] {background:var(--card); border:1px solid var(--line); border-radius:14px; min-width:0; max-width:100%;}
.brand {font-size:1.45rem; font-weight:800; color:var(--accent);}
.muted {color:var(--muted); font-size:.85rem; line-height:1.6;}
.title {font-size:2.1rem; font-weight:800; color:var(--text); letter-spacing:-.02em;}
.kpi {background:var(--card); border:1px solid var(--line); border-radius:14px; padding:1.1rem; min-height:118px;}
.kpi b {display:block; font-size:1.9rem; color:var(--text); margin:.35rem 0;}
.scroll {max-height:390px; overflow:auto; border:1px solid var(--line); border-radius:10px;}
table.data {width:100%; border-collapse:collapse; font-size:.83rem; color:var(--text);}
table.data th {position:sticky; top:0; background:var(--soft); text-align:left;}
table.data :is(th,td) {padding:.6rem .75rem; border-bottom:1px solid var(--line); vertical-align:top;}
.st-key-samples :is(.stElementContainer,.stButton,.stButton button) {width:100% !important;}
.st-key-samples .stButton button {min-height:135px; height:100%; padding:1rem; border-radius:14px;
  justify-content:flex-start; align-items:flex-start; text-align:left; white-space:normal;
  transition:transform .15s, border-color .15s, box-shadow .15s;}
.st-key-samples .stButton button > div {justify-content:flex-start; align-items:flex-start; text-align:left;}
.st-key-samples .stButton button p {text-align:left; line-height:1.5; font-size:.86rem;}
.st-key-samples .stButton button:hover {transform:translateY(-3px); border-color:var(--accent);
  box-shadow:0 8px 20px rgba(47,91,216,.18);}
.st-key-samples .stButton button[kind="primary"] {background:var(--soft); color:var(--text);
  border:2px solid var(--accent);}
@media (prefers-reduced-motion:reduce) {.st-key-samples .stButton button {transition:none; transform:none !important;}}
.stApp :is(h1,h2,h3), .title, .brand, .kpi b, .verdict b {font-family:'Sora',sans-serif !important; letter-spacing:-.02em;}
.stApp h3 {font-size:1rem; padding:0 0 .6rem;}
.title {font-size:1.7rem; font-weight:700; margin-bottom:.2rem;} .brand {font-size:1.25rem;}
.block-container {padding:3rem 2rem 2rem;}
.kpi, [class*="st-key-card"] {box-shadow:0 1px 2px rgba(10,20,50,.06); transition:border-color .15s;}
.kpi:hover, [class*="st-key-card"]:hover {border-color:var(--accent);}
.kpi {min-height:108px;} .kpi b {font-size:1.6rem;}
.pulse {display:flex; height:14px; border-radius:7px; overflow:hidden; background:var(--line); gap:2px;}
.legend {display:flex; gap:1.5rem; flex-wrap:wrap; margin-top:.7rem; font-size:.85rem; color:var(--text);}
.dot {display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px;}
.verdict {background:var(--card); color:var(--text); border:1px solid var(--line); border-left:5px solid; border-radius:14px; padding:1.4rem;}
.verdict b {display:block; font-size:2rem; margin:.3rem 0;}
ul.notes {margin:0; padding-left:1.1rem; color:var(--text); line-height:1.9; font-size:.9rem;}
@media (min-width:768px) {[data-testid="stSidebarCollapseButton"] {display:none;}}
[data-testid="stColumn"], .stElementContainer:has([data-testid="stPlotlyChart"]) {min-width:0;}
[data-testid="stPlotlyChart"] {width:100%; max-width:100%;}
.kpi {overflow-wrap:anywhere; margin-bottom:.25rem;}
.scroll {max-width:100%;} table.data td {overflow-wrap:anywhere;}
table.data th:first-child {min-width:200px;}
@media (min-width:640px) and (max-width:1200px) {
  [data-testid="stHorizontalBlock"]:has([data-testid="stPlotlyChart"], .kpi) {flex-wrap:wrap;}
  [data-testid="stHorizontalBlock"]:has([data-testid="stPlotlyChart"]) > [data-testid="stColumn"] {flex:1 1 360px !important;}
  [data-testid="stHorizontalBlock"]:has(.kpi):not(:has([data-testid="stPlotlyChart"])) > [data-testid="stColumn"] {flex:1 1 190px !important; min-width:190px !important;}
}
@media (max-width:640px) {.block-container {padding:3rem 1rem 1.5rem;}}
/* ---------- Polished layout ---------- */
[class*="st-key-card"] {padding:1.25rem 1.4rem !important; box-sizing:border-box; border-radius:16px; box-shadow:0 4px 16px rgba(10,20,50,.06);}
[data-testid="stColumn"] [class*="st-key-card"] {height:100%;}
[class*="st-key-card"] h3 {padding:0 0 .75rem; margin-bottom:.35rem; border-bottom:1px solid var(--line);}
.hero {background:linear-gradient(120deg,#14213D 0%,#2F5BD8 65%,#12A594 130%); border-radius:18px; padding:1.5rem 1.75rem; margin-bottom:.5rem; box-shadow:0 8px 24px rgba(20,33,61,.18);}
.stApp .hero .title {color:#fff; margin:0 0 .3rem; line-height:1.3;}
.stApp .hero .muted {color:rgba(255,255,255,.85); font-size:.92rem;}
.kpi {position:relative; overflow:hidden; box-sizing:border-box; height:100%; min-height:128px; padding:1.15rem 1.3rem; border-radius:16px; box-shadow:0 4px 16px rgba(10,20,50,.06); transition:transform .15s, border-color .15s;}
.kpi::before {content:""; position:absolute; left:0; top:0; right:0; height:4px; background:linear-gradient(90deg,var(--accent),#12A594);}
.kpi:hover {transform:translateY(-2px);}
.kpi .muted {display:block;}
.kpi b {font-size:1.75rem; line-height:1.25;}
.legend {margin-bottom:.25rem;}
ul.notes {padding:0 .25rem 0 1.2rem;} ul.notes li {margin-bottom:.45rem; line-height:1.65;}
.verdict {padding:1.5rem 1.75rem; border-left-width:6px; box-shadow:0 4px 16px rgba(10,20,50,.06);}
.scroll {background:var(--card); border-radius:12px;}
table.data :is(th,td) {padding:.75rem 1rem; line-height:1.55;}
table.data tbody tr:hover {background:var(--soft);}
table.data th:first-child {min-width:160px;}
.side-box {padding:.85rem 1rem; background:var(--soft); border-radius:12px;}
.brand-box {padding:.25rem .5rem;}
.stButton button, .stDownloadButton button {min-height:2.7rem; padding:.5rem 1.1rem; font-weight:600;}
.stApp [data-testid="stTextArea"] textarea {padding:.9rem 1rem !important; line-height:1.6;}
.stApp [data-testid="stTextInput"] input {padding:.65rem .9rem !important;}
[data-testid="stFileUploaderDropzone"] {padding:1.25rem 1.4rem; border:2px dashed var(--line); border-radius:14px;}
@media (max-width:640px) {.hero {padding:1.1rem 1.2rem;} [class*="st-key-card"] {padding:1rem !important;}}
/* ---------- Keep everything inside the cards ---------- */
[class*="st-key-card"], [class*="st-key-card"] * {box-sizing:border-box;}
[class*="st-key-card"] :is(.element-container,.stElementContainer,[data-testid="stElementContainer"],[data-testid="element-container"],
  [data-testid="stVerticalBlock"],[data-testid="stVerticalBlockBorderWrapper"],[data-testid="stHorizontalBlock"],
  .stHeading,[data-testid="stHeading"],.stHtml,[data-testid="stHtml"],[data-testid="stMarkdownContainer"],
  .stTextInput,[data-testid="stTextInput"],.stPlotlyChart,[data-testid="stPlotlyChart"]) {width:100% !important; max-width:100% !important; min-width:0;}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [class*="st-key-card"]) {border:none !important; padding:0 !important;}
.pulse, .legend, .scroll {max-width:100%;}
/* ---------- Inputs and filter pills ---------- */
.stApp input {color:var(--text) !important; -webkit-text-fill-color:var(--text);}
.stApp input::placeholder, .stApp textarea::placeholder {color:var(--muted) !important; -webkit-text-fill-color:var(--muted); opacity:1;}
.stApp [data-baseweb="input"] {background:var(--card); border-color:var(--line);}
.stApp button[data-testid*="pills"] {background:var(--card); border:1px solid var(--line); color:var(--text);}
.stApp button[data-testid*="pillsActive"] {background:var(--soft); border-color:var(--accent);}
/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] > div {background:linear-gradient(180deg,var(--card) 60%,var(--soft));}
.brand-box {padding:1.15rem 1.1rem; border-radius:16px; background:linear-gradient(135deg,#14213D,#2F5BD8 75%,#12A594 135%); box-shadow:0 8px 20px rgba(20,33,61,.25);}
.stApp .brand-box .brand {color:#fff; margin-bottom:.35rem;}
.stApp .brand-box .muted {color:rgba(255,255,255,.85); font-size:.78rem; line-height:1.5;}
.nav-label {font-size:.72rem; font-weight:700; letter-spacing:.14em; color:var(--muted); padding:.25rem .35rem 0;}
section[data-testid="stSidebar"] .stButton button {min-height:2.9rem; border-radius:12px; transition:transform .15s, background .15s;}
section[data-testid="stSidebar"] .stButton button:hover {background:var(--soft); transform:translateX(4px);}
section[data-testid="stSidebar"] .stButton button[kind="primary"] {background:linear-gradient(90deg,var(--soft),transparent); border:1px solid var(--line); box-shadow:inset 4px 0 0 var(--accent); font-weight:700;}
section[data-testid="stSidebar"] .stButton button[kind="primary"] p {color:var(--accent);}
.side-box {padding:1rem 1.1rem; background:var(--card); border:1px solid var(--line); border-radius:14px; box-shadow:0 4px 14px rgba(10,20,50,.08);}
.side-title {font-size:.85rem; font-weight:700; color:var(--text); margin-bottom:.5rem;}
.side-row {display:flex; justify-content:space-between; gap:.5rem; font-size:.78rem; padding:.3rem 0; border-top:1px solid var(--line); color:var(--muted);}
.side-row b {color:var(--text); text-align:right;}
</style>""",
        unsafe_allow_html=True,
    )


# ---------- Quick test samples ----------
SAMPLES = [
    "Absolutely loved the new update! The app is super fast, the design looks amazing, "
    "and everything works smoothly. Great job by the team!",
    "The new update was released today. It has a few changes in the menu and settings. "
    "It works as expected, but there is nothing particularly special about it.",
    "Very disappointed with the new update. The app keeps crashing, loading is painfully "
    "slow, and support has not replied. Worst experience so far.",
]


def use_sample(text):
    # Runs before the text area is drawn on the next rerun, so this assignment is allowed.
    st.session_state.review_text = text


# ---------- UI helpers ----------
def header(title, subtitle):
    st.html(
        f'<div class="hero"><div class="title">{title}</div><div class="muted">{subtitle}</div></div>'
    )


def kpi(column, label, value, note):
    column.html(
        f'<div class="kpi"><span class="muted">{label}</span><b>{value}</b>'
        f'<span class="muted">{note}</span></div>'
    )


def table(df, limit=200):
    # HTML table so that it follows the theme toggle; all cell text is escaped.
    view = df.head(limit)
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in view.columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
        for row in view.itertuples(index=False, name=None)
    )
    st.html(
        f'<div class="scroll"><table class="data"><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )
    if len(df) > limit:
        st.html(f'<div class="muted">Showing {limit} of {len(df):,} rows.</div>')


def chart(fig, height=320, legend=None):
    dark = st.session_state.dark_mode
    ink, grid = ("#F4F7FF", "#243454") if dark else ("#14213D", "#E3E8F1")
    top, bottom = (48 if legend == "top" else 20), (48 if legend == "bottom" else 12)
    fig.update_layout(
        height=height,
        width=None,
        autosize=True,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=ink, family="Manrope, sans-serif", size=12),
        margin=dict(l=12, r=16, t=top, b=bottom, pad=4),
        showlegend=legend is not None,
        legend=dict(
            title_text="",
            orientation="h",
            x=0.5,
            xanchor="center",
            y=1.04 if legend == "top" else -0.04,
            yanchor="bottom" if legend == "top" else "top",
        ),
    )
    axis = dict(
        gridcolor=grid,
        automargin=True,
        title_standoff=12,
        title_font_size=12,
        tickfont_size=11,
        zeroline=False,
    )
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    fit = (
        {"width": "stretch"}
        if "width" in inspect.signature(st.plotly_chart).parameters
        else {"use_container_width": True}
    )
    st.plotly_chart(fig, theme=None, config={"responsive": True, "displayModeBar": False}, **fit)


def pulse(df):
    share = df["Sentiment"].value_counts(normalize=True) * 100
    bar = "".join(
        f'<div style="width:{share.get(s, 0)}%;background:{COLORS[s]}"></div>' for s in SENTIMENTS
    )
    key = "".join(
        f'<span><i class="dot" style="background:{COLORS[s]}"></i>{s} {share.get(s, 0):.1f}%</span>'
        for s in SENTIMENTS
    )
    st.html(f'<div class="pulse">{bar}</div><div class="legend">{key}</div>')


def bullets(items):
    st.html('<ul class="notes">' + "".join(f"<li>{i}</li>" for i in items) + "</ul>")


def donut(df):
    fig = px.pie(
        sentiment_counts(df),
        names="Sentiment",
        values="Count",
        hole=0.7,
        color="Sentiment",
        color_discrete_map=COLORS,
    )
    fig.update_traces(textinfo="percent", textposition="inside")
    fig.update_layout(uniformtext_minsize=11, uniformtext_mode="hide")
    chart(fig, legend="bottom")


def insights(df):
    counts = df["Sentiment"].value_counts()
    n = len(df)
    top = counts.idxmax()
    net = (counts.get("Positive", 0) - counts.get("Negative", 0)) / n * 100
    low = int((df["Confidence (%)"] < 60).sum())
    by_class = df.groupby("Sentiment")["Confidence (%)"].mean()
    words = df["Text"].str.split().str.len().groupby(df["Sentiment"]).mean()
    notes = [
        f"{html.escape(str(top))} is the largest class: {counts.max():,} of {n:,} tweets ({counts.max() / n:.1%}).",
        f"Net sentiment (positive share minus negative share) is {net:+.1f} points.",
        f"{low:,} tweets ({low / n:.1%}) scored below 60% confidence and are worth checking by hand.",
        f"Average confidence is lowest for {html.escape(str(by_class.idxmin()))} predictions, at {by_class.min():.1f}%.",
    ]
    if {"Positive", "Negative"} <= set(words.index):
        notes.append(
            f"Negative tweets average {words['Negative']:.0f} words; positive tweets average {words['Positive']:.0f}."
        )
    return notes


def sentiment_counts(df):
    counts = df["Sentiment"].value_counts().reindex(SENTIMENTS, fill_value=0)
    return pd.DataFrame({"Sentiment": SENTIMENTS, "Count": counts.values})


def sentiment_bar(df, x, y):
    fig = px.bar(df, x=x, y=y, color="Sentiment", color_discrete_map=COLORS)
    fig.update_layout(showlegend=False)
    chart(fig)


# ---------- Tokenizer unpickling shim for Keras 3 paths ----------
class _KerasSrcUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("keras.src.preprocessing"):
            remapped = module.replace(
                "keras.src.preprocessing", "tensorflow.keras.preprocessing", 1
            )
            try:
                return super().find_class(remapped, name)
            except Exception:
                pass
        if module == "keras.src.legacy.preprocessing.text":
            for candidate in (
                "keras.preprocessing.text",
                "tensorflow.keras.preprocessing.text",
            ):
                try:
                    return super().find_class(candidate, name)
                except Exception:
                    continue
        return super().find_class(module, name)


def _load_tokenizer(path):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except ModuleNotFoundError:
        sys.modules.setdefault("keras.src", types.ModuleType("keras.src"))
        with open(path, "rb") as f:
            return _KerasSrcUnpickler(f).load()


# ---------- Model loading with cross-version Keras fallback ----------
def _build_bilstm_fallback(metadata, num_classes):
    vocab_size = int(metadata.get("vocab_size", 30000))
    max_len = int(metadata.get("max_len", 100))
    embed_dim = int(metadata.get("embed_dim", 128))
    lstm_units = int(metadata.get("lstm_units", 64))
    dropout_rate = float(metadata.get("dropout", 0.35))

    inputs = Input(shape=(max_len,))
    x = Embedding(input_dim=vocab_size, output_dim=embed_dim, mask_zero=True)(inputs)
    x = Bidirectional(LSTM(lstm_units, return_sequences=False))(x)
    x = Dropout(dropout_rate)(x)
    x = Dense(64, activation="relu")(x)
    x = Dropout(0.25)(x)
    outputs = Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs)


def _load_patched_keras_archive(model_path):
    with zipfile.ZipFile(model_path, "r") as zin:
        if "config.json" not in zin.namelist():
            raise ValueError("config.json missing in .keras archive")
        cfg = json.loads(zin.read("config.json").decode("utf-8"))

        def _clean_node(obj):
            if isinstance(obj, dict):
                obj.pop("batch_input_shape", None)
                for v in obj.values():
                    _clean_node(v)
            elif isinstance(obj, list):
                for v in obj:
                    _clean_node(v)

        _clean_node(cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            patched_path = Path(tmpdir) / "patched.keras"
            with zipfile.ZipFile(patched_path, "w", zipfile.ZIP_DEFLATED) as zout:
                for item in zin.infolist():
                    data = zin.read(item.filename)
                    if item.filename == "config.json":
                        data = json.dumps(cfg).encode("utf-8")
                    zout.writestr(item, data)
            return tf.keras.models.load_model(patched_path, compile=False)


def _load_keras_model(model_path, metadata):
    errors = []

    try:
        return _load_patched_keras_archive(model_path)
    except Exception as exc:
        errors.append(f"patched_archive: {exc}")

    try:
        return tf.keras.models.load_model(model_path, compile=False, safe_mode=False)
    except Exception as exc:
        errors.append(f"safe_mode=False: {exc}")

    weights_file = model_path.parent / "bilstm.weights.h5"
    labels = metadata.get("labels", ["Negative", "Neutral", "Positive"])
    model = _build_bilstm_fallback(metadata, len(labels))
    if weights_file.exists():
        try:
            model.load_weights(weights_file)
            return model
        except Exception as exc:
            errors.append(f"weights_h5: {exc}")

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            with zipfile.ZipFile(model_path, "r") as zf:
                names = zf.namelist()
                weights_member = next(
                    (n for n in names if n.endswith(".weights.h5") or n == "model.weights.h5"),
                    None,
                )
                if weights_member:
                    extracted = Path(zf.extract(weights_member, tmpdir))
                    model.load_weights(extracted)
                    return model
                errors.append(f"zip members: {names}")
    except Exception as exc:
        errors.append(f"zip_weights: {exc}")

    raise RuntimeError(" | ".join(errors))


@st.cache_resource
def load_artifacts():
    paths = [MODEL_DIR / n for n in ("sentiment_model.keras", "tokenizer.pkl", "metadata.json")]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"{path.name} not found")
    tokenizer = _load_tokenizer(paths[1])
    with open(paths[2], "r", encoding="utf-8") as f:
        metadata = json.load(f)
    if "vocab_size" not in metadata:
        metadata["vocab_size"] = max(len(getattr(tokenizer, "word_index", {})) + 1, 30000)
    model = _load_keras_model(paths[0], metadata)
    return model, tokenizer, metadata


try:
    model, tokenizer, metadata = load_artifacts()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


def predict_texts(texts):
    cleaned = [clean_text(str(x)) for x in texts]
    sequences = tokenizer.texts_to_sequences(cleaned)
    padded = pad_sequences(
        sequences, maxlen=int(metadata["max_len"]), padding="post", truncating="post"
    )
    predictions = model.predict(padded, batch_size=512, verbose=0)
    labels = metadata.get("labels", ["Negative", "Neutral", "Positive"])
    results = []
    for original, probabilities in zip(texts, predictions):
        index = int(probabilities.argmax())
        results.append(
            {
                "Text": str(original),
                "Sentiment": labels[index],
                "Confidence (%)": round(float(probabilities[index]) * 100, 2),
                "Negative (%)": round(float(probabilities[0]) * 100, 2),
                "Neutral (%)": round(float(probabilities[1]) * 100, 2),
                "Positive (%)": round(float(probabilities[2]) * 100, 2),
            }
        )
    return pd.DataFrame(results)


@st.cache_data
def load_dataset():
    df = pd.read_csv(DATA_PATH)
    return df, find_text_column(df)


def now():
    return datetime.now().strftime("%d %b %Y, %H:%M")


@st.cache_data
def score_sample(size):
    df, column = load_dataset()
    texts = df[column].dropna().head(size).astype(str).tolist()
    return (predict_texts(texts) if texts else pd.DataFrame()), now()


metrics = {}
metrics_path = MODEL_DIR / "metrics.json"
if metrics_path.exists():
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
accuracy = metrics.get("accuracy")
accuracy_text = f"{float(accuracy) * 100:.2f}%" if accuracy is not None else "Unavailable"

# ---------- Sidebar ----------
st.session_state.setdefault("page", "Dashboard")
st.session_state.setdefault("dark_mode", False)


def go(name):
    st.session_state.page = name


with st.sidebar:
    st.html(
        '<div class="brand-box"><div class="brand">📊 SocialPulse</div>'
        '<div class="muted">AI-Based Twitter Sentiment Analysis and Opinion Mining Platform</div></div>'
    )
    st.divider()
    st.html('<div class="nav-label">MENU</div>')
    for name, icon in PAGES.items():
        st.button(
            name,
            icon=icon,
            key=f"nav_{name}",
            on_click=go,
            args=(name,),
            type="primary" if st.session_state.page == name else "secondary",
        )
    st.divider()
    st.html(
        '<div class="side-box"><div class="side-title"><i class="dot" style="background:#12A594"></i>Model ready</div>'
        '<div class="side-row"><span>Engine</span><b>BiLSTM</b></div>'
        '<div class="side-row"><span>Classes</span><b>3</b></div>'
        '<div class="side-row"><span>Dataset</span><b>Twitter</b></div>'
        f'<div class="side-row"><span>Accuracy</span><b>{accuracy_text}</b></div></div>'
    )
    st.toggle("Dark theme", key="dark_mode")

apply_css(st.session_state.dark_mode)
page = st.session_state.page

# ---------- Dashboard ----------
if page == "Dashboard":
    header(
        "Twitter Sentiment Intelligence",
        "Understand public opinion, monitor sentiment patterns and discover insights "
        "from Twitter data.",
    )
    sources = (["Twitter_Data.csv"] if DATA_PATH.exists() else []) + (
        ["Latest bulk audit"] if "bulk_result" in st.session_state else []
    )
    if not sources:
        st.warning("Add Twitter_Data.csv to the data folder, or run a Bulk CSV Audit.")
        st.stop()

    c1, c2, c3 = st.columns([2, 1, 1], vertical_alignment="bottom")
    source = c1.selectbox("Dataset", sources)
    size = c2.selectbox(
        "Rows from start of file", [100, 500, 2000], disabled=source != "Twitter_Data.csv"
    )
    c3.button("Refresh data", icon=":material/refresh:", on_click=st.cache_data.clear)
    if source == "Twitter_Data.csv":
        try:
            with st.spinner("Scoring tweets..."):
                data, stamp = score_sample(size)
                raw, column = load_dataset()
            scope = f"of {raw[column].count():,} in the file"
        except Exception as e:
            st.error(f"Dataset error: {e}")
            st.stop()
    else:
        data, stamp = st.session_state.bulk_result, st.session_state.get("bulk_time", "this session")
        scope = "from your upload"
    if data.empty:
        st.warning("This source has no tweets.")
        st.stop()

    with st.container(border=True, key="card_welcome"):
        st.subheader("Welcome back. Here is what people are saying.")
        pulse(data)
        st.html(f'<div class="muted">Last analysis: {stamp}</div>')

    counts = data["Sentiment"].value_counts()
    cards = [("Total tweets", f"{len(data):,}", f"Analysed, {scope}")]
    cards += [
        (
            f"{s} tweets",
            f"{counts.get(s, 0):,}",
            f"{counts.get(s, 0) / len(data):.1%} of analysed",
        )
        for s in ["Positive", "Negative", "Neutral"]
    ]
    cards += [
        ("Average confidence", f"{data['Confidence (%)'].mean():.1f}%", "Across analysed tweets"),
        ("Model accuracy", accuracy_text, "From metrics.json"),
    ]
    for start in (0, 3):
        for col, card in zip(st.columns(3), cards[start : start + 3]):
            kpi(col, *card)

    left, right = st.columns(2)
    with left, st.container(border=True, key="card_donut"):
        st.subheader("Sentiment distribution")
        donut(data)
    with right, st.container(border=True, key="card_compare"):
        st.subheader("Sentiment comparison")
        sentiment_bar(sentiment_counts(data), "Sentiment", "Count")

    left, right = st.columns([1, 1.4])
    with left, st.container(border=True, key="card_insights"):
        st.subheader("Key insights")
        bullets(insights(data))
    with right, st.container(border=True, key="card_confidence"):
        st.subheader("Confidence distribution")
        fig = px.histogram(
            data,
            x="Confidence (%)",
            color="Sentiment",
            nbins=20,
            color_discrete_map=COLORS,
            category_orders={"Sentiment": SENTIMENTS},
        )
        fig.update_layout(yaxis_title_text="Tweets", bargap=0.08)
        chart(fig, legend="top")

    with st.container(border=True, key="card_recent"):
        st.subheader("Recent tweets")
        table(data[["Text", "Sentiment", "Confidence (%)"]], 10)

# ---------- Dataset Overview ----------
elif page == "Dataset Overview":
    header("Dataset Overview", "Explore the Twitter dataset and search scored tweets.")
    if not DATA_PATH.exists():
        st.warning("Twitter_Data.csv was not found in the data folder.")
        st.stop()
    raw, column = load_dataset()
    facts = [
        ("Rows in file", len(raw)),
        ("Columns", len(raw.columns)),
        ("Empty tweets", int(raw[column].isna().sum())),
        ("Repeated tweets", int(raw[column].dropna().duplicated().sum())),
    ]
    for col, (label, value) in zip(st.columns(4), facts):
        kpi(col, label, f"{value:,}", "Full dataset")
    with st.spinner("Scoring tweets..."):
        data, _ = score_sample(500)
    with st.container(border=True, key="card_explorer"):
        st.subheader("Twitter data (first 500 tweets)")
        query = st.text_input("Search tweet text", placeholder="Type a word or phrase")
        chosen = st.pills(
            "Filter by sentiment", SENTIMENTS, selection_mode="multi", default=SENTIMENTS
        )
        if not data.empty:
            found = data[
                data["Sentiment"].isin(chosen)
                & data["Text"].str.contains(query, case=False, regex=False)
            ]
            table(found[["Text", "Sentiment", "Confidence (%)"]])

# ---------- Review Inspector ----------
elif page == "Review Inspector":
    header("Review Inspector", "Analyse a single tweet or text with the BiLSTM model.")
    review = st.text_area(
        "Tweet / Text",
        key="review_text",
        height=180,
        placeholder="Type or paste a tweet here...",
    )

    st.subheader("Quick Test Samples")
    with st.container(key="samples"):
        for number, (column, sample) in enumerate(zip(st.columns(3), SAMPLES), start=1):
            preview = sample[:72].rsplit(" ", 1)[0] + "…"
            column.button(
                f"**Sample {number}**\n\n{preview}",
                key=f"sample_{number}",
                icon=":material/description:",
                on_click=use_sample,
                args=(sample,),
                type="primary" if review == sample else "secondary",
            )

    if st.button("Analyse Text", type="primary"):
        if not review.strip():
            st.warning("Enter a tweet or text first.")
        else:
            result = predict_texts([review]).iloc[0]
            left, right = st.columns([1, 1.5])
            sentiment = str(result["Sentiment"])
            left.html(
                f'<div class="verdict" style="border-left-color:{COLORS.get(sentiment, "#4C7DFF")}">'
                f'<span class="muted">Predicted sentiment</span><b>{html.escape(sentiment)}</b>'
                f'{result["Confidence (%)"]:.2f}% confidence</div>'
            )
            with right, st.container(border=True, key="card_probability"):
                st.subheader("Class probabilities")
                sentiment_bar(
                    pd.DataFrame(
                        {
                            "Sentiment": SENTIMENTS,
                            "Probability (%)": [result[f"{s} (%)"] for s in SENTIMENTS],
                        }
                    ),
                    "Sentiment",
                    "Probability (%)",
                )

# ---------- Bulk CSV Audit ----------
elif page == "Bulk CSV Audit":
    header("Bulk CSV Audit", "Upload a CSV file and analyse all its tweets together.")
    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded:
        try:
            data = pd.read_csv(uploaded)
            column = find_text_column(data)
            signature = (uploaded.name, uploaded.size, uploaded.file_id)
            if st.session_state.get("bulk_signature") != signature:
                st.session_state.pop("bulk_result", None)
                st.session_state.bulk_signature = signature
            cols = st.columns(4)
            kpi(cols[0], "Rows", f"{len(data):,}", "In this file")
            kpi(cols[1], "Columns", len(data.columns), "In this file")
            kpi(cols[2], "File size", f"{uploaded.size / 1024:.1f} KB", "Uploaded")
            kpi(cols[3], "Text column", html.escape(str(column)), "Detected")
            st.subheader("Data Preview")
            table(data.head())
            limit = st.selectbox(
                "Rows to analyse",
                [200, 500, 2000, "All rows"],
                index=1,
                help="Use a smaller number for a quick demo.",
            )
            selected = data if limit == "All rows" else data.head(limit)
            if st.button("Analyse Dataset", type="primary"):
                if data.empty:
                    st.warning("This file has no rows.")
                else:
                    with st.spinner("Scoring tweets..."):
                        st.session_state.bulk_result = predict_texts(
                            selected[column].fillna("").astype(str).tolist()
                        )
                        st.session_state.bulk_time = now()
        except Exception as e:
            st.error(f"CSV processing error: {e}")

    if "bulk_result" in st.session_state:
        result = st.session_state.bulk_result
        st.subheader("Analysis Results")
        table(result)
        st.download_button(
            "Download analysed CSV",
            result.to_csv(index=False).encode("utf-8"),
            file_name="socialpulse_results.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        with st.container(border=True, key="card_bulk_chart"):
            st.subheader("Sentiment Distribution")
            left, right = st.columns(2)
            with left:
                donut(result)
            with right:
                sentiment_bar(sentiment_counts(result), "Sentiment", "Count")

# ---------- Model Performance ----------
elif page == "Model Performance":
    header("Model Performance", "Evaluation results saved in models/metrics.json.")
    if not metrics:
        st.warning("metrics.json was not found in the models folder.")
    else:
        report = metrics.get("classification_report", {})
        average = "weighted avg" if "weighted avg" in report else "macro avg"
        kpi_cols = st.columns(4)
        kpi(kpi_cols[0], "Test accuracy", accuracy_text, "From metrics.json")
        for col, (label, key) in zip(
            kpi_cols[1:],
            [("Precision", "precision"), ("Recall", "recall"), ("F1 score", "f1-score")],
        ):
            value = report.get(average, {}).get(key)
            kpi(col, label, "Unavailable" if value is None else f"{value:.1%}", average.capitalize())
        rows = [
            {
                "Class": label,
                "Precision": f"{report[label]['precision']:.3f}",
                "Recall": f"{report[label]['recall']:.3f}",
                "F1 Score": f"{report[label]['f1-score']:.3f}",
            }
            for label in ["Negative", "Neutral", "Positive"]
            if label in report
        ]
        st.subheader("Classification Report")
        if rows:
            table(pd.DataFrame(rows))
        else:
            st.info("No classification report is saved for these class names.")

        st.subheader("Confusion Matrix")
        if "confusion_matrix" in metrics:
            names = ["Negative", "Neutral", "Positive"]
            fig = px.imshow(
                metrics["confusion_matrix"],
                x=names,
                y=names,
                text_auto=True,
                color_continuous_scale="Blues",
                aspect="auto",
                labels=dict(x="Predicted", y="Actual", color="Count"),
            )
            fig.update_layout(coloraxis_colorbar=dict(thickness=10, len=0.9, title_text=""))
            chart(fig, 380)
        else:
            st.info("No confusion matrix is saved in metrics.json.")

        history = metrics.get("history", {})
        for column, key, title in zip(
            st.columns(2),
            ["accuracy", "val_accuracy"],
            ["Training Accuracy", "Validation Accuracy"],
        ):
            with column:
                st.subheader(title)
                values = history.get(key)
                if values:
                    fig = px.line(
                        x=list(range(1, len(values) + 1)),
                        y=values,
                        markers=True,
                        labels={"x": "Epoch", "y": "Accuracy"},
                    )
                    fig.update_xaxes(
                        nticks=8, tickformat="d", dtick=1 if len(values) <= 10 else None
                    )
                    fig.update_yaxes(tickformat=".1%" if max(values) <= 1 else None)
                    fig.update_traces(cliponaxis=False)
                    fig.update_traces(
                        line_color="#12A594" if key == "val_accuracy" else "#4C7DFF"
                    )
                    chart(fig)
                else:
                    st.info(f"No {title.lower()} history is saved.")

        st.subheader("Model information")
        labels = metadata.get("labels", ["Negative", "Neutral", "Positive"])
        table(
            pd.DataFrame(
                [
                    ("Architecture", "Bidirectional LSTM"),
                    ("Classes", ", ".join(map(str, labels))),
                    ("Sequence length", metadata["max_len"]),
                    ("Parameters", f"{model.count_params():,}"),
                    ("Words seen by tokenizer", f"{len(tokenizer.word_index):,}"),
                ],
                columns=["Property", "Value"],
            )
        )

# ---------- About Project ----------
else:
    header(
        "About Project",
        "SocialPulse – AI-Based Twitter Sentiment Analysis &amp; Opinion Mining Platform",
    )
    with st.container(border=True, key="card_about"):
        st.write(
            "An AI-powered Twitter sentiment analysis platform that uses Natural Language Processing "
            "and a Bidirectional LSTM model to classify tweets into Positive, Neutral "
            "and Negative sentiments."
        )
    sections = {
        "Objectives": [
            "Classify tweets into three sentiments",
            "Analyse public opinion quickly",
            "Make model quality visible",
        ],
        "Features": [
            "Analytics dashboard and tweet search",
            "Single text inspector with samples",
            "Bulk CSV audit with download",
            "Model performance report",
        ],
        "Workflow": [
            "Load tweet text",
            "Clean it with the project's preprocessing",
            "Tokenize and pad",
            "Predict class probabilities with the BiLSTM",
            "Report results",
        ],
        "Technology stack": [
            "Python and NLP",
            "TensorFlow/Keras BiLSTM",
            "Pandas",
            "Plotly",
            "Streamlit",
        ],
    }
    for i, (title, items) in enumerate(sections.items()):
        if i % 2 == 0:
            cols = st.columns(2)
        with cols[i % 2], st.container(border=True, key=f"card_about_{i}"):
            st.subheader(title)
            bullets(items)