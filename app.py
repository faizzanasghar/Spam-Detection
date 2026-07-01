"""
SpamShield — Email Spam Classification System
A clean, professional web interface built with Streamlit.

Run with:
    streamlit run app.py
"""

import streamlit as st
import joblib
import os
import re
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Page configuration — must be the very first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SpamShield — Email Classifier",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Helpers & Resource Loading
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model():
    """Load the trained classifier pipeline from disk."""
    path = 'models/spam_classifier.pkl'
    if not os.path.exists(path):
        return None
    return joblib.load(path)


@st.cache_resource
def load_preprocessor():
    """Import the shared preprocessing function.

    Falls back to a simple in-line cleaner if the module is missing,
    so the app still works even without preprocess_utils.py on the path.
    """
    try:
        from preprocess_utils import preprocess
        return preprocess
    except ImportError:
        import string
        def _simple(text):
            text = str(text).lower()
            text = re.sub(r'http\S+|www\S+|\d+', ' ', text)
            text = text.translate(str.maketrans('', '', string.punctuation))
            return ' '.join(text.split())
        return _simple


# Words that frequently appear in spam messages — used for highlighting
SPAM_KEYWORDS = {
    'free', 'win', 'winner', 'won', 'cash', 'prize', 'claim', 'urgent',
    'call', 'now', 'click', 'offer', 'limited', 'deal', 'money', 'credit',
    'loan', 'discount', 'save', 'exclusive', 'buy', 'earn', 'income',
    'profit', 'reward', 'bonus', 'gift', 'congratulations', 'selected',
    'lucky', 'guaranteed', 'ringtone', 'mobile', 'txt', 'reply', 'stop',
    'service', 'customer', 'account', 'verify', 'confirm', 'password',
}


def classify(pipeline, text: str, preprocess_fn) -> tuple[int, float]:
    """Run one message through the model and return (label, confidence).

    Returns:
        label       — 1 for spam, 0 for legitimate
        confidence  — probability of the predicted class, 0-100
    """
    cleaned = preprocess_fn(text)
    label   = int(pipeline.predict([cleaned])[0])

    # LinearSVC gives a decision score, not a probability.
    # We convert it with a sigmoid so it's always in [0, 1].
    try:
        score = pipeline.decision_function([cleaned])[0]
        conf  = float(1 / (1 + np.exp(-abs(score))))
    except AttributeError:
        proba = pipeline.predict_proba([cleaned])[0]
        conf  = float(max(proba))

    return label, round(conf * 100, 1)


def extract_spam_keywords(text: str) -> list[str]:
    """Return spam-indicator words found in the given text."""
    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    return sorted(set(w for w in words if w in SPAM_KEYWORDS))


def batch_classify(pipeline, texts: pd.Series, preprocess_fn) -> tuple:
    """Classify a series of messages in one go.

    Returns numpy arrays: (predictions, confidences).
    """
    cleaned = texts.apply(preprocess_fn)
    preds   = pipeline.predict(cleaned)

    try:
        scores = pipeline.decision_function(cleaned)
        confs  = 1 / (1 + np.exp(-np.abs(scores)))
    except AttributeError:
        proba = pipeline.predict_proba(cleaned)
        confs = np.max(proba, axis=1)

    return preds, confs


# Load resources (cached across reruns)
payload       = load_model()
preprocess_fn = load_preprocessor()
model_ready   = payload is not None

if model_ready:
    pipeline    = payload['pipeline']
    model_name  = payload['model_name']
    metrics     = payload['metrics']
    all_results = payload.get('results_all', {})
else:
    pipeline = model_name = metrics = all_results = None


# ---------------------------------------------------------------------------
# Sidebar (Defined at top to capture selected Theme and Page early)
# ---------------------------------------------------------------------------
with st.sidebar:

    # Brand
    st.markdown("""
    <div class="brand">
      <div class="brand-icon">SS</div>
      <div class="brand-text">
        <div class="brand-name">SpamShield</div>
        <div class="brand-tagline">Email Classification System</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Navigation
    st.markdown("<div class='nav-label'>Navigation</div>", unsafe_allow_html=True)
    page = st.radio(
        label="page",
        options=["Classify Message", "Batch Analysis", "Model Report"],
        label_visibility="hidden",
    )

    # Theme selection
    st.markdown("<div class='nav-label' style='margin-top:16px;'>Theme Mode</div>", unsafe_allow_html=True)
    theme = st.selectbox(
        label="theme",
        options=["Dark Neomorphism", "Light Neomorphism"],
        label_visibility="collapsed",
    )

    st.markdown("<hr class='sep'>", unsafe_allow_html=True)

    # Active model summary
    if model_ready:
        st.markdown("<div class='nav-label'>Active Model</div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div style='font-size:0.82rem; font-weight:600; margin-bottom:6px;'>
            {model_name}
        </div>
        <div style='font-size:0.75rem; line-height:1.8; opacity:0.8;'>
            Accuracy &nbsp; <span>{metrics['Accuracy']*100:.2f}%</span><br>
            F1 Score &nbsp;&nbsp; <span>{metrics['F1 Score']*100:.2f}%</span><br>
            ROC-AUC &nbsp; <span>{metrics['ROC-AUC']*100:.2f}%</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style='font-size:0.80rem; color:#f87171; line-height:1.6;'>
            No model loaded.<br>
            Run <code>train.py</code> first.
        </div>
        """, unsafe_allow_html=True)

    # Footer
    st.markdown("""
    <div class='sidebar-footer'>
        Dataset: UCI SMS Spam Collection<br>
        5,169 messages &nbsp;|&nbsp; Python 3.13<br>
        scikit-learn &nbsp;|&nbsp; NLTK &nbsp;|&nbsp; TF-IDF
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Visual Design — CSS styles based on theme
# ---------------------------------------------------------------------------
if theme == "Dark Neomorphism":
    st.markdown("""
    <style>
    /* ── Fonts & Reset ────────────────────────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    *, *::before, *::after { box-sizing: border-box; }

    html, body, [class*="css"] {
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
        color: #dce6f0;
    }

    /* ── App shell ────────────────────────────────────────────────────────────── */
    .stApp {
        background: #171c28;
        min-height: 100vh;
    }

    /* ── Sidebar ──────────────────────────────────────────────────────────────── */
    [data-testid="stSidebar"] {
        background: #131722 !important;
        border-right: none !important;
        box-shadow: inset -4px 0 10px #090b0f;
    }
    [data-testid="stSidebar"] * { color: #c5d3e8 !important; }

    /* ── Brand block ──────────────────────────────────────────────────────────── */
    .brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 20px 0 18px 0;
        border-bottom: 2px solid #0e1119;
        box-shadow: 0 1px 0 #202737;
        margin-bottom: 24px;
    }
    .brand-icon {
        width: 38px;
        height: 38px;
        background: linear-gradient(135deg, #3b82f6, #6366f1);
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 16px;
        font-weight: 800;
        color: #fff;
        box-shadow: 3px 3px 6px #090b0f, -3px -3px 6px #202737;
        flex-shrink: 0;
    }
    .brand-text { line-height: 1.2; }
    .brand-name {
        font-size: 1rem;
        font-weight: 700;
        color: #e8f0fe !important;
        letter-spacing: 0.01em;
    }
    .brand-tagline {
        font-size: 0.70rem;
        color: #5a7090 !important;
        margin-top: 2px;
    }

    /* ── Nav label ────────────────────────────────────────────────────────────── */
    .nav-label {
        font-size: 0.68rem;
        font-weight: 700;
        color: #4a5c78 !important;
        letter-spacing: 0.10em;
        text-transform: uppercase;
        margin-bottom: 10px;
    }

    /* ── Sidebar Navigation Tabs ──────────────────────────────────────────────── */
    div[data-testid="stRadio"] label {
        background: #171c28 !important;
        box-shadow: 4px 4px 8px #0e1119, -4px -4px 8px #202737 !important;
        border-radius: 12px !important;
        padding: 12px 18px !important;
        margin-bottom: 12px !important;
        color: #a0aec0 !important;
        transition: all 0.25s cubic-bezier(0.165, 0.84, 0.44, 1) !important;
        border: none !important;
        display: flex !important;
        align-items: center !important;
        cursor: pointer !important;
    }
    div[data-testid="stRadio"] label:hover {
        color: #ffffff !important;
        transform: translateY(-1px) !important;
        box-shadow: 6px 6px 12px #0a0c12, -6px -6px 12px #242c3e !important;
    }
    div[data-testid="stRadio"] label:has(input:checked) {
        background: #171c28 !important;
        box-shadow: inset 4px 4px 8px #0e1119, inset -4px -4px 8px #202737 !important;
        color: #60a5fa !important;
        font-weight: 700 !important;
        transform: translateY(0) !important;
    }
    div[data-testid="stRadio"] label div[class*="StyledRadio"] {
        display: none !important;
    }
    div[data-testid="stRadio"] label div[data-testid="stMarkdownContainer"] {
        margin-left: 0 !important;
    }

    /* ── Sidebar footer ───────────────────────────────────────────────────────── */
    .sidebar-footer {
        font-size: 0.70rem;
        color: #4a5c78 !important;
        line-height: 1.7;
        padding-top: 18px;
        border-top: 2px solid #0e1119;
        box-shadow: 0 -1px 0 #202737;
    }

    /* ── Page header ──────────────────────────────────────────────────────────── */
    .page-header {
        margin-bottom: 32px;
    }
    .page-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #f0f6ff;
        letter-spacing: -0.03em;
        line-height: 1.2;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3);
    }
    .page-subtitle {
        font-size: 0.90rem;
        color: #64748b;
        margin-top: 8px;
        line-height: 1.6;
    }

    /* ── Section label ────────────────────────────────────────────────────────── */
    .label {
        font-size: 0.70rem;
        font-weight: 700;
        color: #5a7090;
        letter-spacing: 0.10em;
        text-transform: uppercase;
        margin-bottom: 12px;
    }

    /* ── Engraved Separator ────────────────────────────────────────────────────── */
    .sep {
        border: none !important;
        height: 2px !important;
        background: linear-gradient(90deg, transparent, #0e1119 15%, #202737 50%, #0e1119 85%, transparent) !important;
        margin: 28px 0 !important;
    }

    /* ── Neomorphic Card (Flat convex default state) ──────────────────────────── */
    .card {
        background: #171c28;
        border: none !important;
        border-radius: 16px !important;
        box-shadow: 8px 8px 16px #0e1119, -8px -8px 16px #202737;
        padding: 24px 26px;
        transition: all 0.4s cubic-bezier(0.165, 0.84, 0.44, 1);
        transform-style: preserve-3d;
        perspective: 1000px;
    }
    .card + .card { margin-top: 16px; }

    /* 3D card tilt & lift effect on hover */
    .card:hover {
        transform: translateY(-4px) rotateX(3deg) rotateY(-3deg);
        box-shadow: 14px 14px 28px #0b0d13, -14px -14px 28px #232b3d;
    }

    /* ── Verdict Badge ────────────────────────────────────────────────────────── */
    .badge {
        display: inline-block;
        font-size: 0.70rem;
        font-weight: 800;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        padding: 5px 14px;
        border-radius: 20px;
        margin-bottom: 12px;
    }
    .badge-spam {
        background: #171c28;
        box-shadow: inset 3px 3px 6px #0e1119, inset -3px -3px 6px #202737;
        color: #f87171;
        text-shadow: 0 0 8px rgba(248, 113, 113, 0.3);
    }
    .badge-safe {
        background: #171c28;
        box-shadow: inset 3px 3px 6px #0e1119, inset -3px -3px 6px #202737;
        color: #34d399;
        text-shadow: 0 0 8px rgba(52, 211, 153, 0.3);
    }

    /* ── Verdict Heading ──────────────────────────────────────────────────────── */
    .verdict-heading {
        font-size: 1.4rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 8px 0;
    }
    .verdict-heading-spam { color: #f87171; }
    .verdict-heading-safe { color: #34d399; }

    /* ── Verdict Description ──────────────────────────────────────────────────── */
    .verdict-desc {
        font-size: 0.88rem;
        color: #64748b;
        line-height: 1.6;
    }

    /* ── Result Card Highlighted Borders ──────────────────────────────────────── */
    .card-spam { border-left: 4px solid rgba(239, 68, 68, 0.6) !important; }
    .card-safe { border-left: 4px solid rgba(16, 185, 129, 0.6) !important; }

    /* ── Neomorphic Confidence Bar ────────────────────────────────────────────── */
    .conf-wrap {
        margin-top: 22px;
    }
    .conf-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.78rem;
        color: #64748b;
        margin-bottom: 8px;
        font-weight: 600;
    }
    .conf-track {
        background: #171c28 !important;
        border-radius: 12px !important;
        height: 10px !important;
        overflow: hidden !important;
        box-shadow: inset 2px 2px 5px #0e1119, inset -2px -2px 5px #202737 !important;
        padding: 1px !important;
    }
    .conf-fill-spam {
        height: 100%;
        border-radius: 12px;
        background: linear-gradient(90deg, #dc2626, #f87171);
        box-shadow: 0 0 8px rgba(239, 68, 68, 0.5);
    }
    .conf-fill-safe {
        height: 100%;
        border-radius: 12px;
        background: linear-gradient(90deg, #059669, #34d399);
        box-shadow: 0 0 8px rgba(16, 185, 129, 0.5);
    }

    /* ── Summary Details Table ────────────────────────────────────────────────── */
    .summary-table {
        width: 100%;
        font-size: 0.85rem;
        border-collapse: collapse;
    }
    .summary-table td {
        padding: 10px 0;
        border-bottom: 1px solid #131722;
        box-shadow: 0 1px 0 #202737;
        vertical-align: middle;
    }
    .summary-table tr:last-child td {
        border-bottom: none;
        box-shadow: none;
    }
    .td-label { color: #64748b; font-weight: 500; }
    .td-value { color: #dce6f0; font-weight: 600; text-align: right; }

    /* ── Keyword tags ─────────────────────────────────────────────────────────── */
    .kw-tag {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 600;
        color: #f87171;
        background: rgba(239, 68, 68, 0.06);
        border: 1px solid rgba(239, 68, 68, 0.25);
        border-radius: 6px;
        padding: 4px 10px;
        margin: 3px 4px 3px 0;
        box-shadow: 2px 2px 4px rgba(0, 0, 0, 0.2);
    }

    /* ── Neomorphic Buttons (Regular) ─────────────────────────────────────────── */
    .stButton > button {
        background: #171c28 !important;
        color: #a0aec0 !important;
        border: none !important;
        border-radius: 12px !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        padding: 10px 18px !important;
        box-shadow: 5px 5px 10px #0e1119, -5px -5px 10px #202737 !important;
        transition: all 0.25s cubic-bezier(0.165, 0.84, 0.44, 1) !important;
    }
    .stButton > button:hover {
        color: #ffffff !important;
        transform: translateY(-2px) !important;
        box-shadow: 7px 7px 14px #0b0d13, -7px -7px 14px #232b3d !important;
    }
    .stButton > button:active {
        transform: translateY(0) !important;
        box-shadow: inset 4px 4px 8px #0e1119, inset -4px -4px 8px #202737 !important;
    }

    /* ── Primary Action Button ────────────────────────────────────────────────── */
    .stButton [data-testid="baseButton-primary"] {
        background: linear-gradient(135deg, #3b82f6, #6366f1) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        font-size: 0.90rem !important;
        padding: 10px 22px !important;
        box-shadow: 5px 5px 10px #0e1119, -5px -5px 10px #202737, 0 0 12px rgba(99, 102, 241, 0.25) !important;
        transition: all 0.3s cubic-bezier(0.165, 0.84, 0.44, 1) !important;
    }
    .stButton [data-testid="baseButton-primary"]:hover {
        box-shadow: 7px 7px 14px #0b0d13, -7px -7px 14px #232b3d, 0 0 20px rgba(99, 102, 241, 0.5) !important;
        transform: translateY(-2px) !important;
    }
    .stButton [data-testid="baseButton-primary"]:active {
        transform: translateY(0) !important;
        box-shadow: inset 4px 4px 8px #0e1119, inset -4px -4px 8px #202737 !important;
    }

    /* ── Metric Card ──────────────────────────────────────────────────────────── */
    .metric-card {
        background: #171c28;
        border: none !important;
        border-radius: 16px !important;
        box-shadow: 6px 6px 12px #0e1119, -6px -6px 12px #202737;
        padding: 20px 22px;
        transition: all 0.4s cubic-bezier(0.165, 0.84, 0.44, 1);
        transform-style: preserve-3d;
        perspective: 1000px;
    }
    .metric-card:hover {
        transform: translateY(-3px) rotateX(2deg) rotateY(-2deg);
        box-shadow: 10px 10px 20px #0b0d13, -10px -10px 20px #232b3d;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #60a5fa;
        letter-spacing: -0.03em;
        line-height: 1.1;
        text-shadow: 1px 1px 2px #0e1119;
    }
    .metric-value-warn { color: #f87171; }
    .metric-value-ok   { color: #34d399; }
    .metric-label {
        font-size: 0.72rem;
        font-weight: 600;
        color: #5a7090;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 8px;
    }

    /* ── Concave Input Box (Neomorphic Inset) ─────────────────────────────────── */
    textarea {
        background: #171c28 !important;
        border: none !important;
        border-radius: 14px !important;
        color: #dce6f0 !important;
        box-shadow: inset 5px 5px 10px #0e1119, inset -5px -5px 10px #202737 !important;
        padding: 16px !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.90rem !important;
        line-height: 1.65 !important;
        transition: all 0.3s cubic-bezier(0.165, 0.84, 0.44, 1) !important;
    }
    textarea:focus {
        box-shadow: inset 3px 3px 6px #0e1119, inset -3px -3px 6px #202737, 0 0 0 2px rgba(37, 99, 235, 0.4) !important;
        outline: none !important;
    }

    /* ── File Uploader ────────────────────────────────────────────────────────── */
    [data-testid="stFileUploader"] {
        background: #171c28;
        border: none !important;
        border-radius: 14px;
        box-shadow: inset 4px 4px 8px #0e1119, inset -4px -4px 8px #202737;
        padding: 20px;
    }

    /* ── Selectbox Override ───────────────────────────────────────────────────── */
    div[data-testid="stSelectbox"] > div {
        background: #171c28 !important;
        border: none !important;
        border-radius: 12px !important;
        box-shadow: 4px 4px 8px #0e1119, -4px -4px 8px #202737 !important;
    }
    div[data-testid="stSelectbox"] * {
        color: #dce6f0 !important;
    }
    /* Style the dropdown list popup container too */
    div[data-baseweb="popover"] {
        background: #171c28 !important;
        box-shadow: 8px 8px 16px #090b0f, -8px -8px 16px #202737 !important;
        border-radius: 12px !important;
    }
    div[data-baseweb="popover"] ul {
        background: #171c28 !important;
        color: #dce6f0 !important;
    }
    div[data-baseweb="popover"] li {
        background: #171c28 !important;
        color: #dce6f0 !important;
    }
    div[data-baseweb="popover"] li:hover {
        background: #202737 !important;
        color: #60a5fa !important;
    }

    /* ── Dataframe ────────────────────────────────────────────────────────────── */
    .stDataFrame {
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 6px 6px 12px #0e1119, -6px -6px 12px #202737;
    }

    /* ── Download Button ──────────────────────────────────────────────────────── */
    [data-testid="stDownloadButton"] button {
        background: #171c28 !important;
        border: none !important;
        color: #a0aec0 !important;
        font-size: 0.82rem !important;
        border-radius: 10px !important;
        box-shadow: 4px 4px 8px #0e1119, -4px -4px 8px #202737 !important;
    }
    [data-testid="stDownloadButton"] button:hover {
        color: #ffffff !important;
        box-shadow: 6px 6px 12px #0b0d13, -6px -6px 12px #232b3d !important;
    }

    /* ── Radio Navigation ─────────────────────────────────────────────────────── */
    .stRadio > label { display: none; }
    .stRadio div[role="radio"] { padding: 8px 0; }

    /* ── Scrollbar ────────────────────────────────────────────────────────────── */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: #0e1119; border-radius: 4px; }
    ::-webkit-scrollbar-thumb:hover { background: #3b82f6; }

    /* ── Hardware Accelerated 3D Entry Animation ──────────────────────────────── */
    @keyframes flipIn {
        0% {
            transform: perspective(1000px) rotateX(-20deg) translateY(20px);
            opacity: 0;
        }
        100% {
            transform: perspective(1000px) rotateX(0deg) translateY(0deg);
            opacity: 1;
        }
    }
    .animate-3d-entry {
        animation: flipIn 0.65s cubic-bezier(0.165, 0.84, 0.44, 1) forwards;
    }
    </style>
    """, unsafe_allow_html=True)
else:
    # Render Light Neomorphism (High legibility overrides)
    st.markdown("""
    <style>
    /* ── Fonts & Reset ────────────────────────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    *, *::before, *::after { box-sizing: border-box; }

    html, body, [class*="css"] {
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
        color: #1e293b;
    }

    /* ── App shell ────────────────────────────────────────────────────────────── */
    .stApp {
        background: #e0e5ec;
        min-height: 100vh;
    }

    /* ── Sidebar ──────────────────────────────────────────────────────────────── */
    [data-testid="stSidebar"] {
        background: #d1d9e6 !important;
        border-right: none !important;
        box-shadow: inset -4px 0 10px #b8c4d9;
    }
    
    /* Strict color overrides for all sidebar elements to guarantee legibility */
    [data-testid="stSidebar"] *, 
    [data-testid="stSidebar"] p, 
    [data-testid="stSidebar"] span, 
    [data-testid="stSidebar"] div {
        color: #1e293b !important;
    }

    /* ── Brand block ──────────────────────────────────────────────────────────── */
    .brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 20px 0 18px 0;
        border-bottom: 2px solid #b8c4d9;
        box-shadow: 0 1px 0 #ffffff;
        margin-bottom: 24px;
    }
    .brand-icon {
        width: 38px;
        height: 38px;
        background: linear-gradient(135deg, #3b82f6, #6366f1);
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 16px;
        font-weight: 800;
        color: #fff !important;
        box-shadow: 3px 3px 6px #a3b1c6, -3px -3px 6px #ffffff;
        flex-shrink: 0;
    }
    .brand-icon * {
        color: #ffffff !important;
    }
    .brand-text { line-height: 1.2; }
    .brand-name {
        font-size: 1rem;
        font-weight: 700;
        color: #1e293b !important;
        letter-spacing: 0.01em;
    }
    .brand-tagline {
        font-size: 0.70rem;
        color: #475569 !important;
        margin-top: 2px;
    }

    /* ── Nav label ────────────────────────────────────────────────────────────── */
    .nav-label {
        font-size: 0.68rem;
        font-weight: 700;
        color: #475569 !important;
        letter-spacing: 0.10em;
        text-transform: uppercase;
        margin-bottom: 10px;
    }

    /* ── Sidebar Navigation Tabs ──────────────────────────────────────────────── */
    div[data-testid="stRadio"] label {
        background: #e0e5ec !important;
        box-shadow: 4px 4px 8px #a3b1c6, -4px -4px 8px #ffffff !important;
        border-radius: 12px !important;
        padding: 12px 18px !important;
        margin-bottom: 12px !important;
        color: #1e293b !important;
        transition: all 0.25s cubic-bezier(0.165, 0.84, 0.44, 1) !important;
        border: none !important;
        display: flex !important;
        align-items: center !important;
        cursor: pointer !important;
    }
    div[data-testid="stRadio"] label:hover {
        color: #3b82f6 !important;
        transform: translateY(-1px) !important;
        box-shadow: 6px 6px 12px #b8c4d9, -6px -6px 12px #ffffff !important;
    }
    div[data-testid="stRadio"] label:has(input:checked) {
        background: #e0e5ec !important;
        box-shadow: inset 4px 4px 8px #a3b1c6, inset -4px -4px 8px #ffffff !important;
        color: #3b82f6 !important;
        font-weight: 700 !important;
        transform: translateY(0) !important;
    }
    div[data-testid="stRadio"] label div[class*="StyledRadio"] {
        display: none !important;
    }
    div[data-testid="stRadio"] label div[data-testid="stMarkdownContainer"] {
        margin-left: 0 !important;
    }
    div[data-testid="stRadio"] label div[data-testid="stMarkdownContainer"] * {
        color: inherit !important;
    }

    /* ── Sidebar footer ───────────────────────────────────────────────────────── */
    .sidebar-footer {
        font-size: 0.70rem;
        color: #475569 !important;
        line-height: 1.7;
        padding-top: 18px;
        border-top: 2px solid #b8c4d9;
        box-shadow: 0 -1px 0 #ffffff;
    }
    .sidebar-footer * {
        color: #475569 !important;
    }

    /* ── Page header ──────────────────────────────────────────────────────────── */
    .page-header {
        margin-bottom: 32px;
    }
    .page-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #1e293b;
        letter-spacing: -0.03em;
        line-height: 1.2;
        text-shadow: 1px 1px 2px rgba(255, 255, 255, 0.5);
    }
    .page-subtitle {
        font-size: 0.90rem;
        color: #475569;
        margin-top: 8px;
        line-height: 1.6;
    }

    /* ── Section label ────────────────────────────────────────────────────────── */
    .label {
        font-size: 0.70rem;
        font-weight: 700;
        color: #475569;
        letter-spacing: 0.10em;
        text-transform: uppercase;
        margin-bottom: 12px;
    }

    /* ── Engraved Separator ────────────────────────────────────────────────────── */
    .sep {
        border: none !important;
        height: 2px !important;
        background: linear-gradient(90deg, transparent, #a3b1c6 15%, #ffffff 50%, #a3b1c6 85%, transparent) !important;
        margin: 28px 0 !important;
    }

    /* ── Neomorphic Card (Flat convex default state) ──────────────────────────── */
    .card {
        background: #e0e5ec;
        border: none !important;
        border-radius: 16px !important;
        box-shadow: 8px 8px 16px #a3b1c6, -8px -8px 16px #ffffff;
        padding: 24px 26px;
        transition: all 0.4s cubic-bezier(0.165, 0.84, 0.44, 1);
        transform-style: preserve-3d;
        perspective: 1000px;
        color: #1e293b !important;
    }
    .card + .card { margin-top: 16px; }

    /* 3D card tilt & lift effect on hover */
    .card:hover {
        transform: translateY(-4px) rotateX(3deg) rotateY(-3deg);
        box-shadow: 14px 14px 28px #b8c4d9, -14px -14px 28px #ffffff;
    }

    /* ── Verdict Badge ────────────────────────────────────────────────────────── */
    .badge {
        display: inline-block;
        font-size: 0.70rem;
        font-weight: 800;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        padding: 5px 14px;
        border-radius: 20px;
        margin-bottom: 12px;
    }
    .badge-spam {
        background: #e0e5ec;
        box-shadow: inset 3px 3px 6px #a3b1c6, inset -3px -3px 6px #ffffff;
        color: #dc2626;
        text-shadow: 0 0 8px rgba(220, 38, 38, 0.2);
    }
    .badge-safe {
        background: #e0e5ec;
        box-shadow: inset 3px 3px 6px #a3b1c6, inset -3px -3px 6px #ffffff;
        color: #10b981;
        text-shadow: 0 0 8px rgba(16, 185, 129, 0.2);
    }

    /* ── Verdict Heading ──────────────────────────────────────────────────────── */
    .verdict-heading {
        font-size: 1.4rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 8px 0;
    }
    .verdict-heading-spam { color: #dc2626; }
    .verdict-heading-safe { color: #10b981; }

    /* ── Verdict Description ──────────────────────────────────────────────────── */
    .verdict-desc {
        font-size: 0.88rem;
        color: #475569;
        line-height: 1.6;
    }

    /* ── Result Card Highlighted Borders ──────────────────────────────────────── */
    .card-spam { border-left: 4px solid rgba(220, 38, 38, 0.7) !important; }
    .card-safe { border-left: 4px solid rgba(16, 185, 129, 0.7) !important; }

    /* ── Neomorphic Confidence Bar ────────────────────────────────────────────── */
    .conf-wrap {
        margin-top: 22px;
    }
    .conf-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.78rem;
        color: #475569;
        margin-bottom: 8px;
        font-weight: 600;
    }
    .conf-track {
        background: #e0e5ec !important;
        border-radius: 12px !important;
        height: 10px !important;
        overflow: hidden !important;
        box-shadow: inset 2px 2px 5px #a3b1c6, inset -2px -2px 5px #ffffff !important;
        padding: 1px !important;
    }
    .conf-fill-spam {
        height: 100%;
        border-radius: 12px;
        background: linear-gradient(90deg, #dc2626, #f87171);
        box-shadow: 0 0 8px rgba(220, 38, 38, 0.4);
    }
    .conf-fill-safe {
        height: 100%;
        border-radius: 12px;
        background: linear-gradient(90deg, #059669, #34d399);
        box-shadow: 0 0 8px rgba(16, 185, 129, 0.4);
    }

    /* ── Summary Details Table ────────────────────────────────────────────────── */
    .summary-table {
        width: 100%;
        font-size: 0.85rem;
        border-collapse: collapse;
    }
    .summary-table td {
        padding: 10px 0;
        border-bottom: 1px solid #d1d9e6;
        box-shadow: 0 1px 0 #ffffff;
        vertical-align: middle;
    }
    .summary-table tr:last-child td {
        border-bottom: none;
        box-shadow: none;
    }
    .td-label { color: #475569; font-weight: 500; }
    .td-value { color: #1e293b; font-weight: 600; text-align: right; }

    /* ── Keyword tags ─────────────────────────────────────────────────────────── */
    .kw-tag {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 600;
        color: #dc2626;
        background: rgba(220, 38, 38, 0.05);
        border: 1px solid rgba(220, 38, 38, 0.2);
        border-radius: 6px;
        padding: 4px 10px;
        margin: 3px 4px 3px 0;
        box-shadow: 2px 2px 4px rgba(0, 0, 0, 0.08);
    }

    /* ── Neomorphic Buttons (Regular) ─────────────────────────────────────────── */
    .stButton > button {
        background: #e0e5ec !important;
        color: #1e293b !important; /* Fixed: High contrast text */
        border: none !important;
        border-radius: 12px !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        padding: 10px 18px !important;
        box-shadow: 5px 5px 10px #a3b1c6, -5px -5px 10px #ffffff !important;
        transition: all 0.25s cubic-bezier(0.165, 0.84, 0.44, 1) !important;
    }
    .stButton > button:hover {
        color: #3b82f6 !important;
        transform: translateY(-2px) !important;
        box-shadow: 7px 7px 14px #b8c4d9, -7px -7px 14px #ffffff !important;
    }
    .stButton > button:active {
        transform: translateY(0) !important;
        box-shadow: inset 4px 4px 8px #a3b1c6, inset -4px -4px 8px #ffffff !important;
    }

    /* ── Primary Action Button ────────────────────────────────────────────────── */
    .stButton [data-testid="baseButton-primary"] {
        background: linear-gradient(135deg, #3b82f6, #6366f1) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        font-size: 0.90rem !important;
        padding: 10px 22px !important;
        box-shadow: 5px 5px 10px #a3b1c6, -5px -5px 10px #ffffff, 0 0 12px rgba(99, 102, 241, 0.2) !important;
        transition: all 0.3s cubic-bezier(0.165, 0.84, 0.44, 1) !important;
    }
    .stButton [data-testid="baseButton-primary"]:hover {
        box-shadow: 7px 7px 14px #b8c4d9, -7px -7px 14px #ffffff, 0 0 20px rgba(99, 102, 241, 0.45) !important;
        transform: translateY(-2px) !important;
    }
    .stButton [data-testid="baseButton-primary"]:active {
        transform: translateY(0) !important;
        box-shadow: inset 4px 4px 8px #a3b1c6, inset -4px -4px 8px #ffffff !important;
    }

    /* ── Metric Card ──────────────────────────────────────────────────────────── */
    .metric-card {
        background: #e0e5ec;
        border: none !important;
        border-radius: 16px !important;
        box-shadow: 6px 6px 12px #a3b1c6, -6px -6px 12px #ffffff;
        padding: 20px 22px;
        transition: all 0.4s cubic-bezier(0.165, 0.84, 0.44, 1);
        transform-style: preserve-3d;
        perspective: 1000px;
        color: #1e293b !important;
    }
    .metric-card:hover {
        transform: translateY(-3px) rotateX(2deg) rotateY(-2deg);
        box-shadow: 10px 10px 20px #b8c4d9, -10px -10px 20px #ffffff;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #3b82f6;
        letter-spacing: -0.03em;
        line-height: 1.1;
        text-shadow: 1px 1px 1px rgba(255, 255, 255, 0.8);
    }
    .metric-value-warn { color: #dc2626; }
    .metric-value-ok   { color: #10b981; }
    .metric-label {
        font-size: 0.72rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 8px;
    }

    /* ── Concave Input Box (Neomorphic Inset) ─────────────────────────────────── */
    textarea {
        background: #e0e5ec !important;
        border: none !important;
        border-radius: 14px !important;
        color: #1e293b !important; /* Fixed: High contrast text */
        box-shadow: inset 5px 5px 10px #a3b1c6, inset -5px -5px 10px #ffffff !important;
        padding: 16px !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.90rem !important;
        line-height: 1.65 !important;
        transition: all 0.3s cubic-bezier(0.165, 0.84, 0.44, 1) !important;
    }
    textarea:focus {
        box-shadow: inset 3px 3px 6px #a3b1c6, inset -3px -3px 6px #ffffff, 0 0 0 2px rgba(37, 99, 235, 0.3) !important;
        outline: none !important;
    }
    /* Fixed: High contrast placeholder text */
    textarea::placeholder {
        color: #64748b !important;
        opacity: 1 !important;
    }

    /* ── File Uploader ────────────────────────────────────────────────────────── */
    [data-testid="stFileUploader"] {
        background: #e0e5ec;
        border: none !important;
        border-radius: 14px;
        box-shadow: inset 4px 4px 8px #a3b1c6, inset -4px -4px 8px #ffffff;
        padding: 20px;
    }
    [data-testid="stFileUploader"] * {
        color: #1e293b !important;
    }

    /* ── Selectbox Override (Fixed: High contrast selectboxes & dropdowns) ────── */
    div[data-testid="stSelectbox"] > div {
        background: #e0e5ec !important;
        border: none !important;
        border-radius: 12px !important;
        box-shadow: 4px 4px 8px #a3b1c6, -4px -4px 8px #ffffff !important;
    }
    div[data-testid="stSelectbox"] * {
        color: #1e293b !important;
    }
    /* Style the dropdown list popup container */
    div[data-baseweb="popover"] {
        background: #e0e5ec !important;
        box-shadow: 8px 8px 16px #a3b1c6, -8px -8px 16px #ffffff !important;
        border-radius: 12px !important;
    }
    div[data-baseweb="popover"] ul {
        background: #e0e5ec !important;
        color: #1e293b !important;
    }
    div[data-baseweb="popover"] li {
        background: #e0e5ec !important;
        color: #1e293b !important;
    }
    div[data-baseweb="popover"] li:hover {
        background: #d1d9e6 !important;
        color: #3b82f6 !important;
    }

    /* ── Dataframe ────────────────────────────────────────────────────────────── */
    .stDataFrame {
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 6px 6px 12px #a3b1c6, -6px -6px 12px #ffffff;
    }

    /* ── Download Button ──────────────────────────────────────────────────────── */
    [data-testid="stDownloadButton"] button {
        background: #e0e5ec !important;
        border: none !important;
        color: #1e293b !important;
        font-size: 0.82rem !important;
        border-radius: 10px !important;
        box-shadow: 4px 4px 8px #a3b1c6, -4px -4px 8px #ffffff !important;
    }
    [data-testid="stDownloadButton"] button:hover {
        color: #3b82f6 !important;
        box-shadow: 6px 6px 12px #b8c4d9, -6px -6px 12px #ffffff !important;
    }

    /* ── Radio Navigation ─────────────────────────────────────────────────────── */
    .stRadio > label { display: none; }
    .stRadio div[role="radio"] { padding: 8px 0; }

    /* ── Scrollbar ────────────────────────────────────────────────────────────── */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: #c5d3e8; border-radius: 4px; }
    ::-webkit-scrollbar-thumb:hover { background: #3b82f6; }

    /* ── Hardware Accelerated 3D Entry Animation ──────────────────────────────── */
    @keyframes flipIn {
        0% {
            transform: perspective(1000px) rotateX(-20deg) translateY(20px);
            opacity: 0;
        }
        100% {
            transform: perspective(1000px) rotateX(0deg) translateY(0deg);
            opacity: 1;
        }
    }
    .animate-3d-entry {
        animation: flipIn 0.65s cubic-bezier(0.165, 0.84, 0.44, 1) forwards;
    }
    </style>
    """, unsafe_allow_html=True)


# ===========================================================================
# PAGE 1 — Classify Message
# ===========================================================================
if page == "Classify Message":

    st.markdown("""
    <div class='page-header'>
        <div class='page-title'>Classify a Message</div>
        <div class='page-subtitle'>
            Paste any email or SMS message below. The model will determine
            whether it is spam or a legitimate message.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if not model_ready:
        st.error(
            "No trained model was found. "
            "Please run `python train.py` to train and save the model, then refresh this page."
        )
        st.stop()

    # Quick-load sample messages
    st.markdown("<div class='label'>Quick Load</div>", unsafe_allow_html=True)
    c1, c2, _ = st.columns([1, 1.2, 3])
    with c1:
        spam_btn = st.button("Spam sample")
    with c2:
        ham_btn = st.button("Legitimate sample")

    if spam_btn:
        st.session_state["msg"] = (
            "URGENT! You have won a guaranteed 1000 GBP prize. "
            "Call FREE on 08081571756 now to claim your reward. "
            "Offer expires in 24 hours. Reply STOP to opt out."
        )
    if ham_btn:
        st.session_state["msg"] = (
            "Hey, just checking if you are free this Saturday for lunch. "
            "We were thinking of trying that new place on Baker Street. Let me know!"
        )

    st.markdown("<hr class='sep'>", unsafe_allow_html=True)

    # Message input
    st.markdown("<div class='label'>Message</div>", unsafe_allow_html=True)
    message = st.text_area(
        label="msg_input",
        label_visibility="hidden",
        placeholder="Type or paste your message here...",
        height=140,
        key="msg",
        value=st.session_state.get("msg", ""),
    )

    col_btn, _ = st.columns([1, 5])
    with col_btn:
        run = st.button("Classify", type="primary", use_container_width=True)

    # Classification result
    if run:
        if not message.strip():
            st.warning("Please enter a message before clicking Classify.")
        else:
            with st.spinner("Analysing..."):
                label, conf = classify(pipeline, message, preprocess_fn)
            keywords = extract_spam_keywords(message)

            st.markdown("<hr class='sep'>", unsafe_allow_html=True)
            st.markdown("<div class='label'>Result</div>", unsafe_allow_html=True)

            res_col, meta_col = st.columns([3, 2], gap="large")

            # ── Left: verdict card ───────────────────────────────────────────
            with res_col:
                if label == 1:
                    bar_class    = "conf-fill-spam"
                    card_class   = "card card-spam"
                    badge_class  = "badge badge-spam"
                    badge_text   = "SPAM"
                    head_class   = "verdict-heading verdict-heading-spam"
                    head_text    = "Spam Detected"
                    desc_text    = (
                        "This message exhibits patterns consistent with spam. "
                        "It likely contains unsolicited promotional content or a scam."
                    )
                else:
                    bar_class    = "conf-fill-safe"
                    card_class   = "card card-safe"
                    badge_class  = "badge badge-safe"
                    badge_text   = "LEGITIMATE"
                    head_class   = "verdict-heading verdict-heading-safe"
                    head_text    = "Legitimate Message"
                    desc_text    = (
                        "No spam patterns were detected. "
                        "This message appears to be genuine."
                    )

                st.markdown(f"""
                <div class='{card_class} animate-3d-entry'>
                    <span class='{badge_class}'>{badge_text}</span>
                    <div class='{head_class}'>{head_text}</div>
                    <div class='verdict-desc'>{desc_text}</div>
                    <div class='conf-wrap'>
                        <div class='conf-header'>
                            <span>Model confidence</span>
                            <span style='font-weight:600;'>{conf}%</span>
                        </div>
                        <div class='conf-track'>
                            <div class='{bar_class}' style='width:{conf}%;'></div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Keyword highlights (only shown for spam)
                if label == 1 and keywords:
                    tags = "".join(f"<span class='kw-tag'>{w}</span>" for w in keywords)
                    st.markdown(f"""
                    <div class='card animate-3d-entry' style='margin-top:12px;'>
                        <div class='label' style='margin-bottom:8px;'>Spam Indicators Found</div>
                        <div>{tags}</div>
                    </div>
                    """, unsafe_allow_html=True)

            # ── Right: summary table ─────────────────────────────────────────
            with meta_col:
                char_count = len(message)
                word_count = len(message.split())
                st.markdown(f"""
                <div class='card animate-3d-entry' style='height:100%;'>
                    <div class='label' style='margin-bottom:10px;'>Details</div>
                    <table class='summary-table'>
                        <tr>
                            <td class='td-label'>Verdict</td>
                            <td class='td-value'>{'SPAM' if label == 1 else 'LEGITIMATE'}</td>
                        </tr>
                        <tr>
                            <td class='td-label'>Confidence</td>
                            <td class='td-value'>{conf}%</td>
                        </tr>
                        <tr>
                            <td class='td-label'>Model</td>
                            <td class='td-value'>{model_name}</td>
                        </tr>
                        <tr>
                            <td class='td-label'>Characters</td>
                            <td class='td-value'>{char_count:,}</td>
                        </tr>
                        <tr>
                            <td class='td-label'>Word count</td>
                            <td class='td-value'>{word_count:,}</td>
                        </tr>
                        <tr>
                            <td class='td-label'>Spam keywords</td>
                            <td class='td-value'>{len(keywords)}</td>
                        </tr>
                    </table>
                </div>
                """, unsafe_allow_html=True)


# ===========================================================================
# PAGE 2 — Batch Analysis
# ===========================================================================
elif page == "Batch Analysis":

    st.markdown("""
    <div class='page-header'>
        <div class='page-title'>Batch Analysis</div>
        <div class='page-subtitle'>
            Upload a CSV file with a column named <strong>text</strong> to classify
            hundreds of messages in seconds and export the results.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if not model_ready:
        st.error("No model found. Please run `python train.py` first.")
        st.stop()

    st.markdown("<div class='label'>Upload File</div>", unsafe_allow_html=True)
    uploaded = st.file_uploader(
        label="CSV upload",
        type=["csv"],
        label_visibility="collapsed",
    )

    if uploaded:
        try:
            df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            st.stop()

        if "text" not in df.columns:
            st.error("The uploaded CSV must contain a column named `text`.")
            st.stop()

        st.markdown("<hr class='sep'>", unsafe_allow_html=True)
        st.markdown(f"""
        <div style='font-size:0.82rem; margin-bottom:16px; opacity:0.85;'>
            Loaded <strong>{len(df):,}</strong> messages
            from <strong>{uploaded.name}</strong>
        </div>
        """, unsafe_allow_html=True)

        with st.spinner(f"Classifying {len(df):,} messages..."):
            preds, confs = batch_classify(pipeline, df["text"], preprocess_fn)

        df["Verdict"]    = ["SPAM" if p == 1 else "LEGITIMATE" for p in preds]
        df["Confidence"] = (confs * 100).round(1).astype(str) + "%"

        spam_n   = int((preds == 1).sum())
        ham_n    = int((preds == 0).sum())
        spam_pct = round(spam_n / len(preds) * 100, 1)

        # Summary metrics
        st.markdown("<div class='label'>Summary</div>", unsafe_allow_html=True)
        cols = st.columns(4)
        metric_data = [
            ("Total Messages", len(df),    "metric-value"),
            ("Spam Detected",  spam_n,     "metric-value metric-value-warn"),
            ("Legitimate",     ham_n,      "metric-value metric-value-ok"),
            ("Spam Rate",      f"{spam_pct}%", "metric-value"),
        ]
        for col, (label, value, cls) in zip(cols, metric_data):
            col.markdown(f"""
            <div class='metric-card animate-3d-entry'>
                <div class='{cls}'>{value:,}</div>
                <div class='metric-label'>{label}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<hr class='sep'>", unsafe_allow_html=True)

        # Results table
        st.markdown("<div class='label'>Results</div>", unsafe_allow_html=True)
        st.dataframe(
            df[["text", "Verdict", "Confidence"]],
            use_container_width=True,
            height=380,
        )

        # Export
        csv_bytes = df[["text", "Verdict", "Confidence"]].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download results as CSV",
            data=csv_bytes,
            file_name="spamshield_results.csv",
            mime="text/csv",
        )


# ===========================================================================
# PAGE 3 — Model Report
# ===========================================================================
elif page == "Model Report":

    st.markdown("""
    <div class='page-header'>
        <div class='page-title'>Model Report</div>
        <div class='page-subtitle'>
            Performance metrics, training configuration, and dataset details
            for the currently deployed classifier.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if not model_ready:
        st.error("No model found. Please run `python train.py` first.")
        st.stop()

    # ── Performance metrics ────────────────────────────────────────────────────
    st.markdown("<div class='label'>Performance on Test Set</div>", unsafe_allow_html=True)
    pcols = st.columns(len(metrics))
    for col, (name, val) in zip(pcols, metrics.items()):
        col.markdown(f"""
        <div class='metric-card animate-3d-entry'>
            <div class='metric-value'>{val*100:.2f}%</div>
            <div class='metric-label'>{name}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr class='sep'>", unsafe_allow_html=True)

    # ── Model comparison ───────────────────────────────────────────────────────
    if all_results:
        st.markdown("<div class='label'>All Models Compared</div>", unsafe_allow_html=True)
        comp = (pd.DataFrame(all_results).T * 100).round(2)
        comp.columns = [c + " (%)" for c in comp.columns]
        comp.index.name = "Model"
        comp = comp.sort_values("F1 Score (%)", ascending=False)
        st.dataframe(comp, use_container_width=True)
        st.markdown("<hr class='sep'>", unsafe_allow_html=True)

    # ── Config tables ──────────────────────────────────────────────────────────
    left, right = st.columns(2, gap="large")

    pipeline_rows = [
        ("Selected model",  model_name),
        ("Vectoriser",      "TF-IDF"),
        ("Max features",    "5,000"),
        ("N-gram range",    "(1, 2) — unigrams + bigrams"),
        ("Sublinear TF",    "Enabled"),
        ("Stemmer",         "Porter Stemmer (NLTK)"),
        ("Stopwords",       "Removed (English)"),
        ("Class balancing", "class_weight = balanced"),
    ]

    dataset_rows = [
        ("Source",          "UCI SMS Spam Collection"),
        ("Total messages",  "5,169  (after deduplication)"),
        ("Spam",            "653  (12.6%)"),
        ("Legitimate",      "4,516  (87.4%)"),
        ("Train / test",    "80% / 20% stratified split"),
        ("Preprocessing",   "Lowercase, URL removal, stemming"),
        ("Framework",       "scikit-learn"),
        ("Python version",  "3.13"),
    ]

    def _table_html(rows):
        rows_html = "".join([
            f"<tr><td class='td-label' style='padding:8px 0;'>{l}</td><td class='td-value' style='padding:8px 0;'>{v}</td></tr>"
            for l, v in rows
        ])
        return f"<table class='summary-table'>{rows_html}</table>"

    with left:
        st.markdown("<div class='label'>Pipeline Configuration</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='card animate-3d-entry'>{_table_html(pipeline_rows)}</div>", unsafe_allow_html=True)

    with right:
        st.markdown("<div class='label'>Dataset Information</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='card animate-3d-entry'>{_table_html(dataset_rows)}</div>", unsafe_allow_html=True)
