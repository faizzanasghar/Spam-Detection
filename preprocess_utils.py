import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

# Download NLTK datasets
for _resource in ["punkt", "punkt_tab", "stopwords"]:
    nltk.download(_resource, quiet=True)

_stemmer   = PorterStemmer()
_stopwords = set(stopwords.words("english"))

def clean_text(text: str) -> str:
    """Strips noise (URLs, numbers, punctuation, spaces) from raw text."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenise_and_stem(text: str) -> str:
    """Tokenizes, removes stopwords, and stems words."""
    tokens = word_tokenize(text)
    meaningful = [
        _stemmer.stem(token)
        for token in tokens
        if token not in _stopwords and len(token) > 2
    ]
    return " ".join(meaningful)

def preprocess(text: str) -> str:
    """Full preprocessing pipeline: clean -> tokenize -> stem."""
    return tokenise_and_stem(clean_text(text))
