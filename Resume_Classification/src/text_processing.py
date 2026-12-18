import re
import nltk
from nltk.corpus import stopwords

def get_stop_words():
    """Load English stopwords, downloading the corpus if it is not present."""
    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))

STOP_WORDS = get_stop_words()

def clean_text(text: str) -> str:
    """Keep preprocessing consistent during model training and prediction."""
    text = (text or "").lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    words = text.split()
    words = [word for word in words if word not in STOP_WORDS and len(word) > 2]
    return " ".join(words)
