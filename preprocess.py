import re

# ---------------------------------------------------------------------------
# NLTK is loaded lazily (on first use) so importing this file is fast and
# works offline. Run `python preprocess.py` once to download the NLTK data.
# ---------------------------------------------------------------------------
_FALLBACK_STOP = set(
    "a an the and or but if of to in on for with is are was were be been it this "
    "that as at by from he she they we you i his her their our your its not no "
    "so than then there these those will would can could has have had do does did".split()
)
_STOP = None
_LEMMA = None
_READY = False


def setup_nltk():
    """Download NLTK data once (call from train.py or run this file directly)."""
    try:
        import nltk
        for pkg in ("stopwords", "wordnet", "omw-1.4"):
            nltk.download(pkg, quiet=True)
    except Exception:
        pass


def _init():
    global _STOP, _LEMMA, _READY
    if _READY:
        return
    for attempt in range(2):
        try:
            from nltk.corpus import stopwords
            from nltk.stem import WordNetLemmatizer
            _STOP = set(stopwords.words("english"))
            _LEMMA = WordNetLemmatizer()
            _LEMMA.lemmatize("tests")
            break
        except Exception:
            if attempt == 0:
                setup_nltk()   # download the data once, then retry
            else:
                _STOP, _LEMMA = _FALLBACK_STOP, None
    _READY = True


# ---------------------------------------------------------------------------
# Dataset-leakage removal.
# In the ISOT dataset almost every REAL article contains "(Reuters)" and a
# CITY dateline, while many FAKE ones contain "Featured image via ..." etc.
# A model can hit ~99% just by learning these tags. We strip them so the model
# has to learn writing style / content instead.
# ---------------------------------------------------------------------------
_DATELINE = re.compile(r"\b[A-Z][A-Z .,'/-]{2,40}\s*\(Reuters\)\s*[-\u2013\u2014]?\s*")  # case-sensitive
_LEAK_PATTERNS = [re.compile(p, re.I) for p in (
    r"\(reuters\)",
    r"\breuters\b",
    r"featured image( via| credit| by)?[^.\n]*",
    r"(image|photo|screenshot|video|photo credit)\s+(via|by|credit)[^.\n]*",
    r"21st century wire",
    r"\bgetty images?\b",
    r"pic\.twitter\.com\S*",
    r"\bcnn\b|\bap\b|\bassociated press\b",
)]


def remove_leakage(text: str) -> str:
    text = _DATELINE.sub(" ", text)
    for pat in _LEAK_PATTERNS:
        text = pat.sub(" ", text)
    return text


def clean_text(text: str, remove_leak: bool = True) -> str:
    """Strip leakage/URLs/HTML/punctuation, lowercase, remove stopwords, lemmatize."""
    _init()
    text = str(text)
    if remove_leak:
        text = remove_leakage(text)
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in text.split() if t not in _STOP and len(t) > 2]
    if _LEMMA:
        tokens = [_LEMMA.lemmatize(t) for t in tokens]
    return " ".join(tokens)


if __name__ == "__main__":
    setup_nltk()
    print("NLTK data ready.")
    print(clean_text("WASHINGTON (Reuters) - The Senate voted on Monday. Featured image via Getty Images"))