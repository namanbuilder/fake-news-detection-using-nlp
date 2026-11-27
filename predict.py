import json
import os
from functools import lru_cache

import joblib

from preprocess import clean_text

MODEL_DIR = "models"
UNCERTAIN_BELOW = 0.60   # confidence under this -> "Uncertain"


def _names() -> dict:
    with open(os.path.join(MODEL_DIR, "model_names.json")) as f:
        return json.load(f)           # {slug: display name}


def list_models() -> list:
    return list(_names().values())


def default_model() -> str:
    with open(os.path.join(MODEL_DIR, "best_model_name.txt")) as f:
        return f.read().strip()


@lru_cache(maxsize=None)
def _load(display_name: str):
    rev = {v: k for k, v in _names().items()}
    return joblib.load(os.path.join(MODEL_DIR, f"{rev[display_name]}.joblib"))


def _label(p_real: float):
    conf = max(p_real, 1 - p_real)
    if conf < UNCERTAIN_BELOW:
        return "Uncertain", conf
    return ("Real" if p_real >= 0.5 else "Fake"), conf


def predict_detail(text: str, model_name: str = None) -> dict:
    """{'label': Real/Fake/Uncertain, 'confidence': 0-1, 'p_real': 0-1}"""
    pipe = _load(model_name or default_model())
    proba = pipe.predict_proba([clean_text(text)])[0]
    p_real = float(proba[list(pipe.classes_).index(1)])
    label, conf = _label(p_real)
    return {"label": label, "confidence": conf, "p_real": p_real}


def predict(text: str, model_name: str = None):
    """Returns (label, confidence 0-1). Kept for backwards compatibility."""
    d = predict_detail(text, model_name)
    return d["label"], d["confidence"]


def predict_batch(texts, model_name: str = None):
    """Returns an array of P(real) for a list of texts."""
    pipe = _load(model_name or default_model())
    cleaned = [clean_text(t) for t in texts]
    return pipe.predict_proba(cleaned)[:, list(pipe.classes_).index(1)]


def explain(text: str, top_n: int = 6):
    """Top words pushing toward Real / Fake (from the Logistic Regression model).
    Returns {'real': [(word, score)], 'fake': [(word, score)]} or None."""
    names = _names()
    for slug_name in ("logistic_regression_tuned", "logistic_regression"):
        if slug_name in names:
            pipe = _load(names[slug_name])
            break
    else:
        return None
    tfidf, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    X = tfidf.transform([clean_text(text)]).tocsr()
    vocab = tfidf.get_feature_names_out()
    scored = [(vocab[i], float(v * clf.coef_[0][i])) for i, v in zip(X.indices, X.data)]
    real = sorted([s for s in scored if s[1] > 0], key=lambda s: -s[1])[:top_n]
    fake = sorted([s for s in scored if s[1] < 0], key=lambda s: s[1])[:top_n]
    return {"real": real, "fake": fake}


if __name__ == "__main__":
    print(predict(input("Enter news text: ")))