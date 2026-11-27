"""
Test the trained model on a DIFFERENT dataset (e.g. WELFake from Kaggle).

Usage:
    python evaluate_external.py data/WELFake_Dataset.csv
    python evaluate_external.py data/WELFake_Dataset.csv --flip     # if labels are reversed

CSV needs a 'text' column, a 'label' column (1 = real, 0 = fake), and optionally 'title'.
NOTE: WELFake's labels are known to be the reverse of this convention, so try --flip
and check which gives sensible results.
"""
import argparse
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from preprocess import clean_text
from predict import _load, default_model

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--flip", action="store_true", help="invert labels (0<->1)")
ap.add_argument("--sample", type=int, default=5000, help="rows to evaluate")
args = ap.parse_args()

df = pd.read_csv(args.csv).dropna(subset=["text", "label"])
title = df["title"].fillna("") if "title" in df.columns else ""
df["content"] = title + " " + df["text"]
df = df.sample(min(args.sample, len(df)), random_state=42)

y = df["label"].astype(int)
if args.flip:
    y = 1 - y

name = default_model()
pipe = _load(name)
pred = pipe.predict(df["content"].apply(clean_text))

acc = accuracy_score(y, pred)
print(f"Model: {name}\nExternal accuracy: {acc:.4f}\n")
print(classification_report(y, pred, target_names=["Fake", "Real"], zero_division=0))
print("Confusion matrix:\n", confusion_matrix(y, pred))

pd.DataFrame([{"Model": name, "Dataset": args.csv, "Rows": len(df), "Accuracy": round(acc, 4)}]) \
    .to_csv("results/external_eval.csv", index=False)