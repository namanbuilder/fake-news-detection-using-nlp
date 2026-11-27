"""
Train and compare NLP models for fake news detection.

Dataset: ISOT "Fake and Real News Dataset" (Kaggle) -> put True.csv and Fake.csv in ./data

Usage:
    python train.py                 # full run (5-fold CV + GridSearch)
    python train.py --folds 0       # skip cross-validation (faster)
    python train.py --leak-demo     # also compare accuracy with/without leakage removal
"""
import os
import re
import json
import argparse
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix,
                             classification_report, roc_auc_score, roc_curve)
from preprocess import clean_text, setup_nltk

SEED = 42
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def load_data():
    if os.path.exists("data/True.csv") and os.path.exists("data/Fake.csv"):
        real = pd.read_csv("data/True.csv"); real["label"] = 1
        fake = pd.read_csv("data/Fake.csv"); fake["label"] = 0
        df = pd.concat([real, fake], ignore_index=True)
    else:
        print("Kaggle files not found -> using data/sample.csv (demo only)")
        df = pd.read_csv("data/sample.csv")
    df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
    before = len(df)
    df = df[df["content"].str.split().str.len() > 5]          # drop empty / tiny rows
    df = df.drop_duplicates(subset="content")                   # ISOT has many duplicates
    print(f"Removed {before - len(df)} empty/duplicate rows")
    return df.sample(frac=1, random_state=SEED).reset_index(drop=True)


def make_pipe(clf, min_df):
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=min_df, sublinear_tf=True)),
        ("clf", clf),
    ])


def leakage_demo(df, min_df):
    """Show how much accuracy depends on source-tag leakage."""
    rows = []
    for flag in (False, True):
        clean = df["content"].apply(lambda t: clean_text(t, remove_leak=flag))
        Xtr, Xte, ytr, yte = train_test_split(clean, df["label"], test_size=0.2,
                                              random_state=SEED, stratify=df["label"])
        pipe = make_pipe(LogisticRegression(max_iter=1000), min_df).fit(Xtr, ytr)
        acc = accuracy_score(yte, pipe.predict(Xte))
        rows.append({"Leakage removed": flag, "Accuracy": round(acc, 4)})
        print(f"Leakage removed={flag}: accuracy={acc:.4f}")
    pd.DataFrame(rows).to_csv("results/leakage_comparison.csv", index=False)


def main(folds: int, run_leak_demo: bool):
    setup_nltk()
    df = load_data()
    print("Dataset size:", df.shape, "\n", df["label"].value_counts())
    min_df = 1 if len(df) < 500 else 3

    if run_leak_demo:
        leakage_demo(df, min_df)

    df["clean"] = df["content"].apply(clean_text)
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=0.2, random_state=SEED, stratify=df["label"])

    # ---- models (all wrapped in a Pipeline: TF-IDF is fit only on training data) ----
    pipes = {
        "Logistic Regression": make_pipe(LogisticRegression(max_iter=1000), min_df),
        "Naive Bayes": make_pipe(MultinomialNB(), min_df),
        "Linear SVM": make_pipe(CalibratedClassifierCV(LinearSVC(), cv=3), min_df),
        "Passive Aggressive": make_pipe(CalibratedClassifierCV(PassiveAggressiveClassifier(max_iter=1000, random_state=SEED), cv=3), min_df),
        "Random Forest": make_pipe(RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED), min_df),
    }
    fitted = {}
    for name, pipe in pipes.items():
        print(f"Training {name} ...")
        fitted[name] = pipe.fit(X_train, y_train)

    # ---- hyperparameter tuning (GridSearchCV) on Logistic Regression ----
    print("GridSearch for Logistic Regression ...")
    grid = GridSearchCV(
        make_pipe(LogisticRegression(max_iter=1000), min_df),
        param_grid={"tfidf__ngram_range": [(1, 1), (1, 2)], "clf__C": [0.1, 1, 10]},
        cv=3, scoring="f1", n_jobs=2)
    grid.fit(X_train, y_train)
    print("Best params:", grid.best_params_)
    fitted["Logistic Regression (tuned)"] = grid.best_estimator_

    # ---- evaluation ----
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED) if folds >= 2 else None
    rows, probas = [], {}
    best_name, best_f1, best_pred = None, -1, None
    for name, pipe in fitted.items():
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        probas[name] = proba
        p, r, f, _ = precision_recall_fscore_support(y_test, pred, average="binary", zero_division=0)
        row = {"Model": name, "Accuracy": accuracy_score(y_test, pred), "Precision": p,
               "Recall": r, "F1": f, "ROC-AUC": roc_auc_score(y_test, proba)}
        if skf is not None:
            cv = cross_val_score(pipe, X_train, y_train, cv=skf, scoring="accuracy", n_jobs=1)
            row["CV Acc Mean"], row["CV Acc Std"] = cv.mean(), cv.std()
        rows.append(row)
        print(f"\n=== {name} ===\n", classification_report(y_test, pred, target_names=["Fake", "Real"], zero_division=0))
        if f > best_f1:
            best_name, best_f1, best_pred = name, f, pred

    res = pd.DataFrame(rows).round(4)
    res.to_csv("results/model_comparison.csv", index=False)
    print("\n", res.to_string(index=False))
    print(f"\nBest model: {best_name}")

    # ---- plots ----
    cm = confusion_matrix(y_test, best_pred)
    plt.figure(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Fake", "Real"], yticklabels=["Fake", "Real"])
    plt.title(f"Confusion Matrix - {best_name}"); plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.tight_layout(); plt.savefig("results/confusion_matrix.png", dpi=150); plt.close()

    res.set_index("Model")[["Accuracy", "Precision", "Recall", "F1"]].plot(kind="bar", figsize=(9, 4.8), ylim=(0, 1.05))
    plt.title("Model Comparison"); plt.xticks(rotation=25, ha="right"); plt.tight_layout()
    plt.savefig("results/model_comparison.png", dpi=150); plt.close()

    plt.figure(figsize=(6, 5))
    for name, proba in probas.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, proba):.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=.4)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title("ROC Curves")
    plt.legend(fontsize=8); plt.tight_layout(); plt.savefig("results/roc_curve.png", dpi=150); plt.close()

    # ---- save every pipeline + the best one ----
    names = {}
    for name, pipe in fitted.items():
        joblib.dump(pipe, f"models/{slug(name)}.joblib")
        names[slug(name)] = name
    with open("models/model_names.json", "w") as f:
        json.dump(names, f, indent=2)
    joblib.dump(fitted[best_name], "models/best_model.joblib")
    with open("models/best_model_name.txt", "w") as f:
        f.write(best_name)
    print("Saved all pipelines to ./models and results to ./results")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5, help="CV folds (0 = skip)")
    ap.add_argument("--leak-demo", action="store_true", help="compare with/without leakage removal")
    a = ap.parse_args()
    main(a.folds, a.leak_demo)