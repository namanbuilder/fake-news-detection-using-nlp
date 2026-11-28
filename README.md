# Fake News Detection using NLP

An explainable NLP web app that classifies news articles as **Real**, **Fake** or **Uncertain**
and highlights the words behind each decision. Built for the HCL Career Shaper program.

**Live app:** https://fake-news-detector-naman.streamlit.app/

**Repo:** https://github.com/namanbuilder/fake-news-detection-using-nlp

## Features
- Detector: paste text or load an article from a URL, get a verdict, confidence gauge,
  Real/Fake probability split, and highlighted influential words
- Batch: upload a CSV (`text` column, optional `title`) and download predictions
- Model insights: comparison of 6 models, ROC curves, confusion matrix
- How it works: pipeline, dataset, leakage handling, limitations

## Results (ISOT dataset, 7,820-article test set)
| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Passive Aggressive (best) | 0.9926 | 0.9932 | 0.9991 |
| Linear SVM | 0.9921 | 0.9927 | 0.9991 |
| Logistic Regression (tuned) | 0.9914 | 0.9921 | 0.9990 |
| Logistic Regression | 0.9852 | 0.9864 | 0.9983 |
| Random Forest | 0.9763 | 0.9782 | 0.9974 |
| Naive Bayes | 0.9545 | 0.9577 | 0.9894 |

All results are on a single stratified 80/20 split of the ISOT dataset. No cross-dataset
(external) results are reported; `evaluate_external.py` is provided for that purpose.

## Method
Cleaning (source-tag leakage removal, stopwords, lemmatization) -> TF-IDF (unigrams + bigrams)
-> classifier pipeline with calibrated probabilities -> Real / Fake / Uncertain (<60% confidence).
Duplicates are removed and TF-IDF is fitted on training data only.

## Setup
1. Download the ISOT dataset from Kaggle and put `True.csv` and `Fake.csv` in `data/`
   (the CSVs are not included in this repo).
2. Install and train:
   ```bash
   pip install -r requirements.txt
   python preprocess.py
   python train.py
   ```
   Optional: `python train.py --leak-demo` compares accuracy with and without source-tag removal.
3. Run: `streamlit run app.py`
4. Tests: `pytest -q`

Trained models in `models/` are committed so the deployed app works; `python train.py` recreates them.

## Limitations
Trained on English US news from 2016-2017. The model learns writing style, not facts, and may be
less accurate on other sources, topics or time periods. It is a screening aid, not a fact-checker.
