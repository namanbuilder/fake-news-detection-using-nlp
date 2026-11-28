# Fake News Detection using NLP

An explainable NLP web app that classifies news articles as **Real**, **Fake** or **Uncertain**
and highlights the words behind each decision. Built for the HCL Career Shaper program.

**Repo:** https://github.com/namanbuilder/fake-news-detection-using-nlp
**Live app:** <paste your Streamlit link here>

## Features
- Detector: paste text or load an article from a URL, get a verdict, confidence gauge,
  Real/Fake probability split, and highlighted influential words
- Batch: upload a CSV (`text` column, optional `title`) and download predictions
- Model insights: comparison of 6 models, ROC curves, confusion matrix
- How it works: pipeline, dataset, leakage handling, limitations

## Results (ISOT dataset, 7,820-article test set)
| Model | Accuracy | F1 | ROC-AUC | 5-fold CV accuracy (mean ± std) |
|---|---|---|---|---|
| Passive Aggressive (best) | 0.9926 | 0.9932 | 0.9991 | 0.9900 ± 0.0013 |
| Linear SVM | 0.9921 | 0.9927 | 0.9991 | 0.9892 ± 0.0008 |
| Logistic Regression (tuned) | 0.9914 | 0.9921 | 0.9990 | 0.9879 ± 0.0011 |
| Logistic Regression | 0.9852 | 0.9864 | 0.9983 | 0.9808 ± 0.0005 |
| Random Forest | 0.9763 | 0.9782 | 0.9974 | 0.9738 ± 0.0016 |
| Naive Bayes | 0.9545 | 0.9577 | 0.9894 | 0.9488 ± 0.0017 |

Test results come from a single stratified 80/20 split of the ISOT dataset. Cross-validation
was run on the training portion. No cross-dataset (external) results are reported;
`evaluate_external.py` is provided for that purpose.

### Effect of removing source tags
The ISOT dataset's real articles almost always contain a "(Reuters)" dateline. With the same
Logistic Regression model and split, accuracy was **0.9914 with the tags left in** and
**0.9852 with them removed**, so the tags give the model a small shortcut. The final pipeline
removes them. Even without the tags accuracy stays above 98%, which shows ISOT is still a
relatively easy benchmark.

## Method
Cleaning (source-tag leakage removal, stopwords, lemmatization) -> TF-IDF (unigrams + bigrams)
-> classifier pipeline with calibrated probabilities -> Real / Fake / Uncertain (<60% confidence).
Duplicates are removed (5,800 rows) and TF-IDF is fitted on training data only.
Word-level explanations come from the Logistic Regression coefficients.

## Setup
Python 3.12 is recommended.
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
4. Tests: `python -m pytest -q`

The trained models the app needs are included in `models/`, so the app runs without retraining.
`python train.py` regenerates all of them.

## Limitations
Trained on English US news from 2016-2017. The model learns writing style, not facts, and may be
less accurate on other sources, topics or time periods. It is a screening aid, not a fact-checker.