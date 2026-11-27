# Fake News Detection Using Natural Language Processing (NLP)

A machine learning-based web application that analyzes news articles and predicts whether they are likely to be real or fake. The application uses Natural Language Processing (NLP) to identify writing patterns and provides prediction confidence, important words, and model evaluation results.

## Project Overview

The project includes an interactive Streamlit web application with four main sections:

- **Detector:** Analyze individual news articles by entering a headline, pasting article text, or fetching an article from a URL.
- **Batch:** Upload a CSV file containing multiple articles for bulk prediction.
- **Model Insights:** Explore model comparison results, performance metrics, ROC curves, and a confusion matrix.
- **How It Works:** Understand the preprocessing pipeline, dataset, model training process, and project limitations.

## Project Structure

```text
fake_news_detection/
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   └── Dataset files
│
├── models/
│   └── Trained model files
│
├── results/
│   ├── confusion_matrix.png
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   ├── model_comparison.jpeg
│   └── roc_curve.png
│
├── app.py
├── preprocess.py
├── train.py
├── predict.py
├── evaluate_external.py
├── test_preprocess.py
├── README.md
├── requirements.txt
└── .gitignore
```

### Main Files

| File | Description |
|---|---|
| `app.py` | Runs the Streamlit web application and its four sections. |
| `preprocess.py` | Cleans and prepares article text for model input. |
| `train.py` | Trains and compares machine learning models. |
| `predict.py` | Loads the trained model and generates predictions. |
| `evaluate_external.py` | Evaluates model performance on external news articles. |
| `test_preprocess.py` | Tests the text preprocessing functionality. |
| `config.toml` | Contains Streamlit application configuration. |

The `models/` directory stores trained models, while `results/` contains evaluation outputs and visualizations.

## Dataset

The project uses the **ISOT Fake and Real News Dataset**, obtained from Kaggle.

The original dataset contains two files:

- `True.csv` – Real news articles.
- `Fake.csv` – Fake news articles.

After removing empty and duplicate articles, approximately 39,000 articles remain, consisting of around 21,000 real articles and 18,000 fake articles.

The dataset is divided into training and testing sets using an 80:20 split, with stratification to maintain the class distribution.

The training process uses `data/sample.csv` as a small demonstration dataset if the original Kaggle files are unavailable.

## Methodology

### 1. Data Preprocessing

The article text is cleaned using the preprocessing pipeline in `preprocess.py`.

The process includes:

- Converting text to lowercase.
- Removing URLs and HTML tags.
- Removing punctuation and unnecessary characters.
- Removing stopwords.
- Applying lemmatization.

### 2. Feature Extraction

TF-IDF (Term Frequency–Inverse Document Frequency) converts the cleaned text into numerical features that machine learning models can process.

The application uses unigrams and bigrams, allowing the models to consider individual words as well as two-word combinations.

### 3. Model Training

Six machine learning models are compared:

1. Logistic Regression
2. Naive Bayes
3. Linear Support Vector Machine (SVM)
4. Passive Aggressive Classifier
5. Random Forest
6. Tuned Logistic Regression

The models are evaluated using the same test dataset, and their results are presented in the Model Insights section.

### 4. Prediction

The trained model analyzes the input article and generates a prediction with a confidence score.

The application displays the predicted category as Real, Fake, or Uncertain, along with important words that influenced the prediction.

The Detector section supports individual article analysis, while the Batch section allows multiple articles to be analyzed using a CSV file.

## Model Evaluation

The models are evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

The evaluation results are saved in the `results/` directory and displayed through charts and tables in the application.

The Model Insights section includes a model comparison chart, ROC curves, and a confusion matrix for the Passive Aggressive Classifier.

### Model Performance

| Model | Accuracy | F1 Score |
|---|---:|---:|
| Logistic Regression | 98.52% | 98.64% |
| Naive Bayes | 95.45% | 95.77% |
| Linear SVM | 99.21% | 99.27% |
| Passive Aggressive | 99.26% | 99.32% |
| Random Forest | 97.63% | 97.82% |
| Logistic Regression (Tuned) | 99.14% | 99.21% |

The Passive Aggressive Classifier achieved the highest accuracy and F1 score among the six models in the displayed comparison.

## Application Features

### Detector

- Enter a headline and article text manually.
- Fetch article text from a URL.
- Analyze real-style and fake-style sample articles.
- View the predicted category and confidence score.
- Identify words that contributed to the prediction.

### Batch

- Upload a CSV file containing multiple news articles.
- Analyze up to 2,000 articles in one batch.
- View predictions for multiple articles.

The CSV should contain a `text` column and may optionally include a `title` column.

### Model Insights

- Compare the performance of six trained models.
- View accuracy, precision, recall, F1 score, and ROC-AUC.
- Explore ROC curves and the confusion matrix.
- Review the saved model comparison results.

### How It Works

- Understand the complete NLP and machine learning pipeline.
- Learn about the dataset and preprocessing steps.
- Review the model training process.
- Understand data leakage prevention and project limitations.

## Avoiding Data Leakage

The ISOT dataset contains source-related patterns, such as the word "Reuters" and city datelines, that can make fake and real articles easier to distinguish.

To reduce this problem, source markers are removed before training. TF-IDF is also fitted only on the training data within the machine learning pipeline.

These steps help prevent the model from relying on source-specific clues and reduce data leakage during evaluation.

## Limitations

- The model identifies writing patterns rather than verifying the factual accuracy of news.
- It may be less accurate on topics, sources, or time periods that differ from the training dataset.
- High accuracy on the ISOT dataset does not guarantee similar performance on real-world news.
- The prediction confidence is not a guarantee that an article is factually correct.

The application should be used as a preliminary screening tool. Important claims should always be checked against reliable sources.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd fake_news_detection
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset

Place `True.csv` and `Fake.csv` inside the `data/` directory.

If the original dataset is unavailable, the training script uses the small demonstration dataset, if provided.

### 5. Train the Models

```bash
python train.py
```

This trains and evaluates the models and saves the required model files and evaluation results.

### 6. Launch the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## Requirements

The project uses the following Python libraries:

- pandas
- numpy
- scikit-learn
- nltk
- joblib
- matplotlib
- seaborn
- streamlit
- trafilatura
- pytest

Install all dependencies using `requirements.txt`.

## Future Scope

- Fine-tuning transformer models such as BERT or DistilBERT.
- Evaluating performance on more recent and diverse news datasets.
- Improving generalization across different news sources.
- Extending the application with additional model evaluation and explainability features.

## Conclusion

This project demonstrates how Natural Language Processing and machine learning can be used to analyze news articles and identify patterns associated with fake and real news.

The application combines text preprocessing, TF-IDF feature extraction, model comparison, individual and batch predictions, and performance visualization in an interactive Streamlit interface.

It also highlights the importance of data leakage prevention and the limitations of using machine learning predictions for news verification.