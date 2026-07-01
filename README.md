# 🛡️ SpamShield AI — Email & SMS Spam Classifier

An end-to-end machine learning project to detect spam emails and SMS messages using classical NLP and multiple ML algorithms, deployed as a beautiful Streamlit web app.

---

## 📋 Project Structure

```
Spam Detection/
│
├── spam.csv               # Raw dataset (UCI SMS Spam Collection)
├── requirements.txt       # All pip dependencies
│
├── eda.py               # Step 1: Exploratory Data Analysis
├── preprocess.py        # Step 2: Text Preprocessing
├── train.py             # Step 3: Train & Compare Models
├── preprocess_utils.py    # Shared NLP preprocessing functions
│
├── app.py                 # Streamlit Web App
│
├── models/
│   └── spam_classifier.pkl   # Saved best model (created after training)
│
└── plots/                 # Auto-generated EDA & training plots
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run EDA
```bash
python eda.py
```

### 3. Run Preprocessing
```bash
python preprocess.py
```

### 4. Train Models
```bash
python train.py
```

### 5. Launch Web App
```bash
streamlit run app.py
```

---

## 📊 Dataset

- **Name:** UCI SMS Spam Collection
- **File:** `spam.csv`
- **Size:** 5,572 messages
- **Classes:** `ham` (safe) / `spam`
- **Class balance:** ~87% ham, ~13% spam

---

## 🧠 ML Pipeline

```
Raw Text
  │
  ▼
Lowercase + Remove URLs, Numbers, Punctuation
  │
  ▼
Tokenise → Remove Stopwords → Porter Stemming
  │
  ▼
TF-IDF Vectorisation (5,000 features, unigrams + bigrams)
  │
  ▼
Classifier (Naive Bayes / Logistic Regression / SVM / XGBoost)
  │
  ▼
Prediction: SPAM / HAM + Confidence Score
```

---

## 🏆 Models Compared

| Model | Description |
|---|---|
| Naive Bayes | Fast, probabilistic baseline — great for text |
| Logistic Regression | Linear model with class balancing |
| Random Forest | 100 decision trees, ensemble |
| Linear SVM | Excellent for high-dimensional text data |
| XGBoost | Gradient boosted trees, handles imbalance |

**Expected best performance (on test set):**
- F1 Score ≥ 0.97
- Precision ≥ 0.95
- Recall ≥ 0.95
- ROC-AUC ≥ 0.99

---

## 🌐 Web App Features

| Feature | Description |
|---|---|
| Single message classifier | Paste any text and get instant prediction |
| Confidence meter | Visual gauge showing model confidence |
| Spam word highlighting | Highlights suspicious words in the message |
| Batch analysis | Upload CSV, classify all messages at once |
| Download results | Export batch predictions as CSV |
| Model info page | View metrics, pipeline, and dataset info |

---

## 📈 Generated Plots

After running the scripts, you'll find these plots in the `plots/` directory:

| File | Description |
|---|---|
| `01_class_distribution.png` | Spam vs Ham ratio |
| `02_length_distributions.png` | Message length histograms |
| `03_spam_wordcloud.png` | Word cloud for spam messages |
| `04_ham_wordcloud.png` | Word cloud for ham messages |
| `05_top_words.png` | Top-20 words per class |
| `06_correlation_heatmap.png` | Feature correlation matrix |
| `07_model_comparison.png` | F1 score bar chart |
| `08_confusion_matrices.png` | Confusion matrices per model |
| `09_roc_curves.png` | ROC curves for all models |

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **pandas / numpy** — data wrangling
- **NLTK** — tokenisation, stopwords, stemming
- **scikit-learn** — TF-IDF, ML models, evaluation
- **XGBoost** — gradient boosted classifier
- **matplotlib / seaborn / wordcloud** — visualisation
- **Streamlit** — web deployment
- **joblib** — model serialisation

---

## 📌 Key Concepts Demonstrated

- Exploratory Data Analysis (EDA)
- Text cleaning and NLP preprocessing
- TF-IDF feature extraction with n-grams
- Class imbalance handling (`class_weight='balanced'`)
- Multi-model comparison with cross-validation
- Precision vs Recall trade-off for spam detection
- Confusion matrix interpretation
- ROC-AUC analysis
- Streamlit web app deployment

---

*Built with ❤️ using Python & scikit-learn*
