import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier

# Try importing XGBoost
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# Constants
RANDOM_SEED  = 42
TEST_SPLIT   = 0.20
MAX_FEATURES = 5000

# Colors
HAM_COLOR  = "#60a5fa"
SPAM_COLOR = "#f87171"
BEST_COLOR = "#fbbf24"

# Load processed data
if not os.path.exists("spam_processed.csv"):
    print("Preprocessed data not found. Running preprocessing first...")
    import preprocess

df = pd.read_csv("spam_processed.csv")
# Handle missing/nan clean text
df["text_clean"] = df["text_clean"].fillna("")

X = df["text_clean"]
y = df["label_num"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SPLIT,
    random_state=RANDOM_SEED,
    stratify=y,
)

# Build models dictionary (including MLP Neural Network)
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    ),
    "Linear SVM": LinearSVC(
        class_weight="balanced",
        random_state=RANDOM_SEED,
        dual="auto",
    ),
    "Neural Network (ANN)": MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=500,
        early_stopping=True,
        random_state=RANDOM_SEED,
    )
}

if XGBOOST_AVAILABLE:
    scale = (y_train == 0).sum() / (y_train == 1).sum()
    models["XGBoost"] = XGBClassifier(
        scale_pos_weight=scale,
        eval_metric="logloss",
        random_state=RANDOM_SEED,
    )

# Training loop
results = {}
trained = {}

print("Training and evaluating models...\n" + "-"*50)
for name, clf in models.items():
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=MAX_FEATURES,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )),
        ("clf", clf),
    ])
    
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    
    try:
        y_score = pipeline.decision_function(X_test)
    except AttributeError:
        y_score = pipeline.predict_proba(X_test)[:, 1]
        
    metrics = {
        "Accuracy":  accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall":    recall_score(y_test, y_pred, zero_division=0),
        "F1 Score":  f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC":   roc_auc_score(y_test, y_score),
    }
    
    print(f"  {name:<22} F1={metrics['F1 Score']:.4f} | AUC={metrics['ROC-AUC']:.4f}")
    
    results[name] = metrics
    trained[name] = (pipeline, metrics, y_pred, y_score)

# Determine best model
results_df = pd.DataFrame(results).T.sort_values("F1 Score", ascending=False)
best_name  = results_df.index[0]
best_metrics = results[best_name]
print(f"\nWinning Model: {best_name} (F1 Score = {best_metrics['F1 Score']:.4f})")

# Save plots folder
os.makedirs("plots", exist_ok=True)

# 1. Bar Chart Comparison
colors = [BEST_COLOR if name == best_name else SPAM_COLOR for name in results_df.index]
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(results_df.index, results_df["F1 Score"], color=colors, width=0.5)
for bar, val in zip(bars, results_df["F1 Score"]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.002,
        f"{val:.4f}",
        ha="center",
        fontsize=10,
    )
ax.set_ylim(0.80, 1.02)
ax.set_title("F1 Score Comparison (Gold = Best Model)", fontsize=13)
ax.set_ylabel("F1 Score")
plt.xticks(rotation=12)
plt.tight_layout()
plt.savefig("plots/07_model_comparison.png", dpi=150)
plt.close()

# 2. Confusion Matrices Plot
n = len(trained)
fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
if n == 1:
    axes = [axes]
fig.suptitle("Confusion Matrices", fontsize=14, fontweight="bold")
for ax, (name, (pipeline, _, y_pred, __)) in zip(axes, trained.items()):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
        xticklabels=["Ham", "Spam"],
        yticklabels=["Ham", "Spam"],
    )
    ax.set_title(name)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
plt.tight_layout()
plt.savefig("plots/08_confusion_matrices.png", dpi=150)
plt.close()

# 3. ROC Curves Plot
palette = ["#f87171", "#60a5fa", "#fbbf24", "#34d399", "#a78bfa", "#f472b6"]
fig, ax = plt.subplots(figsize=(8, 6))
for (name, (_, _, _, y_score)), color in zip(trained.items(), palette[:len(trained)]):
    fpr, tpr, _ = roc_curve(y_test, y_score)
    auc_val = results[name]["ROC-AUC"]
    ax.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})", color=color, lw=2)
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Baseline")
ax.set_title("ROC Curves Comparison", fontsize=13)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig("plots/09_roc_curves.png", dpi=150)
plt.close()

# Save best model pipeline
best_pipeline = trained[best_name][0]
payload = {
    "pipeline":    best_pipeline,
    "model_name":  best_name,
    "metrics":     best_metrics,
    "results_all": results,
}

os.makedirs("models", exist_ok=True)
save_path = "models/spam_classifier.pkl"
joblib.dump(payload, save_path)
print(f"Successfully saved best-performing model ({best_name}) to '{save_path}'!")
