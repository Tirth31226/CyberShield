
# ============================================================
# CyberShield - Advanced Machine Learning Model Evaluation
# Author: Tirth Gediya
# ============================================================

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT / "dataset" / "processed" / "cleaned_dataset.csv"
)

MODEL_PATH = PROJECT_ROOT / "ml" / "phishing_model.pkl"

OUTPUT_DIR = PROJECT_ROOT / "ml" / "evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. LOAD MODEL AND DATASET
# ============================================================

print("\nLoading saved model and dataset...")

model_bundle = joblib.load(MODEL_PATH)
df = pd.read_csv(DATASET_PATH)

model = model_bundle["model"]
FEATURE_COLUMNS = model_bundle["feature_columns"]
MODEL_NAME = model_bundle["model_name"]
THRESHOLD = model_bundle["threshold"]

print("Model:", MODEL_NAME)
print("Dataset shape:", df.shape)
print("Feature count:", len(FEATURE_COLUMNS))

# ============================================================
# 3. PREPARE DATA
# ============================================================

print("\nValidating dataset...")

required_columns = [
    "url",
    "dom",
    "label"
] + FEATURE_COLUMNS

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required dataset columns: {missing_columns}"
    )

if df[FEATURE_COLUMNS].isnull().sum().sum() > 0:
    raise ValueError("Missing values found in input features.")

if df["url"].isnull().any():
    raise ValueError("Missing original URLs found in dataset.")

if df["dom"].isnull().any():
    raise ValueError("Missing domain values found in dataset.")

if not set(df["label"].unique()).issubset({0, 1}):
    raise ValueError("Invalid target labels.")

if not 0 <= THRESHOLD <= 1:
    raise ValueError("Invalid model classification threshold.")

X = df[FEATURE_COLUMNS]
y = df["label"]
groups = df["dom"]

# Reproduce the original test split exactly.
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=groups)
)

X_test = X.iloc[test_indices]
y_test = y.iloc[test_indices]

print("\nTest dataset prepared successfully!")
print("Test records:", len(X_test))

# ============================================================
# 4. MODEL PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

y_probability = model.predict_proba(X_test)[:, 1]

y_prediction = (
    y_probability >= THRESHOLD
).astype(int)

# ============================================================
# 5. EVALUATION METRICS
# ============================================================

accuracy = accuracy_score(y_test, y_prediction)

precision = precision_score(
    y_test, y_prediction, zero_division=0
)

recall = recall_score(
    y_test, y_prediction, zero_division=0
)

f1 = f1_score(
    y_test, y_prediction, zero_division=0
)

roc_auc = roc_auc_score(y_test, y_probability)

average_precision = average_precision_score(
    y_test, y_probability
)

cm = confusion_matrix(
    y_test,
    y_prediction,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

metrics = {
    "model": MODEL_NAME,
    "threshold": float(THRESHOLD),
    "test_records": int(len(X_test)),
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "roc_auc": float(roc_auc),
    "average_precision": float(average_precision),
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_positives": int(tp)
}

print("\n" + "=" * 60)
print("CYBERSHIELD - ADVANCED EVALUATION RESULTS")
print("=" * 60)

for key, value in metrics.items():
    print(f"{key.replace('_', ' ').title():25}: {value}")

print("\nClassification Report:\n")

report = classification_report(
    y_test,
    y_prediction,
    labels=[0, 1],
    target_names=["Legitimate", "Phishing"],
    zero_division=0
)

print(report)

# Save metrics as JSON.
with open(
    OUTPUT_DIR / "evaluation_metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metrics, file, indent=4)

# Save classification report.
with open(
    OUTPUT_DIR / "classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

# ============================================================
# 6. CONFUSION MATRIX HEATMAP
# ============================================================

print("\nGenerating confusion matrix...")

fig, ax = plt.subplots(figsize=(8, 6))

image = ax.imshow(cm, cmap="Blues")

ax.set_title("CyberShield - Confusion Matrix", fontsize=15)
ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels(["Legitimate", "Phishing"])
ax.set_yticklabels(["Legitimate", "Phishing"])

for i in range(2):
    for j in range(2):
        ax.text(
            j,
            i,
            f"{cm[i, j]:,}",
            ha="center",
            va="center",
            color="black",
            fontsize=13
        )

fig.colorbar(image, ax=ax)
fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close(fig)

# ============================================================
# 7. ROC CURVE
# ============================================================

print("Generating ROC curve...")

fpr, tpr, _ = roc_curve(y_test, y_probability)

fig, ax = plt.subplots(figsize=(8, 6))

ax.plot(
    fpr,
    tpr,
    label=f"{MODEL_NAME} (AUC = {roc_auc:.4f})",
    linewidth=2
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

ax.set_title("CyberShield - ROC Curve", fontsize=15)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")

ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "roc_curve.png",
    dpi=300
)

plt.close(fig)

# ============================================================
# 8. PRECISION-RECALL CURVE
# ============================================================

print("Generating Precision-Recall curve...")

pr_precision, pr_recall, _ = precision_recall_curve(
    y_test,
    y_probability
)

fig, ax = plt.subplots(figsize=(8, 6))

ax.plot(
    pr_recall,
    pr_precision,
    label=f"Average Precision = {average_precision:.4f}",
    linewidth=2
)

ax.set_title(
    "CyberShield - Precision-Recall Curve",
    fontsize=15
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")

ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "precision_recall_curve.png",
    dpi=300
)

plt.close(fig)

# ============================================================
# 9. RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

print("Generating feature importance chart...")

if not hasattr(model, "feature_importances_"):
    raise TypeError(
        "The loaded model does not expose feature_importances_."
    )

importance = model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": FEATURE_COLUMNS,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

feature_importance.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(10, 8))

ax.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

ax.set_title(
    "CyberShield - Random Forest Feature Importance",
    fontsize=15
)

ax.set_xlabel("Importance Score")
ax.set_ylabel("URL Features")

ax.invert_yaxis()
ax.grid(axis="x", alpha=0.3)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "feature_importance.png",
    dpi=300
)

plt.close(fig)

# ============================================================
# 10. FALSE POSITIVE / FALSE NEGATIVE ANALYSIS
# ============================================================

print("\nAnalyzing incorrect predictions...")

# Preserve original URLs, domains, labels and all 22 features.
analysis_df = df.iloc[test_indices][
    ["url", "dom", "label"] + FEATURE_COLUMNS
].copy()

# Add prediction information.
analysis_df["Predicted"] = y_prediction

analysis_df["Phishing_Probability"] = y_probability

analysis_df["Prediction_Confidence"] = np.maximum(
    y_probability,
    1 - y_probability
)

# Classify prediction results.
analysis_df["Error_Type"] = np.select(
    [
        (analysis_df["label"] == 0) &
        (analysis_df["Predicted"] == 1),

        (analysis_df["label"] == 1) &
        (analysis_df["Predicted"] == 0)
    ],
    [
        "False Positive",
        "False Negative"
    ],
    default="Correct"
)

# Extract incorrect predictions.
errors = analysis_df[
    analysis_df["Error_Type"] != "Correct"
].copy()

# Separate false positives and false negatives.
false_positives = errors[
    errors["Error_Type"] == "False Positive"
].copy()

false_negatives = errors[
    errors["Error_Type"] == "False Negative"
].copy()

# Save combined misclassification report.
errors.to_csv(
    OUTPUT_DIR / "misclassified_samples.csv",
    index=False
)

# Save separate false-positive report.
false_positives.to_csv(
    OUTPUT_DIR / "false_positives.csv",
    index=False
)

# Save separate false-negative report.
false_negatives.to_csv(
    OUTPUT_DIR / "false_negatives.csv",
    index=False
)

print("\nError Analysis Summary:")
print("Total incorrect predictions:", len(errors))
print("False Positives:", len(false_positives))
print("False Negatives:", len(false_negatives))

print("\nMisclassification reports saved successfully!")

# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("ADVANCED EVALUATION COMPLETED")
print("=" * 60)

print("\nGenerated files:")

for file_path in sorted(OUTPUT_DIR.iterdir()):
    if file_path.is_file():
        print("-", file_path.name)

print("\nEvaluation folder:", OUTPUT_DIR)

print("\nCyberShield evaluation completed successfully!")
