
# ============================================================
# CyberShield - 24 Feature Random Forest Candidate
# Experimental training - does not replace production model
# Copyright (c) Tirth Gediya
# ============================================================

from pathlib import Path
from collections import Counter
from math import log2
from urllib.parse import urlparse

import joblib
import pandas as pd

from tqdm import tqdm
from tldextract import TLDExtract

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import StratifiedGroupKFold


# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "cleaned_dataset.csv"
)

CANDIDATE_MODEL_PATH = (
    PROJECT_ROOT
    / "ml"
    / "phishing_model_v2_candidate.pkl"
)

RESULTS_PATH = (
    PROJECT_ROOT
    / "ml"
    / "evaluation"
    / "model_v2_candidate_metrics.csv"
)

RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 2. FEATURE DEFINITIONS
# ------------------------------------------------------------

BASE_FEATURES = [
    "url_len",
    "dom_len",
    "is_ip",
    "tld_len",
    "subdom_cnt",
    "letter_cnt",
    "digit_cnt",
    "special_cnt",
    "eq_cnt",
    "qm_cnt",
    "amp_cnt",
    "dot_cnt",
    "dash_cnt",
    "under_cnt",
    "letter_ratio",
    "digit_ratio",
    "spec_ratio",
    "is_https",
    "slash_cnt",
    "entropy",
    "path_len",
    "query_len",
]

NEW_FEATURES = [
    "subdomain_length",
    "subdomain_entropy",
]

FEATURE_COLUMNS = BASE_FEATURES + NEW_FEATURES

TARGET_COLUMN = "label"
GROUP_COLUMN = "dom"

THRESHOLD = 0.50


# ------------------------------------------------------------
# 3. EXPERIMENTAL FEATURE EXTRACTION
# ------------------------------------------------------------

extractor = TLDExtract(
    include_psl_private_domains=False
)


def calculate_entropy(value):

    if not value:
        return 0.0

    counts = Counter(value)
    length = len(value)

    entropy = 0.0

    for count in counts.values():

        probability = count / length

        entropy -= probability * log2(probability)

    return float(entropy)


def extract_experimental_features(url):

    parsed = urlparse(url)

    extracted = extractor(url)

    subdomain = (
        extracted.subdomain or ""
    ).lower()

    return {
        "subdomain_length": len(subdomain),
        "subdomain_entropy": calculate_entropy(subdomain),
    }


# ------------------------------------------------------------
# 4. LOAD AND VALIDATE DATASET
# ------------------------------------------------------------

print("\nLoading cleaned dataset...")

if not DATASET_PATH.exists():
    raise FileNotFoundError(DATASET_PATH)

df = pd.read_csv(DATASET_PATH)

print("Dataset shape:", df.shape)

required_columns = (
    BASE_FEATURES
    + ["url", TARGET_COLUMN, GROUP_COLUMN]
)

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if df[required_columns].isnull().any().any():
    raise ValueError(
        "Missing values found in required dataset columns."
    )

if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
    raise ValueError("Invalid target labels.")

print("Dataset validation successful.")


# ------------------------------------------------------------
# 5. GENERATE TWO SELECTED FEATURES
# ------------------------------------------------------------

print("\nGenerating selected experimental features...")

feature_records = []

for url in tqdm(
    df["url"],
    total=len(df),
    desc="Feature extraction",
    unit="URL",
):

    feature_records.append(
        extract_experimental_features(url)
    )

new_features_df = pd.DataFrame(
    feature_records,
    index=df.index,
)

df = pd.concat(
    [df, new_features_df],
    axis=1,
)

if df[FEATURE_COLUMNS].isnull().any().any():
    raise ValueError("Missing model feature values.")

print("Feature extraction completed.")
print("Total features:", len(FEATURE_COLUMNS))


# ------------------------------------------------------------
# 6. PREPARE DATA
# ------------------------------------------------------------

X = df[FEATURE_COLUMNS]
y = df[TARGET_COLUMN].astype(int)
groups = df[GROUP_COLUMN]


# ------------------------------------------------------------
# 7. REPRODUCIBLE DOMAIN-GROUPED SPLITS
# ------------------------------------------------------------

print("\nCreating domain-grouped splits...")

outer_splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

train_indices, test_indices = next(
    outer_splitter.split(
        X,
        y,
        groups=groups,
    )
)

# The previously inspected outer test partition
# is deliberately excluded from this experiment.

X_outer_train = X.iloc[train_indices]
y_outer_train = y.iloc[train_indices]
groups_outer_train = groups.iloc[train_indices]

validation_splitter = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=42,
)

train_sub_indices, val_indices = next(
    validation_splitter.split(
        X_outer_train,
        y_outer_train,
        groups=groups_outer_train,
    )
)

X_train = X_outer_train.iloc[train_sub_indices]
X_val = X_outer_train.iloc[val_indices]

y_train = y_outer_train.iloc[train_sub_indices]
y_val = y_outer_train.iloc[val_indices]

groups_train = groups_outer_train.iloc[train_sub_indices]
groups_val = groups_outer_train.iloc[val_indices]

if set(groups_train).intersection(set(groups_val)):
    raise ValueError("Domain leakage detected.")

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Domain overlap: 0")

print(
    "Previously inspected outer test records excluded:",
    len(test_indices),
)


# ------------------------------------------------------------
# 8. TRAIN RANDOM FOREST CANDIDATE
# ------------------------------------------------------------

print("\nTraining 24-feature Random Forest candidate...")

model = RandomForestClassifier(
    n_estimators=200,
    max_features="sqrt",
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)

print("Candidate model training completed.")


# ------------------------------------------------------------
# 9. VALIDATION EVALUATION
# ------------------------------------------------------------

print("\nGenerating validation predictions...")

probabilities = model.predict_proba(X_val)[:, 1]

predictions = (
    probabilities >= THRESHOLD
).astype(int)

accuracy = accuracy_score(y_val, predictions)

precision = precision_score(
    y_val,
    predictions,
    zero_division=0,
)

recall = recall_score(
    y_val,
    predictions,
    zero_division=0,
)

f1 = f1_score(
    y_val,
    predictions,
    zero_division=0,
)

roc_auc = roc_auc_score(
    y_val,
    probabilities,
)

cm = confusion_matrix(
    y_val,
    predictions,
    labels=[0, 1],
)

tn, fp, fn, tp = cm.ravel()


# ------------------------------------------------------------
# 10. DISPLAY RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("CYBERSHIELD - MODEL V2 CANDIDATE RESULTS")
print("=" * 65)

print("Model              : Random Forest")
print("Feature count      :", len(FEATURE_COLUMNS))
print("Threshold          :", THRESHOLD)

print("\nValidation metrics:")

print("Accuracy           :", round(accuracy, 4))
print("Precision          :", round(precision, 4))
print("Recall             :", round(recall, 4))
print("F1-score           :", round(f1, 4))
print("ROC-AUC            :", round(roc_auc, 4))

print("\nConfusion matrix:")
print(cm)

print("\nConfusion matrix details:")
print("True Negatives     :", int(tn))
print("False Positives    :", int(fp))
print("False Negatives    :", int(fn))
print("True Positives     :", int(tp))

print("\nClassification report:")

print(
    classification_report(
        y_val,
        predictions,
        target_names=["Legitimate", "Phishing"],
        zero_division=0,
    )
)


# ------------------------------------------------------------
# 11. SAVE VALIDATION METRICS
# ------------------------------------------------------------

metrics = {
    "Model": "Random Forest",
    "Feature_Count": len(FEATURE_COLUMNS),
    "Threshold": THRESHOLD,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "ROC_AUC": roc_auc,
    "True_Negatives": int(tn),
    "False_Positives": int(fp),
    "False_Negatives": int(fn),
    "True_Positives": int(tp),
}

pd.DataFrame([metrics]).to_csv(
    RESULTS_PATH,
    index=False,
)

print("\nValidation metrics saved:")
print(RESULTS_PATH)


# ------------------------------------------------------------
# 12. SAVE CANDIDATE MODEL
# ------------------------------------------------------------

model_bundle = {
    "model": model,
    "feature_columns": FEATURE_COLUMNS,
    "model_name": "Random Forest",
    "threshold": THRESHOLD,
    "feature_count": len(FEATURE_COLUMNS),
    "version": "2.0-candidate",
    "validation_metrics": metrics,
}

joblib.dump(
    model_bundle,
    CANDIDATE_MODEL_PATH,
)

print("\nCandidate model saved successfully:")
print(CANDIDATE_MODEL_PATH)


# ------------------------------------------------------------
# 13. FINAL STATUS
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("MODEL V2 CANDIDATE TRAINING COMPLETED")
print("=" * 65)

print("Features            : 24")
print("Algorithm           : Random Forest")
print("Threshold           :", THRESHOLD)
print("Production model    : NOT MODIFIED")
print("Backend             : NOT MODIFIED")
print("Previously inspected test split: NOT USED")
