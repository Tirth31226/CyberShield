
from pathlib import Path
from urllib.parse import urlparse
from collections import Counter
from math import log2
import re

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
)
from sklearn.model_selection import StratifiedGroupKFold


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    BASE_DIR / "dataset" / "processed"
    / "cleaned_dataset.csv"
)

OUTPUT_DIR = BASE_DIR / "ml" / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. FEATURE DEFINITIONS
# --------------------------------------------------

extractor = TLDExtract(
    include_psl_private_domains=False
)

BASE_FEATURES = [
    "url_len", "dom_len", "is_ip", "tld_len",
    "subdom_cnt", "letter_cnt", "digit_cnt",
    "special_cnt", "eq_cnt", "qm_cnt", "amp_cnt",
    "dot_cnt", "dash_cnt", "under_cnt",
    "letter_ratio", "digit_ratio", "spec_ratio",
    "is_https", "slash_cnt", "entropy",
    "path_len", "query_len",
]

TOP_TWO_FEATURES = [
    "subdomain_length",
    "subdomain_entropy",
]

FEATURES = BASE_FEATURES + TOP_TWO_FEATURES

SUSPICIOUS_KEYWORDS = {
    "login", "signin", "verify", "verification",
    "secure", "account", "update", "bank",
    "wallet", "password", "confirm", "payment",
    "billing", "recovery", "auth", "validate",
    "credential",
}


# --------------------------------------------------
# 3. FEATURE EXTRACTION
# --------------------------------------------------

def calculate_entropy(value):

    if not value:
        return 0.0

    counts = Counter(value)
    length = len(value)

    return float(
        -sum(
            (count / length) * log2(count / length)
            for count in counts.values()
        )
    )


def extract_experimental_features(url):

    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()

    extracted = extractor(url)
    subdomain = (extracted.subdomain or "").lower()

    return {
        "subdomain_length": len(subdomain),
        "subdomain_entropy": calculate_entropy(subdomain),
    }


# --------------------------------------------------
# 4. LOAD DATASET
# --------------------------------------------------

print("\nLoading cleaned dataset...")

df = pd.read_csv(DATASET_PATH)

print("Dataset shape:", df.shape)

required = BASE_FEATURES + ["url", "label", "dom"]

if any(column not in df.columns for column in required):
    raise ValueError("Required dataset columns are missing.")

if df[required].isnull().any().any():
    raise ValueError("Missing required dataset values.")

if not set(df["label"].unique()).issubset({0, 1}):
    raise ValueError("Unexpected target labels.")


# --------------------------------------------------
# 5. GENERATE TOP TWO FEATURES
# --------------------------------------------------

print("\nGenerating experimental features...")

feature_data = [
    extract_experimental_features(url)
    for url in tqdm(
        df["url"],
        total=len(df),
        desc="Feature extraction",
        unit="URL",
    )
]

experimental_df = pd.DataFrame(
    feature_data,
    index=df.index,
)

df = pd.concat([df, experimental_df], axis=1)

print("Feature extraction completed.")


# --------------------------------------------------
# 6. GROUPED TRAIN / VALIDATION SPLIT
# --------------------------------------------------

print("\nCreating domain-grouped splits...")

y = df["label"].astype(int)
groups = df["dom"]

outer_splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

train_indices, _ = next(
    outer_splitter.split(
        df[BASE_FEATURES],
        y,
        groups=groups,
    )
)

X_outer_train = df[BASE_FEATURES].iloc[train_indices]
y_outer_train = y.iloc[train_indices]
groups_outer_train = groups.iloc[train_indices]

inner_splitter = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=42,
)

train_sub_indices, val_indices = next(
    inner_splitter.split(
        X_outer_train,
        y_outer_train,
        groups=groups_outer_train,
    )
)

train_rows = X_outer_train.index[train_sub_indices]
val_rows = X_outer_train.index[val_indices]

if set(groups.loc[train_rows]).intersection(
    set(groups.loc[val_rows])
):
    raise ValueError("Domain leakage detected.")

X_train = df.loc[train_rows, FEATURES]
X_val = df.loc[val_rows, FEATURES]

y_train = y.loc[train_rows]
y_val = y.loc[val_rows]

print("Training records:", len(train_rows))
print("Validation records:", len(val_rows))
print("Domain overlap: 0")


# --------------------------------------------------
# 7. TRAIN 24-FEATURE MODEL
# --------------------------------------------------

print("\nTraining 24-feature Random Forest...")

model = RandomForestClassifier(
    n_estimators=200,
    max_features="sqrt",
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)

print("Model training completed.")

probabilities = model.predict_proba(X_val)[:, 1]


# --------------------------------------------------
# 8. THRESHOLD EVALUATION
# --------------------------------------------------

thresholds = [
    round(value / 100, 2)
    for value in range(10, 91, 5)
]

results = []

print("\nEvaluating thresholds...")

for threshold in thresholds:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1],
    ).ravel()

    results.append({
        "Threshold": threshold,

        "Accuracy": accuracy_score(
            y_val, predictions
        ),

        "Precision": precision_score(
            y_val, predictions,
            zero_division=0,
        ),

        "Recall": recall_score(
            y_val, predictions,
            zero_division=0,
        ),

        "F1_Score": f1_score(
            y_val, predictions,
            zero_division=0,
        ),

        "ROC_AUC": roc_auc_score(
            y_val, probabilities
        ),

        "True_Negatives": int(tn),
        "False_Positives": int(fp),
        "False_Negatives": int(fn),
        "True_Positives": int(tp),
    })


# --------------------------------------------------
# 9. DISPLAY RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 110)
print("CYBERSHIELD - THRESHOLD OPTIMIZATION RESULTS")
print("=" * 110)

print(
    results_df.round(4).to_string(index=False)
)

best_index = results_df["F1_Score"].idxmax()
best_result = results_df.loc[best_index]

print("\nBest threshold by validation F1-score:")
print("Threshold:", best_result["Threshold"])
print("F1-score :", round(best_result["F1_Score"], 4))
print("Precision:", round(best_result["Precision"], 4))
print("Recall   :", round(best_result["Recall"], 4))


# --------------------------------------------------
# 10. SAVE RESULTS
# --------------------------------------------------

output_path = (
    OUTPUT_DIR / "threshold_optimization_results.csv"
)

results_df.to_csv(output_path, index=False)

print("\nResults saved to:")
print(output_path)

print("\nOriginal model: NOT MODIFIED")
print("Backend: NOT MODIFIED")
print("Previously inspected outer test split: NOT USED")
print("\nTHRESHOLD OPTIMIZATION COMPLETED")
