
import re
from collections import Counter
from math import log2
from pathlib import Path
from urllib.parse import urlparse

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
)
from sklearn.model_selection import StratifiedGroupKFold


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    BASE_DIR / "dataset" / "processed" / "cleaned_dataset.csv"
)


# --------------------------------------------------
# 2. REUSABLE TLD EXTRACTOR
# --------------------------------------------------

extractor = TLDExtract(
    include_psl_private_domains=False
)


# --------------------------------------------------
# 3. EXISTING 22 FEATURES
# --------------------------------------------------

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


# --------------------------------------------------
# 4. EXPERIMENTAL FEATURES
# --------------------------------------------------

NEW_FEATURES = [
    "subdomain_entropy",
    "hostname_digit_ratio",
    "suspicious_keyword_count",
    "subdomain_length",
    "hostname_hyphen_count",
]


SUSPICIOUS_KEYWORDS = {
    "login",
    "signin",
    "verify",
    "verification",
    "secure",
    "account",
    "update",
    "bank",
    "wallet",
    "password",
    "confirm",
    "payment",
    "billing",
    "recovery",
    "auth",
    "validate",
    "credential",
}


# --------------------------------------------------
# 5. ENTROPY CALCULATION
# --------------------------------------------------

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


# --------------------------------------------------
# 6. EXPERIMENTAL FEATURE EXTRACTION
# --------------------------------------------------

def extract_experimental_features(url):

    parsed = urlparse(url)

    hostname = (parsed.hostname or "").lower()

    extracted = extractor(url)

    subdomain = (extracted.subdomain or "").lower()

    searchable_text = hostname + " " + parsed.path.lower()

    tokens = {
        token
        for token in re.split(r"[^a-z0-9]+", searchable_text)
        if token
    }

    suspicious_keyword_count = len(
        tokens.intersection(SUSPICIOUS_KEYWORDS)
    )

    hostname_length = len(hostname)

    hostname_digit_ratio = (
        sum(character.isdigit() for character in hostname)
        / hostname_length
        if hostname_length
        else 0.0
    )

    return {
        "subdomain_entropy": calculate_entropy(subdomain),

        "hostname_digit_ratio": hostname_digit_ratio,

        "suspicious_keyword_count": suspicious_keyword_count,

        "subdomain_length": len(subdomain),

        "hostname_hyphen_count": hostname.count("-"),
    }


# --------------------------------------------------
# 7. LOAD DATASET
# --------------------------------------------------

print("\nLoading cleaned dataset...")

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

print("Dataset shape:", df.shape)

required_columns = BASE_FEATURES + [
    "url",
    "label",
    "dom",
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if df[BASE_FEATURES].isnull().any().any():
    raise ValueError("Missing values in existing features.")

if df["url"].isnull().any():
    raise ValueError("Missing URLs in dataset.")

if df["dom"].isnull().any():
    raise ValueError("Missing domain grouping values.")

if not set(df["label"].unique()).issubset({0, 1}):
    raise ValueError("Unexpected target labels.")


# --------------------------------------------------
# 8. GENERATE EXPERIMENTAL FEATURES
# --------------------------------------------------

print("\nGenerating five experimental features...")

new_feature_data = []

for url in tqdm(
    df["url"],
    total=len(df),
    desc="Extracting URL features",
    unit="URL",
):

    new_feature_data.append(
        extract_experimental_features(url)
    )


new_features_df = pd.DataFrame(
    new_feature_data,
    index=df.index,
    columns=NEW_FEATURES,
)

df = pd.concat(
    [df, new_features_df],
    axis=1,
)

if df[NEW_FEATURES].isnull().any().any():
    raise ValueError(
        "Missing values in experimental features."
    )

print("\nExperimental features generated successfully.")

print("\nNew feature summary:")

print(
    df[NEW_FEATURES]
    .describe()
    .round(4)
    .to_string()
)


# --------------------------------------------------
# 9. PREPARE DATA
# --------------------------------------------------

X_baseline = df[BASE_FEATURES].copy()

X_experimental = df[
    BASE_FEATURES + NEW_FEATURES
].copy()

y = df["label"].astype(int)

groups = df["dom"]


# --------------------------------------------------
# 10. DOMAIN-GROUPED TRAINING/VALIDATION SPLIT
# --------------------------------------------------

print("\nCreating domain-grouped splits...")

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

train_indices, _ = next(
    splitter.split(
        X_baseline,
        y,
        groups=groups,
    )
)

X_train = X_baseline.iloc[train_indices]

y_train = y.iloc[train_indices]

groups_train = groups.iloc[train_indices]


validation_splitter = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=42,
)

train_sub_indices, val_indices = next(
    validation_splitter.split(
        X_train,
        y_train,
        groups=groups_train,
    )
)

train_rows = X_train.index[train_sub_indices]

val_rows = X_train.index[val_indices]


train_groups = set(groups.loc[train_rows])

val_groups = set(groups.loc[val_rows])

if train_groups.intersection(val_groups):

    raise ValueError(
        "Domain leakage detected between training and validation."
    )


print("Training records:", len(train_rows))

print("Validation records:", len(val_rows))

print("Domain overlap: 0")


# --------------------------------------------------
# 11. MODEL EVALUATION
# --------------------------------------------------


def evaluate_experiment(name, X):

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    X_train_final = X.loc[train_rows]
    X_val = X.loc[val_rows]

    y_train_final = y.loc[train_rows]
    y_val = y.loc[val_rows]

    model = RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    print("\nTraining Random Forest model...")

    model.fit(
        X_train_final,
        y_train_final,
    )

    print("Generating predictions...")

    predictions = model.predict(X_val)

    probabilities = model.predict_proba(X_val)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(
            y_val,
            predictions,
        ),

        "Precision": precision_score(
            y_val,
            predictions,
            zero_division=0,
        ),

        "Recall": recall_score(
            y_val,
            predictions,
            zero_division=0,
        ),

        "F1 Score": f1_score(
            y_val,
            predictions,
            zero_division=0,
        ),

        "ROC-AUC": roc_auc_score(
            y_val,
            probabilities,
        ),
    }

    print("\nEvaluation results:")

    for metric, value in metrics.items():
        print(f"{metric:<15}: {value:.4f}")

    # Extract feature importance
    importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_,
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False,
    ).reset_index(drop=True)

    return metrics, importance_df

# --------------------------------------------------
# 12. RUN BOTH EXPERIMENTS
# --------------------------------------------------

baseline_metrics, baseline_importance = evaluate_experiment(
    "BASELINE MODEL - 22 FEATURES",
    X_baseline,
)

experimental_metrics, experimental_importance = evaluate_experiment(
    "EXPERIMENTAL MODEL - 27 FEATURES",
    X_experimental,
)


# --------------------------------------------------
# 13. COMPARE RESULTS
# --------------------------------------------------

print("\n")

print("=" * 75)

print("CYBERSHIELD - FEATURE ENGINEERING COMPARISON")

print("=" * 75)


comparison = pd.DataFrame({

    "Baseline (22)": baseline_metrics,

    "Experimental (27)": experimental_metrics,

})


comparison["Difference"] = (
    comparison["Experimental (27)"]
    - comparison["Baseline (22)"]
)


print(
    comparison.round(4).to_string()
)


# --------------------------------------------------
# 14. FINAL STATUS
# --------------------------------------------------

print("\n" + "=" * 75)

print("EXPERIMENT COMPLETED")

print("=" * 75)

print("Baseline features: 22")

print("Experimental features: 27")

print("Original saved model: NOT MODIFIED")

print("Backend: NOT MODIFIED")

print("Previously inspected test split: NOT USED")

print("\nFeature engineering comparison completed successfully.")

# --------------------------------------------------
# FEATURE IMPORTANCE ANALYSIS
# --------------------------------------------------

print("\n" + "=" * 75)
print("CYBERSHIELD - FEATURE IMPORTANCE ANALYSIS")
print("=" * 75)

evaluation_dir = BASE_DIR / "ml" / "evaluation"

evaluation_dir.mkdir(
    parents=True,
    exist_ok=True,
)

importance_path = (
    evaluation_dir / "experimental_feature_importance.csv"
)

experimental_importance.to_csv(
    importance_path,
    index=False,
)

print("\nTOP 10 MOST IMPORTANT FEATURES:")

print(
    experimental_importance.head(10).to_string(
        index=False
    )
)

print("\nFIVE NEW EXPERIMENTAL FEATURES:")

new_importance = experimental_importance[
    experimental_importance["Feature"].isin(NEW_FEATURES)
]

print(
    new_importance.to_string(index=False)
)

print("\nFeature importance report saved:")
print(importance_path)