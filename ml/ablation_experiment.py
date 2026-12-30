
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
)
from sklearn.model_selection import StratifiedGroupKFold


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    BASE_DIR
    / "dataset"
    / "processed"
    / "cleaned_dataset.csv"
)

OUTPUT_DIR = BASE_DIR / "ml" / "evaluation"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# --------------------------------------------------
# 2. REUSABLE TLD EXTRACTOR
# --------------------------------------------------

extractor = TLDExtract(
    include_psl_private_domains=False
)


# --------------------------------------------------
# 3. FEATURE DEFINITIONS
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

TOP_TWO_FEATURES = [
    "subdomain_length",
    "subdomain_entropy",
]

ALL_NEW_FEATURES = [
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
# 4. ENTROPY CALCULATION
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
# 5. EXPERIMENTAL FEATURE EXTRACTION
# --------------------------------------------------

def extract_experimental_features(url):

    parsed = urlparse(url)

    hostname = (parsed.hostname or "").lower()

    extracted = extractor(url)

    subdomain = (extracted.subdomain or "").lower()

    searchable_text = hostname + " " + parsed.path.lower()

    tokens = {
        token
        for token in re.split(
            r"[^a-z0-9]+",
            searchable_text,
        )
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
# 6. LOAD AND VALIDATE DATASET
# --------------------------------------------------

print("\nLoading cleaned dataset...")

if not DATASET_PATH.exists():

    raise FileNotFoundError(DATASET_PATH)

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
        f"Missing columns: {missing_columns}"
    )

if df[BASE_FEATURES].isnull().any().any():

    raise ValueError("Missing baseline feature values.")

if df["url"].isnull().any():

    raise ValueError("Missing URL values.")

if df["dom"].isnull().any():

    raise ValueError("Missing domain values.")

if not set(df["label"].unique()).issubset({0, 1}):

    raise ValueError("Unexpected target labels.")


# --------------------------------------------------
# 7. GENERATE FIVE NEW FEATURES
# --------------------------------------------------

print("\nGenerating experimental features...")

new_feature_data = []

for url in tqdm(
    df["url"],
    total=len(df),
    desc="Feature extraction",
    unit="URL",
):

    new_feature_data.append(
        extract_experimental_features(url)
    )

new_features_df = pd.DataFrame(
    new_feature_data,
    columns=ALL_NEW_FEATURES,
    index=df.index,
)

df = pd.concat(
    [df, new_features_df],
    axis=1,
)

if df[ALL_NEW_FEATURES].isnull().any().any():

    raise ValueError("Missing experimental feature values.")

print("Feature extraction completed.")


# --------------------------------------------------
# 8. PREPARE TARGET AND GROUPS
# --------------------------------------------------

y = df["label"].astype(int)

groups = df["dom"]


# --------------------------------------------------
# 9. REPRODUCIBLE GROUPED SPLIT
# --------------------------------------------------

print("\nCreating domain-grouped splits...")

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

train_indices, _ = next(
    splitter.split(
        df[BASE_FEATURES],
        y,
        groups=groups,
    )
)

X_train_base = df[BASE_FEATURES].iloc[train_indices]

y_train = y.iloc[train_indices]

groups_train = groups.iloc[train_indices]


validation_splitter = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=42,
)

train_sub_indices, val_indices = next(
    validation_splitter.split(
        X_train_base,
        y_train,
        groups=groups_train,
    )
)

train_rows = X_train_base.index[train_sub_indices]

val_rows = X_train_base.index[val_indices]

train_groups = set(groups.loc[train_rows])

val_groups = set(groups.loc[val_rows])

if train_groups.intersection(val_groups):

    raise ValueError("Domain leakage detected.")


print("Training records:", len(train_rows))

print("Validation records:", len(val_rows))

print("Domain overlap: 0")


# --------------------------------------------------
# 10. DEFINE THREE EXPERIMENTS
# --------------------------------------------------

EXPERIMENTS = {

    "Model A - Baseline 22": BASE_FEATURES,

    "Model B - Top 2 Added": (
        BASE_FEATURES + TOP_TWO_FEATURES
    ),

    "Model C - All 5 Added": (
        BASE_FEATURES + ALL_NEW_FEATURES
    ),

}


# --------------------------------------------------
# 11. TRAIN AND EVALUATE
# --------------------------------------------------

results = []

for model_name, feature_columns in EXPERIMENTS.items():

    print("\n" + "=" * 70)

    print(model_name)

    print("Feature count:", len(feature_columns))

    print("=" * 70)

    X_train = df.loc[
        train_rows,
        feature_columns,
    ]

    X_val = df.loc[
        val_rows,
        feature_columns,
    ]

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


    print("\nTraining model...")

    model.fit(
        X_train,
        y_train_final,
    )


    print("Generating predictions...")

    predictions = model.predict(X_val)

    probabilities = model.predict_proba(X_val)[:, 1]


    metrics = {
        "Model": model_name,

        "Feature_Count": len(feature_columns),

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

        "F1_Score": f1_score(
            y_val,
            predictions,
            zero_division=0,
        ),

        "ROC_AUC": roc_auc_score(
            y_val,
            probabilities,
        ),
    }

    results.append(metrics)


    print("\nModel results:")

    for key, value in metrics.items():

        if key == "Model":
            continue

        if isinstance(value, float):

            print(f"{key:<15}: {value:.4f}")

        else:

            print(f"{key:<15}: {value}")


# --------------------------------------------------
# 12. FINAL COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 85)

print("CYBERSHIELD - FEATURE ABLATION COMPARISON")

print("=" * 85)

print(
    results_df.round(4).to_string(index=False)
)


# --------------------------------------------------
# 13. SAVE RESULTS
# --------------------------------------------------

output_path = (
    OUTPUT_DIR / "feature_ablation_results.csv"
)

results_df.to_csv(
    output_path,
    index=False,
)

print("\nResults saved to:")

print(output_path)


# --------------------------------------------------
# 14. FINAL STATUS
# --------------------------------------------------

print("\n" + "=" * 85)

print("FEATURE ABLATION EXPERIMENT COMPLETED")

print("=" * 85)

print("Models evaluated: 3")

print("Baseline features: 22")

print("Top-two features: 24")

print("All experimental features: 27")

print("Original model: NOT MODIFIED")

print("Backend: NOT MODIFIED")

print("Previously inspected test split: NOT USED")
