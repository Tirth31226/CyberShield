
# ============================================
# CyberShield - Intelligent Phishing Detection
# Machine Learning Model Training
# ============================================

import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# ============================================
# 1. PROJECT PATHS
# ============================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "dataset" / "processed" / "cleaned_dataset.csv"

MODEL_PATH = PROJECT_ROOT / "ml" / "phishing_model.pkl"

# ============================================
# 2. LOAD DATASET
# ============================================

print("\nLoading phishing dataset...")

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# ============================================
# 3. SELECT FEATURES AND TARGET
# ============================================

FEATURE_COLUMNS = [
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
    "query_len"
]

TARGET_COLUMN = "label"
GROUP_COLUMN = "dom"

X = df[FEATURE_COLUMNS]
y = df[TARGET_COLUMN]
groups = df[GROUP_COLUMN]

print("\nFeature preparation completed!")
print("Number of features:", X.shape[1])
print("Number of records:", X.shape[0])
print("Target distribution:")
print(y.value_counts().sort_index())

# ============================================
# 4. DATA VALIDATION
# ============================================

if X.isnull().sum().sum() > 0:
    raise ValueError("Missing values found in input features.")

if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Invalid target labels. Expected 0 and 1.")

if X.shape[1] != 22:
    raise ValueError("Expected exactly 22 input features.")

print("\nDataset validation successful!")


# ============================================
# 5. STRATIFIED DOMAIN-GROUPED TRAIN / TEST SPLIT
# ============================================

print("\nCreating stratified domain-grouped split...")

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

groups_train = groups.iloc[train_indices]
groups_test = groups.iloc[test_indices]

print("\nData splitting completed!")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining label distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting label distribution:")
print(y_test.value_counts().sort_index())

print("\nTraining phishing percentage:", round(y_train.mean() * 100, 2), "%")
print("Testing phishing percentage:", round(y_test.mean() * 100, 2), "%")

# Verify domain separation
common_domains = set(groups_train).intersection(set(groups_test))

print("\nCommon domains:", len(common_domains))

if len(common_domains) != 0:
    raise ValueError("Domain leakage detected!")

print("Domain separation verified successfully!")


# ============================================
# 6. TRAINING / VALIDATION SPLIT
# ============================================

print("\nCreating training and validation split...")

validation_splitter = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=42
)

train_sub_indices, val_indices = next(
    validation_splitter.split(
        X_train,
        y_train,
        groups=groups_train
    )
)

X_train_final = X_train.iloc[train_sub_indices]
X_val = X_train.iloc[val_indices]

y_train_final = y_train.iloc[train_sub_indices]
y_val = y_train.iloc[val_indices]

groups_train_final = groups_train.iloc[train_sub_indices]
groups_val = groups_train.iloc[val_indices]

print("\nTraining and validation split completed!")

print("Model training records:", len(X_train_final))
print("Validation records:", len(X_val))
print("Final testing records:", len(X_test))

print("\nTraining label distribution:")
print(y_train_final.value_counts().sort_index())

print("\nValidation label distribution:")
print(y_val.value_counts().sort_index())

# Verify domain separation
if set(groups_train_final).intersection(set(groups_val)):
    raise ValueError("Domain leakage between training and validation!")

if set(groups_train_final).intersection(set(groups_test)):
    raise ValueError("Domain leakage between training and testing!")

if set(groups_val).intersection(set(groups_test)):
    raise ValueError("Domain leakage between validation and testing!")

print("\nAll three datasets have separate domains!")


# ============================================
# 7. INITIALIZE MACHINE LEARNING MODELS
# ============================================

print("\nInitializing machine learning models...")

models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        ))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        max_depth=20,
        min_samples_leaf=2,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

print("Models initialized successfully!")

# ============================================
# 8. TRAIN AND VALIDATE MODELS
# ============================================

print("\nStarting model training...")

results = {}

for model_name, model in models.items():

    print("\n" + "=" * 50)
    print("Training:", model_name)
    print("=" * 50)

    # Train model
    model.fit(X_train_final, y_train_final)

    # Predict validation data
    y_pred = model.predict(X_val)

    # Get phishing probabilities
    y_prob = model.predict_proba(X_val)[:, 1]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_val, y_pred)

    precision = precision_score(
        y_val, y_pred, zero_division=0
    )

    recall = recall_score(
        y_val, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_val, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(y_val, y_prob)

    # Store results
    results[model_name] = {
        "model": model,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc
    }

    print("\nValidation Results:")
    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1-score :", round(f1, 4))
    print("ROC-AUC  :", round(roc_auc, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, y_pred))

    print("\nClassification Report:")
    print(classification_report(
        y_val,
        y_pred,
        target_names=["Legitimate", "Phishing"],
        zero_division=0
    ))

# ============================================
# 9. COMPARE MODEL PERFORMANCE
# ============================================

print("\n" + "=" * 60)
print("MODEL COMPARISON - VALIDATION DATA")
print("=" * 60)

for model_name, result in results.items():

    print(
        f"{model_name:22} | "
        f"Precision: {result['precision']:.4f} | "
        f"Recall: {result['recall']:.4f} | "
        f"F1: {result['f1_score']:.4f} | "
        f"ROC-AUC: {result['roc_auc']:.4f}"
    )

# Select model using phishing-class F1-score
best_model_name = max(
    results,
    key=lambda name: results[name]["f1_score"]
)

best_model = results[best_model_name]["model"]

print("\nBest model:", best_model_name)
print(
    "Best validation F1-score:",
    round(results[best_model_name]["f1_score"], 4)
)

# ============================================
# 10. FINAL MODEL EVALUATION
# ============================================

print("\n" + "=" * 60)
print("FINAL MODEL EVALUATION")
print("=" * 60)

print("\nRetraining best model using training + validation data...")

# Train selected model on complete training data
best_model.fit(X_train, y_train)

print("Final model training completed!")

# Predict untouched test data
y_test_pred = best_model.predict(X_test)

y_test_prob = best_model.predict_proba(X_test)[:, 1]

# Calculate final metrics
test_accuracy = accuracy_score(y_test, y_test_pred)

test_precision = precision_score(
    y_test, y_test_pred, zero_division=0
)

test_recall = recall_score(
    y_test, y_test_pred, zero_division=0
)

test_f1 = f1_score(
    y_test, y_test_pred, zero_division=0
)

test_roc_auc = roc_auc_score(y_test, y_test_prob)

print("\nFinal Test Results:")
print("Selected Model:", best_model_name)
print("Accuracy :", round(test_accuracy, 4))
print("Precision:", round(test_precision, 4))
print("Recall   :", round(test_recall, 4))
print("F1-score :", round(test_f1, 4))
print("ROC-AUC  :", round(test_roc_auc, 4))

print("\nFinal Confusion Matrix:")
print(confusion_matrix(y_test, y_test_pred))

print("\nFinal Classification Report:")
print(classification_report(
    y_test,
    y_test_pred,
    target_names=["Legitimate", "Phishing"],
    zero_division=0
))

# ============================================
# 11. SAVE FINAL TRAINED MODEL
# ============================================

print("\nSaving final trained model...")

model_bundle = {
    "model": best_model,
    "feature_columns": FEATURE_COLUMNS,
    "model_name": best_model_name,
    "threshold": 0.5
}

joblib.dump(model_bundle, MODEL_PATH)

print("\nModel saved successfully!")
print("Model location:", MODEL_PATH)
print("Model:", best_model_name)
print("Number of features:", len(FEATURE_COLUMNS))

print("\nCyberShield model training completed successfully!")