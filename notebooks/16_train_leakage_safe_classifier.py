
import joblib
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR / "dataset" / "processed"
    / "ecommerce_leakage_safe_5min.csv"
)

MODEL_DIR = BASE_DIR / "outputs" / "models_leakage_safe"
METRICS_DIR = BASE_DIR / "outputs" / "metrics_leakage_safe"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("Loading leakage-safe dataset...")

df = pd.read_csv(DATA_FILE)

print("Total sessions:", len(df))
print("Target distribution:")
print(df["purchased_after_cutoff"].value_counts())

# --------------------------------------------------
# 3. SELECT FEATURES
# --------------------------------------------------

numeric_features = [
    "product_page_views",
    "session_duration",
    "cart_additions",
    "product_price"
]

categorical_features = [
    "product_category"
]

features = numeric_features + categorical_features

X = df[features]
y = df["purchased_after_cutoff"].astype(int)

groups = df["visitor_id"]

# --------------------------------------------------
# 4. VISITOR-BASED TRAIN TEST SPLIT
# --------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

train_visitors = set(groups.iloc[train_idx])
test_visitors = set(groups.iloc[test_idx])

overlap = train_visitors.intersection(test_visitors)

print("\nTraining sessions:", len(X_train))
print("Testing sessions:", len(X_test))
print("Visitor overlap:", len(overlap))

if overlap:
    raise ValueError("Visitor leakage detected!")

# --------------------------------------------------
# 5. PREPROCESSING PIPELINE
# --------------------------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])
# --------------------------------------------------
# 6. LOGISTIC REGRESSION HYPERPARAMETER TUNING
# --------------------------------------------------

print("\nTuning Logistic Regression...")

# Split training data into training and validation groups
train_groups = groups.iloc[train_idx]

tuning_splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

subtrain_idx, val_idx = next(
    tuning_splitter.split(
        X_train,
        y_train,
        groups=train_groups
    )
)

X_subtrain = X_train.iloc[subtrain_idx]
X_val = X_train.iloc[val_idx]

y_subtrain = y_train.iloc[subtrain_idx]
y_val = y_train.iloc[val_idx]

# Try different regularization strengths
c_values = [0.01, 0.1, 1, 10, 100]

# Try different probability thresholds
thresholds = np.arange(0.10, 0.91, 0.01)

best_f1 = -1
best_c = None
best_threshold = 0.5

for c in c_values:

    tuning_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(
            C=c,
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    tuning_pipeline.fit(X_subtrain, y_subtrain)

    val_probabilities = tuning_pipeline.predict_proba(X_val)[:, 1]

    for threshold in thresholds:

        val_predictions = (
            val_probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_val,
            val_predictions,
            zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_c = c
            best_threshold = threshold

print("\nBest Logistic Regression Settings:")
print("Best C:", best_c)
print("Best Threshold:", round(best_threshold, 2))
print("Validation F1 Score:", round(best_f1, 4))

# Train the selected model again using the complete training set
best_lr_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(
        C=best_c,
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

best_lr_pipeline.fit(X_train, y_train)

# Save the selected threshold
joblib.dump(
    best_threshold,
    MODEL_DIR / "logistic_regression_threshold.pkl"
)

# --------------------------------------------------
# 7. DEFINE OTHER MODELS
# --------------------------------------------------

models = {
    "KNN": KNeighborsClassifier(
        n_neighbors=5,
        weights="distance",
        n_jobs=-1
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Majority Baseline": DummyClassifier(
        strategy="most_frequent"
    )
}

# --------------------------------------------------
# 8. TRAIN AND EVALUATE
# --------------------------------------------------

results = []

# Include the tuned Logistic Regression model
all_models = {
    "Logistic Regression": best_lr_pipeline,
    **models
}

for name, model in all_models.items():

    print(f"\nEvaluating {name}...")

    if name != "Logistic Regression":

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

    else:
        pipeline = model

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    # Use tuned threshold for Logistic Regression
    if name == "Logistic Regression":
        predictions = (
            probabilities >= best_threshold
        ).astype(int)
    else:
        predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    roc_auc = roc_auc_score(y_test, probabilities)

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC AUC:", round(roc_auc, 4))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc
    })

    safe_name = name.lower().replace(" ", "_")

    joblib.dump(
        pipeline,
        MODEL_DIR / f"{safe_name}.pkl"
    )

    pd.DataFrame({
        "actual": y_test.values,
        "predicted": predictions,
        "purchase_probability": probabilities
    }).to_csv(
        METRICS_DIR / f"{safe_name}_predictions.csv",
        index=False
    )

    if name == "Random Forest":

        cm = confusion_matrix(y_test, predictions)

        print("\nRandom Forest Confusion Matrix:")
        print(cm)

        np.save(
            METRICS_DIR / "random_forest_confusion_matrix.npy",
            cm
        )

# --------------------------------------------------
# 9. SAVE COMPARISON RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    METRICS_DIR / "classification_results.csv",
    index=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

print("\nAll models saved successfully!")
print("Model directory:", MODEL_DIR)

# --------------------------------------------------
# 8. SAVE COMPARISON RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    METRICS_DIR / "classification_results.csv",
    index=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

print("\nAll models saved successfully!")
print("Model directory:", MODEL_DIR)
