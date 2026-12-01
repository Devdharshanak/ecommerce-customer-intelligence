
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from sklearn.dummy import DummyClassifier, DummyRegressor

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    confusion_matrix
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "ecommerce_with_synthetic_features_v2.csv"
)

MODEL_DIR = BASE_DIR / "outputs" / "models_corrected"
METRICS_DIR = BASE_DIR / "outputs" / "metrics_corrected"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD CORRECTED DATASET
# --------------------------------------------------

print("Loading corrected dataset...")

df = pd.read_csv(DATA_FILE)

print("Total sessions:", len(df))
print("Purchase sessions:", df["purchased"].sum())

print("\nPurchase distribution:")
print(df["purchased"].value_counts())


# --------------------------------------------------
# 3. SELECT FEATURES
# --------------------------------------------------

numeric_features = [
    "product_page_views",
    "session_duration",
    "cart_additions",
    "product_price",
    "prior_orders_observed"
]

categorical_features = [
    "product_category"
]

features = numeric_features + categorical_features

print("\nFeatures used:")
print(features)

print("\nSynthetic features excluded:")
print([
    "discount_percent",
    "device_type",
    "traffic_source"
])


# --------------------------------------------------
# 4. CREATE TRAIN/TEST SPLITTER
# --------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)


# --------------------------------------------------
# 5. CLASSIFICATION DATA
# --------------------------------------------------

print("\n========== CLASSIFICATION ==========")

X = df[features].copy()
y = df["purchased"].copy()
groups = df["visitor_id"]

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("Training sessions:", len(X_train))
print("Testing sessions:", len(X_test))

print("\nTraining purchase distribution:")
print(y_train.value_counts())

print("\nTesting purchase distribution:")
print(y_test.value_counts())

# Verify visitor separation
train_visitors = set(groups.iloc[train_idx])
test_visitors = set(groups.iloc[test_idx])

overlap = train_visitors.intersection(test_visitors)

print("\nVisitor overlap:", len(overlap))

if len(overlap) > 0:
    raise ValueError("Visitor overlap detected!")

print("Visitor separation verified.")


# --------------------------------------------------
# 6. PREPROCESSING
# --------------------------------------------------

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])


# --------------------------------------------------
# 7. CLASSIFICATION MODELS
# --------------------------------------------------

classification_models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "KNN Classifier": KNeighborsClassifier(
        n_neighbors=5,
        weights="distance",
        n_jobs=-1
    ),

    "Random Forest Classifier": RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}

classification_models["Majority Class Baseline"] = DummyClassifier(
    strategy="most_frequent"
)


# --------------------------------------------------
# 8. TRAIN CLASSIFICATION MODELS
# --------------------------------------------------

classification_results = []

for name, model in classification_models.items():

    print(f"\nTraining {name}...")

    # Smaller sample for KNN to reduce runtime
    if name == "KNN Classifier" and len(X_train) > 10000:

        X_fit, _, y_fit, _ = train_test_split(
            X_train,
            y_train,
            train_size=10000,
            stratify=y_train,
            random_state=42
        )

    else:
        X_fit = X_train
        y_fit = y_train

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_fit, y_fit)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    if hasattr(pipeline, "predict_proba"):

        probabilities = pipeline.predict_proba(X_test)[:, 1]

        if len(np.unique(y_test)) == 2:
            auc = roc_auc_score(y_test, probabilities)
        else:
            auc = np.nan

    else:
        auc = np.nan

    classification_results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc
    })

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC AUC:", round(auc, 4) if not np.isnan(auc) else "N/A")

    # Save classification models
    if name != "Majority Class Baseline":

        model_path = (
            MODEL_DIR /
            f"{name.replace(' ', '_')}.pkl"
        )

        joblib.dump(pipeline, model_path)

        print("Model saved:", model_path)

    if name == "Random Forest Classifier":

        print("\nRandom Forest Confusion Matrix:")
        print(confusion_matrix(y_test, predictions))


# Save classification metrics
classification_df = pd.DataFrame(classification_results)

classification_df.to_csv(
    METRICS_DIR / "classification_results.csv",
    index=False
)

print("\nClassification results:")
print(classification_df)


# --------------------------------------------------
# 9. REGRESSION DATA
# --------------------------------------------------

print("\n========== REGRESSION ==========")

# Only completed orders are used
regression_data = df[df["purchased"] == 1].copy()

X_reg = regression_data[features].copy()

y_reg = regression_data["completed_order_value"].copy()

groups_reg = regression_data["visitor_id"]

reg_train_idx, reg_test_idx = next(
    splitter.split(X_reg, y_reg, groups_reg)
)

X_reg_train = X_reg.iloc[reg_train_idx]
X_reg_test = X_reg.iloc[reg_test_idx]

y_reg_train = y_reg.iloc[reg_train_idx]
y_reg_test = y_reg.iloc[reg_test_idx]

print("Completed orders:", len(regression_data))
print("Training orders:", len(X_reg_train))
print("Testing orders:", len(X_reg_test))

# Verify regression visitor separation
reg_train_visitors = set(groups_reg.iloc[reg_train_idx])
reg_test_visitors = set(groups_reg.iloc[reg_test_idx])

reg_overlap = reg_train_visitors.intersection(reg_test_visitors)

print("Regression visitor overlap:", len(reg_overlap))

if len(reg_overlap) > 0:
    raise ValueError("Regression visitor overlap detected!")

print("Regression visitor separation verified.")


# --------------------------------------------------
# 10. REGRESSION MODELS
# --------------------------------------------------

regression_models = {

    "Linear Regression": LinearRegression(),

    "Random Forest Regressor": RandomForestRegressor(
        n_estimators=150,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}

regression_models["Mean Value Baseline"] = DummyRegressor(
    strategy="mean"
)


# --------------------------------------------------
# 11. TRAIN REGRESSION MODELS
# --------------------------------------------------

regression_results = []

for name, model in regression_models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_reg_train, y_reg_train)

    predictions = pipeline.predict(X_reg_test)

    mae = mean_absolute_error(
        y_reg_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_reg_test, predictions)
    )

    r2 = r2_score(
        y_reg_test,
        predictions
    )

    regression_results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

    # Save regression models in corrected folder
    if name != "Mean Value Baseline":

        model_path = (
            MODEL_DIR /
            f"{name.replace(' ', '_')}.pkl"
        )

        joblib.dump(pipeline, model_path)

        print("Model saved:", model_path)


# Save regression metrics
regression_results_df = pd.DataFrame(regression_results)

regression_results_df.to_csv(
    METRICS_DIR / "regression_results.csv",
    index=False
)

print("\nRegression results:")
print(regression_results_df)


# --------------------------------------------------
# 12. VERIFY ALL FIVE SAVED MODELS
# --------------------------------------------------

print("\n========== SAVED MODEL VERIFICATION ==========")

expected_models = [
    "Logistic_Regression.pkl",
    "KNN_Classifier.pkl",
    "Random_Forest_Classifier.pkl",
    "Linear_Regression.pkl",
    "Random_Forest_Regressor.pkl"
]

all_models_saved = True

for filename in expected_models:

    model_path = MODEL_DIR / filename

    if model_path.exists():
        print("[OK] ", filename)
    else:
        print("[MISSING] ", filename)
        all_models_saved = False

if not all_models_saved:
    raise FileNotFoundError(
        "One or more expected models were not saved."
    )


# --------------------------------------------------
# 13. COMPLETION
# --------------------------------------------------

print("\n========== MODEL TRAINING COMPLETED ==========")

print("All five models saved in:", MODEL_DIR)

print("Classification metrics saved in:",
      METRICS_DIR / "classification_results.csv")

print("Regression metrics saved in:",
      METRICS_DIR / "regression_results.csv")
