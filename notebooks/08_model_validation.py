
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    RocCurveDisplay
)


# --------------------------------------------------
# 1. PATHS AND DATASET
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR / "dataset" / "processed" /
    "ecommerce_with_synthetic_features_v2.csv"
)

MODEL_DIR = BASE_DIR / "outputs" / "models_corrected"
OUTPUT_DIR = BASE_DIR / "outputs" / "validation_corrected"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading corrected dataset...")
df = pd.read_csv(DATA_FILE)

print("Total sessions:", len(df))
print("Purchase sessions:", df["purchased"].sum())


# --------------------------------------------------
# 2. FEATURES
# --------------------------------------------------

numeric_features = [
    "product_page_views",
    "session_duration",
    "cart_additions",
    "product_price",
    "prior_orders_observed"
]

categorical_features = ["product_category"]

features = numeric_features + categorical_features


# --------------------------------------------------
# 3. RECREATE CLASSIFICATION TEST SPLIT
# --------------------------------------------------

print("\n========== CLASSIFICATION VALIDATION ==========")

X = df[features].copy()
y = df["purchased"].copy()
groups = df["visitor_id"]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

train_visitors = set(groups.iloc[train_idx])
test_visitors = set(groups.iloc[test_idx])

overlap = train_visitors.intersection(test_visitors)

print("Training sessions:", len(X_train))
print("Testing sessions:", len(X_test))
print("Training purchases:", y_train.sum())
print("Testing purchases:", y_test.sum())
print("Visitor overlap:", len(overlap))

if len(overlap) != 0:
    raise ValueError("Data leakage: visitors appear in both sets!")

print("Visitor separation verified.")


# --------------------------------------------------
# 4. CLASSIFICATION MODEL VALIDATION
# --------------------------------------------------

classification_models = {
    "Logistic Regression": "Logistic_Regression.pkl",
    "KNN Classifier": "KNN_Classifier.pkl",
    "Random Forest Classifier": "Random_Forest_Classifier.pkl"
}

classification_results = []

plt.figure(figsize=(9, 7))

for name, filename in classification_models.items():

    print(f"\nValidating {name}...")

    model_path = MODEL_DIR / filename
    pipeline = joblib.load(model_path)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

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
    auc = roc_auc_score(y_test, probabilities)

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
    print("ROC AUC:", round(auc, 4))

    # Save individual predictions
    prediction_df = pd.DataFrame({
        "actual": y_test.to_numpy(),
        "predicted": predictions,
        "purchase_probability": probabilities
    })

    prediction_df.to_csv(
        OUTPUT_DIR / f"{filename.replace('.pkl', '_predictions.csv')}",
        index=False
    )

    # Plot confusion matrix
    cm = confusion_matrix(y_test, predictions)

    if name == "Random Forest Classifier":
        print("\nRandom Forest Confusion Matrix:")
        print(cm)

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["No Purchase", "Purchase"]
        )

        display.plot()
        plt.title("Random Forest Confusion Matrix")
        plt.tight_layout()
        plt.savefig(
            OUTPUT_DIR / "random_forest_confusion_matrix.png"
        )
        plt.close()

    # Add ROC curve
    RocCurveDisplay.from_predictions(
        y_test,
        probabilities,
        name=name
    )

plt.title("Classification ROC Curves")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "classification_roc_curves.png")
plt.close()


# Save classification metrics
classification_df = pd.DataFrame(classification_results)

classification_df.to_csv(
    OUTPUT_DIR / "classification_validation.csv",
    index=False
)

print("\nClassification validation results:")
print(classification_df)


# --------------------------------------------------
# 5. RECREATE REGRESSION TEST SPLIT
# --------------------------------------------------

print("\n========== REGRESSION VALIDATION ==========")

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

reg_train_visitors = set(groups_reg.iloc[reg_train_idx])
reg_test_visitors = set(groups_reg.iloc[reg_test_idx])

reg_overlap = reg_train_visitors.intersection(reg_test_visitors)

print("Regression visitor overlap:", len(reg_overlap))

if len(reg_overlap) != 0:
    raise ValueError("Regression visitor leakage detected!")


# --------------------------------------------------
# 6. REGRESSION MODEL VALIDATION
# --------------------------------------------------

regression_models = {
    "Linear Regression": "Linear_Regression.pkl",
    "Random Forest Regressor": "Random_Forest_Regressor.pkl"
}

print("\nChecking regression model files:")

for filename in regression_models.values():
    model_path = MODEL_DIR / filename
    print(filename, "->", model_path.exists())

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

regression_results = []
rf_actual = None
rf_predicted = None

for name, filename in regression_models.items():

    print(f"\nValidating {name}...")

    pipeline = joblib.load(MODEL_DIR / filename)

    predictions = pipeline.predict(X_reg_test)

    mae = mean_absolute_error(y_reg_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_reg_test, predictions)
    )

    r2 = r2_score(y_reg_test, predictions)

    regression_results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

    prediction_df = pd.DataFrame({
        "actual_order_value": y_reg_test.to_numpy(),
        "predicted_order_value": predictions
    })

    prediction_df.to_csv(
        OUTPUT_DIR / f"{filename.replace('.pkl', '_predictions.csv')}",
        index=False
    )

    if name == "Random Forest Regressor":
        rf_actual = y_reg_test.to_numpy()
        rf_predicted = predictions


# Save regression metrics
regression_df = pd.DataFrame(regression_results)

regression_df.to_csv(
    OUTPUT_DIR / "regression_validation.csv",
    index=False
)

print("\nRegression validation results:")
print(regression_df)


# --------------------------------------------------
# 7. ACTUAL VS PREDICTED PLOT
# --------------------------------------------------

plt.figure(figsize=(8, 6))

plt.scatter(
    rf_actual,
    rf_predicted,
    alpha=0.5
)

min_value = min(rf_actual.min(), rf_predicted.min())
max_value = max(rf_actual.max(), rf_predicted.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--"
)

plt.xlabel("Actual Order Value")
plt.ylabel("Predicted Order Value")
plt.title("Random Forest: Actual vs Predicted")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "random_forest_actual_vs_predicted.png"
)

plt.close()


# --------------------------------------------------
# 8. COMPLETION
# --------------------------------------------------

print("\n========== VALIDATION COMPLETED ==========")
print("Validation files saved in:", OUTPUT_DIR)
