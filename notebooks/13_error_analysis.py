
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.inspection import permutation_importance


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR / "dataset" / "processed"
    / "ecommerce_with_synthetic_features_v2.csv"
)

MODEL_DIR = BASE_DIR / "outputs" / "models_corrected"

OUTPUT_DIR = BASE_DIR / "outputs" / "error_analysis"
CHART_DIR = OUTPUT_DIR / "charts"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "product_page_views",
    "session_duration",
    "cart_additions",
    "product_price",
    "prior_orders_observed"
]

CATEGORICAL_FEATURES = ["product_category"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

print("Loading corrected dataset...")

df = pd.read_csv(DATA_FILE)

print("Total sessions:", len(df))


# ============================================================
# 2. CLASSIFICATION ERROR ANALYSIS
# ============================================================

print("\n========== CLASSIFICATION ERROR ANALYSIS ==========")

X = df[FEATURES]
y = df["purchased"].astype(int)
groups = df["visitor_id"]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=RANDOM_STATE
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

test_data = df.iloc[test_idx].copy()

# Load trained Random Forest classifier
classifier_path = MODEL_DIR / "Random_Forest_Classifier.pkl"

classifier = joblib.load(classifier_path)

# Predict test data
y_pred = classifier.predict(X_test)
y_probability = classifier.predict_proba(X_test)[:, 1]

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

print("\nClassification error counts:")
print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

# Save detailed predictions
classification_errors = test_data[
    ["session_id", "visitor_id", "purchased"]
].copy()

classification_errors["predicted_purchase"] = y_pred
classification_errors["purchase_probability"] = y_probability

classification_errors["error_type"] = np.select(
    [
        (y_test.to_numpy() == 0) & (y_pred == 1),
        (y_test.to_numpy() == 1) & (y_pred == 0)
    ],
    [
        "False Positive",
        "False Negative"
    ],
    default="Correct Prediction"
)

classification_errors.to_csv(
    OUTPUT_DIR / "classification_predictions.csv",
    index=False
)

# Save only incorrect predictions
wrong_predictions = classification_errors[
    classification_errors["error_type"] != "Correct Prediction"
]

wrong_predictions.to_csv(
    OUTPUT_DIR / "classification_errors.csv",
    index=False
)

print("\nIncorrect classification predictions:")
print(wrong_predictions["error_type"].value_counts())

# Confusion matrix chart
plt.figure(figsize=(6, 5))

plt.imshow(cm, interpolation="nearest")
plt.title("Random Forest - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.xticks([0, 1], ["No Purchase", "Purchase"])
plt.yticks([0, 1], ["No Purchase", "Purchase"])

for i in range(2):
    for j in range(2):
        plt.text(
            j, i, str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()
plt.savefig(
    CHART_DIR / "classification_confusion_matrix.png",
    dpi=300
)
plt.close()


# ============================================================
# 3. CLASSIFICATION FEATURE IMPORTANCE
# ============================================================

print("\n========== CLASSIFICATION FEATURE IMPORTANCE ==========")

print("Calculating permutation importance...")

classification_importance = permutation_importance(
    classifier,
    X_test,
    y_test,
    scoring="f1",
    n_repeats=5,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

classification_importance_df = pd.DataFrame({
    "Feature": FEATURES,
    "Importance": classification_importance.importances_mean,
    "Importance_Std": classification_importance.importances_std
}).sort_values(
    by="Importance",
    ascending=False
)

print(classification_importance_df)

classification_importance_df.to_csv(
    OUTPUT_DIR / "classification_feature_importance.csv",
    index=False
)

plt.figure(figsize=(9, 5))

plt.barh(
    classification_importance_df["Feature"],
    classification_importance_df["Importance"]
)

plt.xlabel("Decrease in F1 Score")
plt.ylabel("Feature")
plt.title("Classification - Permutation Feature Importance")
plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(
    CHART_DIR / "classification_feature_importance.png",
    dpi=300
)
plt.close()


# ============================================================
# 4. REGRESSION ERROR ANALYSIS
# ============================================================

print("\n========== REGRESSION ERROR ANALYSIS ==========")

# Regression only uses completed purchase sessions
purchase_df = df[df["purchased"] == 1].copy()

X_reg = purchase_df[FEATURES]
y_reg = purchase_df["completed_order_value"]
reg_groups = purchase_df["visitor_id"]

reg_train_idx, reg_test_idx = next(
    splitter.split(X_reg, y_reg, reg_groups)
)

X_reg_test = X_reg.iloc[reg_test_idx]
y_reg_test = y_reg.iloc[reg_test_idx]

reg_test_data = purchase_df.iloc[reg_test_idx].copy()

# Load trained Random Forest regressor
regressor_path = MODEL_DIR / "Random_Forest_Regressor.pkl"

regressor = joblib.load(regressor_path)

# Predictions
y_reg_pred = regressor.predict(X_reg_test)

# Calculate errors
absolute_errors = np.abs(
    y_reg_test.to_numpy() - y_reg_pred
)

residuals = (
    y_reg_test.to_numpy() - y_reg_pred
)

mae = mean_absolute_error(y_reg_test, y_reg_pred)
rmse = np.sqrt(mean_squared_error(y_reg_test, y_reg_pred))
r2 = r2_score(y_reg_test, y_reg_pred)

print("\nRegression performance:")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")

print("\nAbsolute error statistics:")
print(pd.Series(absolute_errors).describe())

# Save regression predictions
regression_predictions = reg_test_data[
    ["session_id", "visitor_id", "completed_order_value"]
].copy()

regression_predictions["predicted_order_value"] = y_reg_pred
regression_predictions["absolute_error"] = absolute_errors
regression_predictions["residual"] = residuals

regression_predictions.to_csv(
    OUTPUT_DIR / "regression_predictions.csv",
    index=False
)

# Identify largest errors
largest_errors = regression_predictions.sort_values(
    by="absolute_error",
    ascending=False
).head(50)

largest_errors.to_csv(
    OUTPUT_DIR / "largest_regression_errors.csv",
    index=False
)

print("\nLargest prediction errors:")
print(largest_errors.head(10))


# ============================================================
# 5. REGRESSION ERROR BY ORDER VALUE RANGE
# ============================================================

print("\n========== ERROR BY ORDER VALUE RANGE ==========")

regression_predictions["order_value_range"] = pd.cut(
    regression_predictions["completed_order_value"],
    bins=[-0.01, 100, 500, 1000, 5000, np.inf],
    labels=[
        "0-100",
        "100-500",
        "500-1000",
        "1000-5000",
        "Above 5000"
    ]
)

error_by_range = regression_predictions.groupby(
    "order_value_range",
    observed=False
).agg(
    Session_Count=("absolute_error", "count"),
    MAE=("absolute_error", "mean"),
    Average_Actual_Value=("completed_order_value", "mean"),
    Average_Predicted_Value=("predicted_order_value", "mean")
).reset_index()

print(error_by_range)

error_by_range.to_csv(
    OUTPUT_DIR / "regression_error_by_order_range.csv",
    index=False
)


# ============================================================
# 6. REGRESSION CHARTS
# ============================================================

# Actual vs predicted
plt.figure(figsize=(7, 6))

plt.scatter(
    y_reg_test,
    y_reg_pred,
    alpha=0.5
)

minimum = min(y_reg_test.min(), y_reg_pred.min())
maximum = max(y_reg_test.max(), y_reg_pred.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual Order Value")
plt.ylabel("Predicted Order Value")
plt.title("Random Forest - Actual vs Predicted")

plt.tight_layout()

plt.savefig(
    CHART_DIR / "actual_vs_predicted.png",
    dpi=300
)
plt.close()


# Residual distribution
plt.figure(figsize=(8, 5))

plt.hist(
    residuals,
    bins=40
)

plt.xlabel("Residual (Actual - Predicted)")
plt.ylabel("Number of Sessions")
plt.title("Regression Residual Distribution")

plt.tight_layout()

plt.savefig(
    CHART_DIR / "regression_residual_distribution.png",
    dpi=300
)
plt.close()


# Absolute error distribution
plt.figure(figsize=(8, 5))

plt.hist(
    absolute_errors,
    bins=40
)

plt.xlabel("Absolute Prediction Error")
plt.ylabel("Number of Sessions")
plt.title("Regression Absolute Error Distribution")

plt.tight_layout()

plt.savefig(
    CHART_DIR / "regression_absolute_errors.png",
    dpi=300
)
plt.close()


# ============================================================
# 7. REGRESSION FEATURE IMPORTANCE
# ============================================================

print("\n========== REGRESSION FEATURE IMPORTANCE ==========")

print("Calculating permutation importance...")

regression_importance = permutation_importance(
    regressor,
    X_reg_test,
    y_reg_test,
    scoring="neg_mean_absolute_error",
    n_repeats=5,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

regression_importance_df = pd.DataFrame({
    "Feature": FEATURES,
    "Importance": regression_importance.importances_mean,
    "Importance_Std": regression_importance.importances_std
}).sort_values(
    by="Importance",
    ascending=False
)

print(regression_importance_df)

regression_importance_df.to_csv(
    OUTPUT_DIR / "regression_feature_importance.csv",
    index=False
)

plt.figure(figsize=(9, 5))

plt.barh(
    regression_importance_df["Feature"],
    regression_importance_df["Importance"]
)

plt.xlabel("Increase in MAE when feature is shuffled")
plt.ylabel("Feature")
plt.title("Regression - Permutation Feature Importance")
plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(
    CHART_DIR / "regression_feature_importance.png",
    dpi=300
)
plt.close()


# ============================================================
# 8. SESSION DURATION OUTLIER ANALYSIS
# ============================================================

print("\n========== SESSION DURATION OUTLIER ANALYSIS ==========")

duration = pd.to_numeric(
    df["session_duration"],
    errors="coerce"
).dropna()

duration_stats = duration.describe(
    percentiles=[0.50, 0.75, 0.90, 0.95, 0.99]
)

print(duration_stats)

p99 = duration.quantile(0.99)

extreme_sessions = df[
    df["session_duration"] > p99
].copy()

print("\n99th percentile duration:", p99)
print("Sessions above 99th percentile:", len(extreme_sessions))

extreme_sessions[
    [
        "session_id",
        "visitor_id",
        "session_duration",
        "product_page_views",
        "cart_additions",
        "purchased"
    ]
].to_csv(
    OUTPUT_DIR / "extreme_duration_sessions.csv",
    index=False
)

plt.figure(figsize=(8, 5))

plt.hist(
    duration,
    bins=50
)

plt.xlabel("Session Duration (seconds)")
plt.ylabel("Number of Sessions")
plt.title("Session Duration Distribution")

plt.tight_layout()

plt.savefig(
    CHART_DIR / "session_duration_distribution.png",
    dpi=300
)
plt.close()


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

summary = pd.DataFrame([
    {
        "Analysis": "Classification",
        "Metric": "Random Forest F1 Score",
        "Value": 2 * tp / (2 * tp + fp + fn)
    },
    {
        "Analysis": "Classification",
        "Metric": "Random Forest ROC AUC",
        "Value": classification_importance_df.shape[0] * 0
        + __import__("sklearn.metrics", fromlist=["roc_auc_score"])
        .roc_auc_score(y_test, y_probability)
    },
    {
        "Analysis": "Regression",
        "Metric": "Random Forest MAE",
        "Value": mae
    },
    {
        "Analysis": "Regression",
        "Metric": "Random Forest RMSE",
        "Value": rmse
    },
    {
        "Analysis": "Regression",
        "Metric": "Random Forest R2",
        "Value": r2
    }
])

summary.to_csv(
    OUTPUT_DIR / "error_analysis_summary.csv",
    index=False
)

print("\n========== ERROR ANALYSIS COMPLETED ==========")

print("Output folder:", OUTPUT_DIR)
print("Charts folder:", CHART_DIR)

print("\nGenerated reports:")
for file in sorted(OUTPUT_DIR.iterdir()):
    if file.is_file():
        print("-", file.name)

print("\nGenerated charts:")
for file in sorted(CHART_DIR.iterdir()):
    print("-", file.name)

