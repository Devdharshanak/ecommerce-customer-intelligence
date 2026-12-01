# E-Commerce Customer Intelligence Using Machine Learning

## 1. Project Overview

E-Commerce Customer Intelligence is a Machine Learning project designed to analyse customer shopping sessions and develop predictive models for purchase conversion and completed order value estimation.

The project uses the REES46 E-Commerce Behavior dataset from October 2019. Raw customer activity events are processed, cleaned, and transformed into session-level features for analysis and model development.

The system addresses two business problems:

1. **Purchase Conversion Prediction:** Predict whether a visitor will make a purchase after the first five minutes of a shopping session.
2. **Completed Order Value Prediction:** Estimate the value of a completed order using session-level information.

A Streamlit dashboard provides an interactive interface for testing the trained models.

## 2. Project Objectives

- Analyse e-commerce customer browsing and shopping behaviour.
- Inspect, sample, and clean raw event data.
- Transform individual customer events into session-level information.
- Perform exploratory data analysis (EDA).
- Identify sampling bias and potential prediction leakage.
- Develop classification models for purchase conversion prediction.
- Develop regression models for completed order value estimation.
- Evaluate models using appropriate performance metrics.
- Demonstrate potential business applications through an interactive dashboard.

## 3. Dataset Description

**Dataset:** REES46 E-Commerce Behavior Data – October 2019

**Original dataset size:** 42,448,764 event records.

**Initial sampled dataset size:** 50,000 event records.

The original dataset contains customer activity events such as product views, cart additions, and purchases.

### Original Dataset Columns

| Column | Description |
|---|---|
| event_time | Time of customer activity |
| event_type | Type of activity |
| product_id | Product identifier |
| category_id | Product category identifier |
| category_code | Product category |
| brand | Product brand |
| price | Product price |
| user_id | Customer identifier |
| user_session | Shopping session identifier |

### Dataset Sampling and Session Recovery

The initial dataset was reduced to 50,000 event records.

| Event | Sampled records |
|---|---:|
| View | 48,034 |
| Cart | 1,091 |
| Purchase | 875 |
| **Total** | **50,000** |

An initial audit identified that random event-level sampling could produce incomplete shopping sessions. To address this issue, complete event histories were recovered for the selected sessions.

The resulting complete-session dataset contains:

- **49,606** shopping sessions.
- **47,660** unique visitors.
- **710,405** event records.
- **5,464** sessions containing purchase events.

### Engineered Features

| Feature | Description |
|---|---|
| session_id | Unique shopping session |
| visitor_id | Customer identifier |
| event_time | Session starting timestamp |
| product_category | Product category |
| product_page_views | Number of product views |
| session_duration | Duration calculated from session events |
| cart_additions | Number of cart events |
| product_price | Aggregated product price feature |
| prior_orders_observed | Earlier purchase sessions observed in the selected sample |
| purchased | Purchase indicator (0 or 1) |
| completed_order_value | Sum of purchase-event prices within a session |

### Synthetic Features

The original dataset did not contain three fields required by the project specification. These were generated using documented assumptions.

| Feature | Generated values |
|---|---|
| discount_percent | 0%, 5%, 10%, 15%, 20%, 25%, 30% |
| device_type | Mobile, Desktop, Tablet |
| traffic_source | Organic Search, Paid Search, Direct, Social Media, Referral |

Each synthetic feature has a corresponding metadata flag.

**Important:** These features are simulated. They do not represent actual customer information or observed shopping behaviour. They are excluded from the primary predictive models.

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit
- VS Code

## 5. Project Workflow

### Step 1: Dataset Inspection
Inspected the original dataset, identified columns, checked data types, and analysed event distributions.

### Step 2: Data Sampling
Reduced the original dataset to 50,000 event records for manageable processing.

### Step 3: Data Cleaning
Converted timestamps and prices into appropriate formats and handled missing values.

### Step 4: Session-Level Feature Engineering
Grouped customer events by session and generated session-level features.

### Step 5: Synthetic Feature Generation
Generated discount percentage, device type, and traffic source using documented assumptions.

### Step 6: Exploratory Data Analysis
Analysed purchase distribution, numerical features, product categories, missing values, and correlations.

### Step 7: Sampling Bias Audit and Complete-Session Recovery
Identified incomplete sessions caused by random event-level sampling and recovered complete event histories for selected sessions.

### Step 8: Data Validation and Leakage Audits
Examined event timing, purchase-related features, and potential information leakage to improve the reliability of the prediction datasets.

### Step 9: Leakage-Safe Classification Dataset
Created a five-minute observation window for purchase prediction. Only events occurring within the first five minutes were used as model input features.

### Step 10: Model Training and Evaluation
Trained classification and regression models using preprocessing pipelines and visitor-based training/testing separation.

### Step 11: Error Analysis
Examined classification errors, feature importance, regression errors, and prediction performance across order-value ranges.

### Step 12: Interactive Dashboard
Developed a Streamlit application to demonstrate purchase prediction and completed order value estimation.

## 6. Machine Learning Algorithms

### A. Classification – Purchase Conversion Prediction

**Objective:** Predict whether a visitor will purchase after the first five minutes of a shopping session.

The classification dataset contains 46,983 eligible sessions.

Sessions with a purchase within the first five minutes were excluded because the prediction is intended to happen after that observation window.

Target distribution:

| Target | Sessions |
|---|---:|
| No purchase after cutoff (0) | 44,142 |
| Purchase after cutoff (1) | 2,841 |
| **Total** | **46,983** |

Algorithms used:

1. Logistic Regression
2. K-Nearest Neighbors (KNN) Classifier
3. Random Forest Classifier
4. Majority Class Baseline

Evaluation metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix

The dataset is split using visitor-based grouping to prevent the same visitor from appearing in both training and testing sets.

### B. Regression – Completed Order Value Prediction

**Objective:** Estimate the value of a completed order.

Algorithms used:

1. Linear Regression
2. Random Forest Regressor
3. Mean Value Baseline

Regression is performed on completed purchase sessions using full-session features. It is a separate task from the five-minute purchase prediction model.

Evaluation metrics:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

## 7. Model Performance

### A. Leakage-Safe Classification Results

The following results are from the five-minute leakage-safe classification experiment.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 59.81% | 8.56% | 62.38% | 15.05% | 0.6582 |
| KNN Classifier | 92.83% | 12.50% | 4.28% | 6.38% | 0.5737 |
| Random Forest Classifier | 91.63% | 19.61% | 15.08% | 17.05% | 0.6325 |
| Majority Class Baseline | 94.29% | 0% | 0% | 0% | 0.5000 |

**Interpretation:**

- Logistic Regression achieved the highest recall among the trained classifiers.
- Random Forest achieved the highest F1 score among the trained classifiers.
- The majority baseline achieved high accuracy because most sessions belong to the non-purchase class, but it failed to identify any purchase cases.
- The classification results show that predicting purchases from early-session behaviour remains challenging.

Accuracy alone is therefore not a sufficient measure of model performance for this imbalanced dataset.

### B. Regression Results

The following results are from the corrected full-session regression experiment.

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 207.77 | 445.94 | 0.5227 |
| Random Forest Regressor | 189.80 | 436.54 | 0.5426 |
| Mean Value Baseline | 375.83 | 646.66 | -0.0037 |

**Interpretation:**

- Random Forest Regressor achieved the lowest MAE and RMSE.
- It also achieved the highest R² score among the evaluated regression models.
- The model performed better than the mean-value baseline.
- Error analysis identified greater prediction errors for higher-value orders.

The regression experiment uses full-session information and should not be interpreted as a five-minute order-value prediction model.

## 8. Project Structure

The project contains the following major files and directories:

```text
Ecommerce_Customer_Intelligence/
│
├── app.py
├── README.md
├── requirements.txt
├── data_dictionary.md
├── inspect_dataset.py
│
├── dataset/
│   ├── raw/
│   │   └── 2019-Oct.csv
│   │
│   ├── processed/
│   │   ├── ecommerce_50000_rows.csv
│   │   ├── ecommerce_cleaned.csv
│   │   ├── ecommerce_complete_sessions.csv
│   │   ├── ecommerce_session_level.csv
│   │   ├── ecommerce_session_level_v2.csv
│   │   ├── ecommerce_with_synthetic_features.csv
│   │   ├── ecommerce_with_synthetic_features_v2.csv
│   │   └── ecommerce_leakage_safe_5min.csv
│   │
│   └── synthetic_data/
│       └── synthetic_feature_rules.md
│
├── notebooks/
│   ├── 01_dataset_inspection.py
│   ├── 02_data_sampling.py
│   ├── 03_data_cleaning.py
│   ├── 04_session_feature_engineering.py
│   ├── 05_generate_synthetic_features.py
│   ├── 06_exploratory_data_analysis.py
│   ├── 07_train_and_evaluate_model.py
│   ├── 08_model_validation.py
│   ├── 09_sampling_bias_audit.py
│   ├── 10_build_complete_session_sample.py
│   ├── 11_rebuild_session_features.py
│   ├── 12_generate_features_and_eda.py
│   ├── 13_error_analysis.py
│   ├── 14_prediction_leakage_audit.py
│   ├── 15_build_leakage_safe_dataset.py
│   └── 16_train_leakage_safe_classifier.py
│
├── outputs/
│   ├── eda/
│   ├── eda_corrected/
│   ├── error_analysis/
│   ├── metrics/
│   ├── metrics_corrected/
│   ├── metrics_leakage_safe/
│   ├── models/
│   ├── models_corrected/
│   ├── models_leakage_safe/
│   ├── prediction_leakage_audit/
│   ├── validation/
│   └── validation_corrected/
│
└── src/
```

## 9. Installation and Execution

### Prerequisites

- Python 3.10 or above
- Visual Studio Code
- Python extension for VS Code

### Step 1: Open the Project

Open the project directory in VS Code.

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Dashboard

From the project root directory:

```bash
python -m streamlit run app.py
```

The dashboard provides:

- Dashboard Overview
- Purchase Prediction
- Completed Order Value Prediction

### Step 5: Run the Processing Scripts

The Python scripts are located inside the `notebooks/` directory.

Run the data preparation and modelling scripts according to their dependencies. The later scripts perform complete-session recovery, validation, leakage auditing, and leakage-safe model training.

The raw dataset must be downloaded separately and placed at:

```text
dataset/raw/2019-Oct.csv
```

Previously generated processed datasets and trained model files are included in their respective directories.

## 10. Business Applications

The proposed system demonstrates potential applications in:

- Purchase conversion analysis.
- Customer shopping behaviour analysis.
- Marketing campaign planning.
- Revenue estimation.
- Sales and business performance analysis.
- Customer engagement strategies.

These are potential applications. The prototype has not been validated for production business decisions.

## 11. Limitations

1. The original dataset was initially sampled at the event level. Complete event histories were subsequently recovered for selected sessions, but the resulting dataset is still based on a selected sample rather than the entire original population.
2. Discount percentage, device type, and traffic source are synthetic and are not used in the primary predictive models.
3. Prior order counts represent purchase sessions observed in the selected sample, not verified lifetime customer history.
4. The five-minute classification dataset is imbalanced, with approximately 6.05% positive cases.
5. Classification performance remains limited, particularly in precision and F1 score.
6. The regression model has improved performance over the baseline, but prediction errors increase for higher-value orders.
7. Completed order value is calculated by summing purchase-event prices within a session. The source dataset does not provide an independently verified checkout total or order identifier for this calculation.
8. The models require further validation on representative, real-world customer data before production use.

## 12. Conclusion

The E-Commerce Customer Intelligence project demonstrates the application of Machine Learning techniques to e-commerce customer-session data.

The project transforms raw customer activity events into structured session-level features and implements classification models for early purchase conversion prediction and regression models for completed order value estimation.

It also demonstrates the importance of data quality through sampling bias analysis, complete-session recovery, prediction leakage audits, visitor-based data splitting, and model validation.

The Streamlit dashboard provides an interactive demonstration of the trained models.

Overall, the project presents an end-to-end Machine Learning workflow while highlighting the limitations of sampled data, synthetic features, class imbalance, and prediction uncertainty.

---

**Project Domain:** Machine Learning

**Dataset:** REES46 E-Commerce Behavior Data – October 2019

**Primary Language:** Python

**Project Type:** E-Commerce Customer Intelligence and Predictive Analytics