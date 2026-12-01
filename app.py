
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CLASSIFICATION_DIR = (
    BASE_DIR / "outputs" / "models_leakage_safe"
)

REGRESSION_DIR = (
    BASE_DIR / "outputs" / "models_corrected"
)

st.set_page_config(
    page_title="Ecom Intelligence | Customer Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. LOAD MODELS
# ==========================================

@st.cache_resource
def load_models():

    return {
        "Logistic Regression": joblib.load(
            CLASSIFICATION_DIR / "logistic_regression.pkl"
        ),

        "Random Forest Classifier": joblib.load(
            CLASSIFICATION_DIR / "random_forest.pkl"
        ),

        "Linear Regression": joblib.load(
            REGRESSION_DIR / "Linear_Regression.pkl"
        ),

        "Random Forest Regressor": joblib.load(
            REGRESSION_DIR / "Random_Forest_Regressor.pkl"
        )
    }


try:
    models = load_models()

except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()

# ==========================================
# 3. PROFESSIONAL CSS
# ==========================================




st.markdown("""
<style>
:root {
    --navy: #0B1F3A;
    --sky: #38BDF8;
    --sky-dark: #0284C7;
    --page: #E8F5FF;
    --white: #FFFFFF;
}

/* Main page */
.stApp,
[data-testid="stAppViewContainer"] {
    background-color: #E8F5FF !important;
}

/* Top toolbar */
[data-testid="stHeader"] {
    background-color: #E8F5FF !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #0B1F3A !important;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Headings */
h1, h2, h3 {
    color: #0B1F3A !important;
}

/* Buttons */
.stButton > button {
    background-color: #0284C7 !important;
    color: #FFFFFF !important;
    border: 1px solid #0284C7 !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
}

.stButton > button p,
.stButton > button span {
    color: #FFFFFF !important;
}

.stButton > button:hover {
    background-color: #0B1F3A !important;
    border-color: #38BDF8 !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    border: 1px solid #BAE6FD !important;
    border-top: 4px solid #38BDF8 !important;
    padding: 20px !important;
    border-radius: 7px !important;
}

/* Content containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF !important;
    border-color: #BAE6FD !important;
}

/* Input fields */
input, textarea {
    background-color: #FFFFFF !important;
}

/* Progress indicator */
[data-testid="stProgress"] > div > div {
    background-color: #0284C7 !important;
}

/* Dividers */
hr {
    border-color: #BAE6FD !important;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. SIDEBAR NAVIGATION
# ==========================================

PAGES = [
    "Dashboard Overview",
    "Purchase Prediction",
    "Order Value Prediction"
]

if "current_page" not in st.session_state:
    st.session_state["current_page"] = "Dashboard Overview"


def navigate_to(page_name):
    st.session_state["current_page"] = page_name


def sync_navigation():
    st.session_state["current_page"] = st.session_state["nav_selection"]


with st.sidebar:

    st.markdown("# 📊 ECOM")
    st.caption("CUSTOMER INTELLIGENCE")

    st.divider()

    # Set widget value before it is instantiated
    st.session_state["nav_selection"] = st.session_state["current_page"]

    st.radio(
        "NAVIGATION",
        PAGES,
        key="nav_selection",
        on_change=sync_navigation,
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### PROJECT INFORMATION")
    st.caption("Domain: E-Commerce")
    st.caption("Technology: Machine Learning")
    st.caption("Interface: Streamlit")

    st.divider()

page = st.session_state["current_page"]



# ==========================================
# 5. HEADER
# ==========================================

st.markdown(
    "<p style='color:#087F8C;font-weight:700;"
    "letter-spacing:2px;font-size:24px;'>"
    "ECOMMERCE ANALYTICS PLATFORM</p>",
    unsafe_allow_html=True
)

# ==========================================
# 6. DASHBOARD OVERVIEW
# ==========================================

if page == "Dashboard Overview":

    st.title("Customer Intelligence Dashboard")

    st.write(
        "Machine learning-powered customer purchase "
        "and completed order value prediction."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Prediction Systems",
        "02",
        "Classification + Regression"
    )

    col2.metric(
        "Trained Models",
        "04",
        "Available for inference"
    )

    col3.metric(
        "Prediction Window",
        "5 Minutes",
        "For purchase prediction"
    )

    # ==========================================
    # MODEL PERFORMANCE
    # ==========================================

    st.divider()

    st.title("Model Performance")
    st.write(
        "Evaluation results obtained from the held-out test datasets."
    )

    st.subheader("Purchase Prediction - Classification")

    classification_results = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "KNN Classifier",
            "Random Forest Classifier",
            "Majority Baseline"
        ],
        "Accuracy": [
            "59.81%",
            "92.83%",
            "91.63%",
            "94.29%"
        ],
        "Precision": [
            "8.56%",
            "12.50%",
            "19.61%",
            "0.00%"
        ],
        "Recall": [
            "62.38%",
            "4.28%",
            "15.08%",
            "0.00%"
        ],
        "F1 Score": [
            "15.05%",
            "6.38%",
            "17.05%",
            "0.00%"
        ],
        "ROC-AUC": [
            "0.6582",
            "0.5737",
            "0.6325",
            "0.5000"
        ]
    })

    st.dataframe(
        classification_results,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "The majority baseline has high accuracy because the dataset "
        "is imbalanced. However, it identifies zero purchase cases. "
        "Therefore, accuracy should be considered alongside recall "
        "and F1 score."
    )

    st.divider()

    st.subheader("Completed Order Value - Regression")

    regression_results = pd.DataFrame({
        "Model": [
            "Linear Regression",
            "Random Forest Regressor",
            "Mean Value Baseline"
        ],
        "MAE": [
            "207.77",
            "189.80",
            "375.83"
        ],
        "RMSE": [
            "445.94",
            "436.54",
            "646.66"
        ],
        "R² Score": [
            "0.5227",
            "0.5426",
            "-0.0037"
        ]
    })

    st.dataframe(
        regression_results,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Regression metrics are from the separate full-session "
        "regression experiment. Lower MAE and RMSE are better; "
        "higher R² is better."
    )


    st.subheader("Available Prediction Services")

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.markdown("### 🛒 Purchase Prediction")

            st.write(
                "Estimate whether a visitor will complete "
                "a purchase after the first five minutes."
            )

            st.caption(
                "Models: Logistic Regression, Random Forest"
            )

            if st.button(
                "Open Purchase Prediction",
                key="open_purchase",
                on_click=navigate_to,
                args=("Purchase Prediction",)
            ):
               pass

    with right:

        with st.container(border=True):

            st.markdown("### ₹ Order Value Prediction")

            st.write(
                "Estimate the monetary value of a "
                "completed customer order."
            )

            st.caption(
                "Models: Linear Regression, Random Forest Regressor"
            )

            if st.button(
                "Open Order Value Prediction",
                key="open_order",
                on_click=navigate_to,
                args=("Order Value Prediction",)
            ):
               pass

    st.info(
        "Use the navigation panel to access either "
        "prediction system."
    )

# ==========================================
# 7. PURCHASE PREDICTION
# ==========================================

elif page == "Purchase Prediction":

    st.title("Purchase Prediction")

    st.write(
        "Predict future purchase activity using "
        "customer behaviour observed in the first five minutes."
    )

    st.divider()

    with st.container(border=True):

        st.subheader("Model Configuration")

        selected_model = st.selectbox(
            "Select Classification Model",
            [
                "Logistic Regression",
                "Random Forest Classifier"
            ]
        )

        st.caption(
            "Prediction uses only the first five minutes "
            "of session activity."
        )

    st.subheader("Customer Session Details")

    col1, col2 = st.columns(2)

    with col1:

        views = st.number_input(
            "Product Page Views",
            min_value=0,
            value=8,
            step=1,
            key="p_views"
        )

        duration = st.number_input(
            "Session Duration (seconds)",
            min_value=0,
            max_value=300,
            value=120,
            key="p_duration"
        )

        carts = st.number_input(
            "Cart Additions",
            min_value=0,
            value=2,
            key="p_carts"
        )

    with col2:

        price = st.number_input(
            "Average Product Price (₹)",
            min_value=0.0,
            value=850.0,
            step=50.0,
            key="p_price"
        )

        category_df = pd.read_csv(
        BASE_DIR / "dataset" / "processed"
        / "ecommerce_leakage_safe_5min.csv"
        )

        categories = sorted(
         category_df["product_category"]
        .dropna()
        .unique()
        )

        category = st.selectbox(
          "Product Category",
           categories,
           index=0,
           key="p_category"
        )

    if st.button(
        "Generate Purchase Prediction",
        key="purchase_predict"
    ):

        if not category.strip():
            st.warning("Please enter a product category.")

        else:

            input_data = pd.DataFrame([{
                "product_page_views": views,
                "session_duration": duration,
                "cart_additions": carts,
                "product_price": price,
                "product_category": category.strip()
            }])

            model = models[selected_model]

            prediction = model.predict(input_data)[0]

            probability = model.predict_proba(
                input_data
            )[0][1]

            st.divider()

            st.subheader("Prediction Results")

            result1, result2 = st.columns(2)

            result1.metric(
                "Purchase Probability",
                f"{probability * 100:.2f}%"
            )

            result2.metric(
                "Prediction",
                "Likely to purchase" if prediction == 1 else "Unlikely to purchase"
            )

            st.progress(float(probability))

            if prediction == 1:
                st.success(
                    "The model predicts a future purchase."
                )
            else:
                st.warning(
                    "The model does not predict a future purchase."
                )

            st.caption(
                f"Model: {selected_model} | "
                "Threshold: 0.50"
            )

            with st.expander("View submitted customer information"):

                st.dataframe(
                    input_data,
                    use_container_width=True,
                    hide_index=True
                )

# ==========================================
# 8. ORDER VALUE PREDICTION
# ==========================================

elif page == "Order Value Prediction":

    st.title("Completed Order Value Prediction")

    st.write(
        "Estimate the monetary value of a completed "
        "e-commerce order using session-level information."
    )

    st.divider()

    with st.container(border=True):

        st.subheader("Model Configuration")

        selected_regressor = st.selectbox(
            "Select Regression Model",
            [
                "Linear Regression",
                "Random Forest Regressor"
            ]
        )

    st.subheader("Customer Order Information")

    col1, col2 = st.columns(2)

    with col1:

        order_views = st.number_input(
            "Product Page Views",
            min_value=0,
            value=8,
            key="r_views"
        )

        order_duration = st.number_input(
            "Session Duration (seconds)",
            min_value=0,
            value=420,
            key="r_duration"
        )

        order_carts = st.number_input(
            "Cart Additions",
            min_value=0,
            value=2,
            key="r_carts"
        )

    with col2:

        order_price = st.number_input(
            "Average Product Price (₹)",
            min_value=0.0,
            value=850.0,
            step=50.0,
            key="r_price"
        )

        previous_orders = st.number_input(
            "Previous Observed Orders",
            min_value=0,
            value=1,
            key="r_previous"
        )

        category_df = pd.read_csv(
            BASE_DIR / "dataset" / "processed"
            / "ecommerce_with_synthetic_features_v2.csv"
        )

        categories = sorted(
            category_df["product_category"]
            .dropna()
            .astype(str)
            .str.strip()
            .unique()
        )

        order_category = st.selectbox(
            "Product Category",
            categories,
            index=0,
            key="r_category"
        )

    if st.button(
        "Generate Order Value Prediction",
        key="order_predict"
    ):

        if not order_category.strip():
            st.warning("Please enter a product category.")

        else:

            order_input = pd.DataFrame([{
                "product_page_views": order_views,
                "session_duration": order_duration,
                "cart_additions": order_carts,
                "product_price": order_price,
                "prior_orders_observed": previous_orders,
                "product_category": order_category.strip()
            }])

            model = models[selected_regressor]

            predicted_value = model.predict(order_input)[0]

            st.divider()

            st.subheader("Estimated Completed Order Value")

            st.metric(
                "Predicted Order Value",
                f"₹{max(0, predicted_value):,.2f}"
            )

            st.success(
                "Order value prediction generated successfully."
            )

            st.caption(
                f"Model: {selected_regressor}"
            )

            with st.expander("View submitted customer information"):

                st.dataframe(
                    order_input,
                    use_container_width=True,
                    hide_index=True
                )

# ==========================================
# 9. FOOTER
# ==========================================

st.divider()

st.markdown(
    "<div style='text-align:center;color:#8290A3;"
    "font-size:12px;'>"
    "ECOM CUSTOMER INTELLIGENCE | "
    "MACHINE LEARNING INTERNSHIP PROJECT"
    "</div>",
    unsafe_allow_html=True
)
