import streamlit as st
import joblib
import json
import numpy as np
import pandas as pd



st.markdown("""
<style>

/* Remove horizontal scroll on mobile */
html, body {
    overflow-x: hidden;
}

/* Mobile responsiveness */
@media (max-width: 768px) {

    .block-container {
        padding: 1rem 1rem 3rem 1rem;
    }

    h1 {
        font-size: 1.6rem !important;
    }

    h2, h3 {
        font-size: 1.2rem !important;
    }

    .stButton > button {
        width: 100%;
        height: 3.2em;
        font-size: 16px;
    }

    input, select, textarea {
        width: 100% !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 28px !important;
    }
}

/* Desktop enhancements */
.stButton > button {
    border-radius: 12px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------------------------------------------
# 1. SETUP
# -------------------------------------------------------------------------------------------------
st.set_page_config(
    layout="wide",
    page_title="Bangalore House Price AI",
    page_icon="🏡"
)

# -------------------------------------------------------------------------------------------------
# 2. LOAD MODEL & COLUMNS
# -------------------------------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("random_forest_model.joblib")

@st.cache_data
def load_columns():
    with open("columns.json", "r") as f:
        return json.load(f)["data_columns"]

try:
    model = load_model()

    # 🔥 SINGLE SOURCE OF TRUTH
    model_columns = list(model.feature_names_in_)

    data_columns = load_columns()
except FileNotFoundError:
    st.error("❌ Model or columns.json not found")
    st.stop()

# -------------------------------------------------------------------------------------------------
# 3. EXTRACT VALID CATEGORICAL VALUES (FROM MODEL FEATURES ONLY)
# -------------------------------------------------------------------------------------------------
locations = sorted(
    c.replace("location_", "")
    for c in model_columns
    if c.startswith("location_")
)

area_types = sorted(
    c.replace("area_type", "")
    for c in model_columns
    if c.startswith("area_type")
)

# -------------------------------------------------------------------------------------------------
# 4. PREDICTION FUNCTION (ABSOLUTE FEATURE MATCH)
# -------------------------------------------------------------------------------------------------
def predict_price(location, sqft, bath, bhk, balcony, area_type):
    x = np.zeros(len(model_columns))

    # numerical features
    x[model_columns.index("total_sqft_int")] = sqft
    x[model_columns.index("bath")] = bath
    x[model_columns.index("bhk")] = bhk
    x[model_columns.index("balcony")] = balcony

    # categorical features — EXACT TRAINING NAMES
    loc_col = f"location_{location}"
    if loc_col in model_columns:
        x[model_columns.index(loc_col)] = 1

    area_col = f"area_type{area_type}"
    if area_col in model_columns:
        x[model_columns.index(area_col)] = 1

    # 🔥 FORCE MODEL FEATURE NAMES
    X_input = pd.DataFrame([x], columns=model_columns)

    return model.predict(X_input)[0]

# -------------------------------------------------------------------------------------------------
# 5. PRICE RANGE
# -------------------------------------------------------------------------------------------------
def get_price_range(price, confidence="medium"):
    margin = {"high": 0.05, "low": 0.15}.get(confidence, 0.10)
    return price * (1 - margin), price * (1 + margin), margin

# -------------------------------------------------------------------------------------------------
# 6. FEATURE IMPORTANCE
# -------------------------------------------------------------------------------------------------
def get_feature_importance(pipeline, columns, top_n=5):
    # extract the actual trained model from the pipeline
    model = pipeline.named_steps["model"]

    if not hasattr(model, "feature_importances_"):
        return pd.Series(dtype=float)

    df = pd.DataFrame({
        "feature": columns,
        "importance": model.feature_importances_
    })

    df["group"] = df["feature"].apply(
        lambda x: "Location"
        if x.startswith("location_")
        else "Area Type"
        if x.startswith("area_type")
        else x.replace("_", " ").title()
    )

    return (
        df.groupby("group")["importance"]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
    )


# -------------------------------------------------------------------------------------------------
# 7. UI
# -------------------------------------------------------------------------------------------------
st.title("🏡 Bangalore House Price Prediction")
st.markdown("### Get an instant AI-based estimate for your property")

st.sidebar.header("Property Details")

selected_location = st.sidebar.selectbox(
    "Location",
    locations,
    format_func=str.title
)

selected_area = st.sidebar.selectbox(
    "Area Type",
    area_types,
    format_func=str.title
)

sqft = st.sidebar.number_input("Total Sqft", 500, 50000, 1500)
bhk = st.sidebar.slider("BHK", 1, 10, 2)
bath = st.sidebar.slider("Bathrooms", 1, 10, 2)
balcony = st.sidebar.slider("Balcony", 0, 4, 1)

# -------------------------------------------------------------------------------------------------
# 8. PREDICTION
# -------------------------------------------------------------------------------------------------
if st.button("🚀 Estimate Price", type="primary"):
    with st.spinner("Calculating price..."):
        try:
            price = predict_price(
                selected_location,
                sqft,
                bath,
                bhk,
                balcony,
                selected_area
            )

            low, high, margin = get_price_range(price)

            st.metric("Estimated Property Value", f"₹ {price:,.2f} Lakhs")
            st.success(f"Expected range: ₹ {low:,.2f} – ₹ {high:,.2f} Lakhs (±{int(margin*100)}%)")

            st.markdown("### 🔍 What influenced this price")
            importance = get_feature_importance(model, model_columns)

            for feature, value in importance.items():
                st.write(f"**{feature}**")
                st.progress(min(value * 2, 1.0))

        except Exception as e:
            st.error("❌ Prediction failed")
            st.exception(e)

# -------------------------------------------------------------------------------------------------
# 9. HARD ASSERT (KEEP DURING DEV)
# -------------------------------------------------------------------------------------------------
assert list(model.feature_names_in_) == model_columns
