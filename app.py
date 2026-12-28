import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Insurance Cost Predictor", page_icon="💰", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("decision_tree_regressor.pkl")

@st.cache_data
def load_dataset():
    return pd.read_csv("insurance.csv")

model = load_model()
df = load_dataset()

st.title("💰 Medical Insurance Cost Prediction")
st.write("Estimate medical insurance charges using a trained Decision Tree Regressor.")
st.caption("Predictions are in the original target units of the training dataset.")

with st.form("insurance_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=25, step=1)
        sex_label = st.selectbox("Gender", ["Female", "Male"])
        bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0, step=0.1)

    with col2:
        children = st.number_input("Number of children", min_value=0, max_value=10, value=0, step=1)
        smoker_label = st.selectbox("Smoker", ["No", "Yes"])
        region_label = st.selectbox(
            "Region",
            ["Northeast", "Northwest", "Southeast", "Southwest"]
        )

    submitted = st.form_submit_button("Predict Insurance Charges", use_container_width=True)

if submitted:
    # These integer encodings match LabelEncoder's alphabetical order
    # used in the training notebook.
    sex_code = {"Female": 0, "Male": 1}[sex_label]
    smoker_code = {"No": 0, "Yes": 1}[smoker_label]
    region_code = {
        "Northeast": 0,
        "Northwest": 1,
        "Southeast": 2,
        "Southwest": 3,
    }[region_label]

    input_data = pd.DataFrame([{
        "age": age,
        "sex": sex_code,
        "bmi": bmi,
        "children": children,
        "smoker": smoker_code,
        "region": region_code,
    }], columns=["age", "sex", "bmi", "children", "smoker", "region"])

    prediction = float(model.predict(input_data)[0])
    st.success(f"Estimated insurance charges: {prediction:,.2f}")
    st.caption("The amount is shown in the dataset's original units. It is a model estimate, not an insurance quote.")

with st.expander("Preview the insurance dataset"):
    st.dataframe(df.head(10), use_container_width=True)
    st.caption(f"Dataset records: {len(df):,}")

st.divider()
st.caption("Built with Python, Streamlit, pandas and a Decision Tree Regressor.")
