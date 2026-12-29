
import streamlit as st
import joblib
import pandas as pd
import numpy as np

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Briquette Heating Value Predictor",
    page_icon="🔥",
    layout="wide"
)

# LOAD MODEL AND COLUMNS
@st.cache_resource
def load_assets():
    model = joblib.load('best_briquette_heating_model.pkl')
    columns = joblib.load('model_columns.pkl')
    return model, columns

try:
    model, expected_columns = load_assets()
except Exception as e:
    st.error(f"Error loading model or columns: {e}")
    st.stop()

# SIDEBAR
with st.sidebar:
    st.title("🔥 Briquette Project")
    st.markdown('''
    ### Objective
    Predict the Heating Value (kJ/kg) of biomass briquettes produced from mixtures of **Rice Husk** and **Groundnut Shell** under various formulations and binders.

    ### Model Information
    - **Selected Model:** Linear Regression (R² ≈ 90.6%)
    - **Target Variable:** Heating Value (kJ/kg)
    ''')
    st.divider()
    st.info("Powered by Streamlit, Scikit-Learn, and Joblib.")

# HEADER
st.title("🔥 Biomass Briquette Heating Value Estimator")
st.markdown("Predict the heating values (kJ/kg) based on input mixture percentages, physical parameters, and binder type.")
st.divider()

# INPUT SECTION
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("🌾 Formulation (Sum = 100%)")
    rice_husk_pct = st.slider("Rice Husk (%)", 0, 100, 50, step=5)
    groundnut_shell_pct = 100 - rice_husk_pct
    st.info(f"Groundnut Shell automatically set to: **{groundnut_shell_pct}%**")

with col2:
    st.subheader("🧪 Binder Details")
    binder_type = st.selectbox(
        "Binder Type",
        ["Gum Arabic", "Maize starch", "Molasses", "Wheat flour", "None"]
    )
    binder_pct = st.number_input("Binder Percentage (%)", min_value=0.0, max_value=20.0, value=7.0, step=0.5)

with col3:
    st.subheader("⚙️ Physical Properties")
    particle_size_mm = st.number_input("Particle Size (mm)", min_value=0.1, max_value=10.0, value=2.4, step=0.1)
    compaction_pressure_MPa = st.number_input("Compaction Pressure (MPa)", min_value=1.0, max_value=100.0, value=20.0, step=0.5)
    moisture_pct = st.number_input("Moisture Content (%)", min_value=0.0, max_value=50.0, value=4.6, step=0.1)
    ash_pct = st.number_input("Ash Content (%)", min_value=0.0, max_value=50.0, value=7.2, step=0.1)
    volatile_matter_pct = st.number_input("Volatile Matter (%)", min_value=0.0, max_value=100.0, value=75.3, step=0.1)
    fixed_carbon_pct = st.number_input("Fixed Carbon (%)", min_value=0.0, max_value=100.0, value=12.7, step=0.1)

# PREDICTION LOGIC
if st.button("⚡ Calculate Predicted Heating Value"):
    # Initialize payload matching expected_columns structure
    input_data = {col: [0.0] for col in expected_columns}

    # Update direct numerical features
    input_data['rice_husk_pct'] = [float(rice_husk_pct)]
    input_data['groundnut_shell_pct'] = [float(groundnut_shell_pct)]
    input_data['binder_pct'] = [float(binder_pct)]
    input_data['particle_size_mm'] = [float(particle_size_mm)]
    input_data['compaction_pressure_MPa'] = [float(compaction_pressure_MPa)]
    input_data['moisture_pct'] = [float(moisture_pct)]
    input_data['ash_pct'] = [float(ash_pct)]
    input_data['volatile_matter_pct'] = [float(volatile_matter_pct)]
    input_data['fixed_carbon_pct'] = [float(fixed_carbon_pct)]

    # Handle one-hot encoded binder type
    binder_col = f"binder_type_{binder_type}"
    if binder_col in input_data:
        input_data[binder_col] = [1.0]

    # Create DataFrame with exact training column order
    input_df = pd.DataFrame(input_data)[expected_columns]

    # Predict
    try:
        prediction = model.predict(input_df)[0]

        st.success("### Prediction Ready!")
        st.metric(
            label="Predicted Heating Value",
            value=f"{prediction:,.2f} kJ/kg"
        )
    except Exception as prediction_error:
        st.error(f"An error occurred during estimation: {prediction_error}")

st.divider()
st.caption("Biomass Briquette Formulation Prediction Dashboard")
