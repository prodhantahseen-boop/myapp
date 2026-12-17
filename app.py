import joblib
import numpy as np
import streamlit as st
import os 
st.set_page_config(page_title="ML Model App", layout="centered")
st.title("Model Prediction App")
st.write("Enter the required inputs below to get a prediction.")


# 1. Load the model (and scaler if available) using cache
@st.cache_resource
def load_artifacts():
    model = joblib.load("knn_model.pkl")
    # Uncomment the lines below if you have a scaler saved:
    scaler = joblib.load("scaler.pkl")
    return model, scaler
    


model, scaler = load_artifacts()

# 2. User inputs (update feature count and labels to match your model)
col1, col2, col3, col4 = st.columns(4)

with col1:
    bill_length_mm	 = st.number_input("bill_length_mm", value=0.0, step=0.1)

with col2:
    bill_depth_mm = st.number_input("bill_depth_mm", value=0.0, step=0.1)

with col3:
    flipper_length_mm = st.number_input("lipper_length_mm", value=0.0, step=0.1)

with col4:
    body_mass_g = st.number_input("body_mass_g", value=0.0, step=0.1)

# 3. Prediction button
if st.button("Predict", type="primary"):
    input_data = np.array([[bill_length_mm	, bill_depth_mm,flipper_length_mm,body_mass_g]])

    # Transform input if a scaler is used
    if scaler is not None:
        input_data = scaler.transform(input_data)

    prediction = model.predict(input_data)
    st.success(f"The species: {prediction[0]}")