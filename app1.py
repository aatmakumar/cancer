import streamlit as st
import pandas as pd
import joblib

# Load model and selected features
model = joblib.load("linear_model.pkl")
selected_features = joblib.load("selected_features.pkl")

st.title("Cancer Death Rate Prediction")
st.write("Predict cancer death rate using selected features")

input_data = {}

for feature in selected_features:

    input_data[feature] = st.number_input(
        label=feature,
        value=0.0
    )

if st.button("Predict"):

    input_df1 = pd.DataFrame([input_data])

    input_df1 = input_df1[selected_features]

    prediction = model.predict(input_df1)

    st.success(
        f"Predicted Cancer Death Rate: {prediction[0]:.2f}"
    )