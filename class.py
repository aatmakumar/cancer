import streamlit as st
import pandas as pd
import joblib

st.title("🏥 ICU Length of Stay Prediction")
st.warning("Educational use only. Not for clinical use.")

Load models

models = {
"Linear": joblib.load("linear_regression_model.pkl"),
"Lasso": joblib.load("lasso_regression_model.pkl"),
"Ridge": joblib.load("ridge_regression_model.pkl"),
"Elastic Net": joblib.load("elasticnet_regression_model.pkl"),
"Polynomial": joblib.load("polynomial_regression_model.pkl")
}

Load features and results

features = joblib.load("los_feature.pkl")
results = pd.read_csv("los_results.csv")

results = results[["Model", "MAE", "MSE", "R2 Score"]]

Sidebar

page = st.sidebar.radio(
"Menu", ["Home", "Performance", "Prediction"]
)

Home Page

if page == "Home":

st.header("Project Overview")  
st.write("ICU Length of Stay Prediction using Machine Learning")  

st.metric("Total Models", len(models))  
st.metric("Total Features", len(features))

Performance Page

elif page == "Performance":

st.header("Model Performance")  
st.dataframe(results)  

metric = st.selectbox(  
    "Select Metric", ["MAE", "MSE", "R2 Score"]  
)  

st.bar_chart(results.set_index("Model")[metric])

Prediction Page

elif page == "Prediction":

st.header("Patient Details")  

name = st.selectbox("Select Model", list(models))  

inputs = {}  

for feature in features:  
    inputs[feature] = st.number_input(feature, value=0.0)  

if st.button("Predict"):  

    patient = pd.DataFrame([inputs], columns=features)  

    prediction = models[name].predict(patient)[0]  

    st.success(f"Predicted LOS: {max(0, prediction):.2f} days"). 