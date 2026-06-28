import streamlit as st
import joblib
import pandas as pd

model = joblib.load('healthcare_model.pkl')

st.set_page_config(page_title="Healthcare Premium Predictor")
st.title("Healthcare Premium Predictor")
st.write("Enter your details below to estimate your annual insurance premium")
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Select your Age", 18, 100, 30)
    bmi = st.number_input("Enter your BMI", min_value=10.0, max_value=50.0, value=25.0)

with col2:
    smoker_choice = st.selectbox("Are you a Smoker?", ["Yes", "No"])

    if st.button("Calculate Premium"):
        if smoker_choice == "yes":
            smoker_choice = 1
        else:
            smoker_choice = 0

        input_df = pd.DataFrame([[age, bmi, smoker_choice]], columns=['age', 'bmi', 'smoker'])

        prediction = model.predict(input_df)[0]

        st.success(f"Estimates Annual Premium: \u20B9{prediction:,.2f}")
        st.info("Note: This is a basic ML model estimate based on provided training data.")

