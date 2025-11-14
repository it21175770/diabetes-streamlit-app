import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load trained model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("Diabetes Prediction App")
st.write("Enter patient details to predict the chance of diabetes.")

# Sidebar navigation
menu = ["Home", "Data Exploration", "Prediction", "Model Performance"]
choice = st.sidebar.selectbox("Menu", menu)

# Load dataset
df = pd.read_csv("diabetes.csv")


# ---------------------- HOME -----------------------
if choice == "Home":
    st.subheader("Project Overview")
    st.write("""
    This Streamlit application predicts whether a person has diabetes
    based on medical attributes using a trained Machine Learning model.
    """)


# ---------------------- DATA EXPLORATION -----------------------
elif choice == "Data Exploration":
    st.subheader("Dataset Overview")
    
    st.write(df.head())
    st.write("Shape:", df.shape)
    st.write(df.describe())
    
    st.subheader("Filter Data")
    glucose_filter = st.slider("Filter by Glucose", 0, 200, 100)
    filtered_df = df[df["Glucose"] >= glucose_filter]
    st.write(filtered_df)


# ---------------------- PREDICTION -----------------------
elif choice == "Prediction":
    st.subheader("Predict Diabetes")

    pregnancies = st.number_input("Pregnancies", 0, 20, 1)
    glucose = st.number_input("Glucose", 0, 200, 120)
    bloodpressure = st.number_input("Blood Pressure", 0, 150, 70)
    skinthickness = st.number_input("Skin Thickness", 0, 99, 20)
    insulin = st.number_input("Insulin", 0, 900, 80)
    bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
    age = st.number_input("Age", 0, 120, 30)

    # Prepare input
    input_data = np.array([[pregnancies, glucose, bloodpressure, skinthickness,
                            insulin, bmi, dpf, age]])
    
    scaled_input = scaler.transform(input_data)

    if st.button("Predict"):
        prediction = model.predict(scaled_input)
        result = "Diabetic" if prediction[0] == 1 else "Not Diabetic"
        
        st.success(f"Prediction: **{result}**")


# ---------------------- MODEL PERFORMANCE -----------------------
elif choice == "Model Performance":
    st.subheader("Model Evaluation")
    st.write("Accuracy of Logistic Regression: 75.32%")
    st.write("Accuracy of Random Forest: 73.37%")
    st.write("More evaluation metrics can be added here.")
