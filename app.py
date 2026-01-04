import streamlit as st
import numpy as np
import tensorflow as tf
import pandas as pd
import pickle

# ---------------- LOAD MODEL & PREPROCESSORS ----------------
model = tf.keras.models.load_model('model.h5')

with open('label_encoder_gender.pkl', 'rb') as f:
    label_encoder_gender = pickle.load(f)

with open('label_encoder_geo.pkl', 'rb') as f:
    label_encoder_geo = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# ---------------- STREAMLIT UI ----------------
st.title("Customer Churn Prediction")

geography = st.selectbox(
    "Geography",
    label_encoder_geo.categories_[0]
)

gender = st.selectbox(
    "Gender",
    label_encoder_gender.classes_
)

age = st.slider("Age", 18, 92)
credit_score = st.number_input("Credit Score", min_value=300, max_value=900)
balance = st.number_input("Balance", min_value=0.0)
estimated_salary = st.number_input("Estimated Salary", min_value=0.0)
tenure = st.slider("Tenure", 0, 10)
num_of_products = st.slider("Number of Products", 1, 4)
has_cr_card = st.selectbox("Has Credit Card", [0, 1])
is_active_member = st.selectbox("Is Active Member", [0, 1])

# ---------------- CREATE INPUT DATAFRAME ----------------
input_df = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [label_encoder_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})

# ---------------- ONE-HOT ENCODE GEOGRAPHY ----------------
geo_encoded = label_encoder_geo.transform([[geography]])

geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=label_encoder_geo.get_feature_names_out()
)

# ---------------- FINAL INPUT (MATCH TRAINING) ----------------
final_input = pd.concat([input_df, geo_encoded_df], axis=1)

# ensure same columns + order as training
final_input = final_input.reindex(
    columns=scaler.feature_names_in_,
    fill_value=0
)

# ---------------- SCALE & PREDICT ----------------
input_scaled = scaler.transform(final_input)

prediction = model.predict(input_scaled)
prediction_proba = prediction[0][0]

# ---------------- OUTPUT ----------------
st.subheader("Prediction Result")

st.write(f"Churn Probability: **{prediction_proba:.2f}**")

if prediction_proba > 0.5:
    st.error("🚨 The customer is likely to churn.")
else:
    st.success("✅ The customer is not likely to churn.")
