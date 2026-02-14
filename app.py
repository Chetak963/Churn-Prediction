import pickle
import pandas as pd
import streamlit as st

# Load trained artifacts
with open('voting_classifier.bin', 'rb') as f:
    model, scaler, encoders, feature_names = pickle.load(f)

st.title("📊 Telco Churn Prediction")

# -------- User Inputs --------
tenure = st.number_input("Tenure (months)", min_value=0, max_value=72)
monthly = st.number_input("Monthly Charges")
total = st.number_input("Total Charges")

gender = st.selectbox("Gender", encoders['gender'].classes_)
contract = st.selectbox("Contract", encoders['Contract'].classes_)
payment = st.selectbox("Payment Method", encoders['PaymentMethod'].classes_)

# ===== SINGLE, CORRECT INPUT-BUILDING BLOCK =====

# 1. Create empty row with EXACT training schema
df_input = pd.DataFrame([0] * len(feature_names)).T
df_input.columns = feature_names

# 2. Fill default values for ALL categorical features
for col, le in encoders.items():
    if col in df_input.columns:
        default_value = 'No' if 'No' in le.classes_ else le.classes_[0]
        df_input.at[0, col] = le.transform([default_value])[0]

# 3. Override with actual user inputs
df_input.at[0, 'tenure'] = tenure
df_input.at[0, 'MonthlyCharges'] = monthly
df_input.at[0, 'TotalCharges'] = total

df_input.at[0, 'gender'] = encoders['gender'].transform([gender])[0]
df_input.at[0, 'Contract'] = encoders['Contract'].transform([contract])[0]
df_input.at[0, 'PaymentMethod'] = encoders['PaymentMethod'].transform([payment])[0]

# 4. Scale numeric columns
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
df_input[num_cols] = scaler.transform(df_input[num_cols])

# -------- Predict --------
if st.button("Predict Churn"):
    pred = model.predict(df_input)[0]
    prob = model.predict_proba(df_input)[0][1]

    if pred == 1:
        st.error(f"⚠️ Customer likely to churn (probability = {prob:.2f})")
    else:
        st.success(f"✅ Customer likely to stay (probability = {prob:.2f})")
