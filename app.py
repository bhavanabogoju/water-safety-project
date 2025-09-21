import streamlit as st
import pandas as pd
import joblib

# --- Load the Saved Model and Scaler ---
# Use try-except blocks to handle potential FileNotFoundError
try:
    model = joblib.load(r'C:\Users\Dell\OneDrive\Desktop\water-safety-project\notebooks\models\rf_model.pkl')
    scaler = joblib.load(r'C:\Users\Dell\OneDrive\Desktop\water-safety-project\notebooks\models\scaler.pkl')
except FileNotFoundError:
    st.error("Model or scaler not found. Please ensure 'rf_model.pkl' and 'scaler.pkl' are in the 'models' directory.")
    st.stop()

# --- App Title and Description ---
st.title('Water Safety Prediction App 💧')
st.write('Enter the chemical properties of a water sample to predict if it is safe for consumption (1) or unsafe (0).')

# --- Create Input Fields for User ---
# Get all feature names from the scaler
feature_names = scaler.get_feature_names_out()

# Use columns for a better layout
col1, col2, col3 = st.columns(3)
user_inputs = {}

# Distribute input fields across the columns
# This assumes you have at least 20 features. It will dynamically create inputs.
with col1:
    for i in range(0, 7):
        user_inputs[feature_names[i]] = st.number_input(f'Enter {feature_names[i]}', value=0.0, format="%.4f")
with col2:
    for i in range(7, 14):
        user_inputs[feature_names[i]] = st.number_input(f'Enter {feature_names[i]}', value=0.0, format="%.4f")
with col3:
    for i in range(14, len(feature_names)):
        user_inputs[feature_names[i]] = st.number_input(f'Enter {feature_names[i]}', value=0.0, format="%.4f")


# --- Prediction Logic ---
if st.button('Predict Water Safety'):
    # Convert user input into a DataFrame
    input_df = pd.DataFrame([user_inputs])

    # Ensure the order of columns matches the training data
    input_df = input_df[feature_names]

    # Scale the user input
    input_scaled = scaler.transform(input_df)

    # Make a prediction
    prediction = model.predict(input_scaled)
    prediction_proba = model.predict_proba(input_scaled)

    st.subheader('Prediction Result')
    if prediction[0] == 1:
        st.success('✅ The water is predicted to be SAFE for consumption.')
    else:
        st.error('❌ The water is predicted to be UNSAFE for consumption.')
    
    st.write('**Prediction Probability:**')
    st.write(f"Probability of being Unsafe (0): **{prediction_proba[0][0]:.2f}**")
    st.write(f"Probability of being Safe (1): **{prediction_proba[0][1]:.2f}**")