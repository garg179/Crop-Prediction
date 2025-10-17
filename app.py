import streamlit as st
import numpy as np
import pickle
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Print the version of sklearn
st.write("Scikit-learn version:", sklearn.__version__)

# Load models
try:
    dtr = pickle.load(open('models/dtr.pkl', 'rb'))
    preprocessor = pickle.load(open('models/preprocessor.pkl', 'rb'))
except Exception as e:
    st.error(f"Error loading model or preprocessor: {e}")

# Streamlit app
st.title("Crop Yield Prediction")

# Input fields
Year = st.number_input("Year", min_value=2000, max_value=2100, value=2021)
average_rain_fall_mm_per_year = st.number_input("Average Rainfall (mm/year)", min_value=0.0)
pesticides_tonnes = st.number_input("Pesticides (tonnes)", min_value=0.0)
avg_temp = st.number_input("Average Temperature (°C)", min_value=-50.0, max_value=50.0)
Area = st.text_input("Area (acres)")
Item = st.selectbox("Select Item", ["Wheat", "Rice", "Corn"])  # Adjust this list based on your model

# Button to predict
if st.button("Predict"):
    # Create features array
    features = np.array([[Year, average_rain_fall_mm_per_year, pesticides_tonnes, avg_temp, Area, Item]])
    
    # Transform features
    try:
        transformed_features = preprocessor.transform(features)
        prediction = dtr.predict(transformed_features)
        st.success(f"Predicted yield: {prediction[0]}")
    except Exception as e:
        st.error(f"Error during prediction: {e}")