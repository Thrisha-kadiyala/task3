import streamlit as st
import requests

st.title("Customer Clustering App")

# FastAPI URL (replace with your Render URL)
RENDER_URL = "https://task3-fastapi.onrender.com"

# Choose model
model_choice = st.radio("Select Model:", ["KMeans", "GMM"])

# Input fields
monetary = st.number_input("Monetary (Total Spend)", min_value=0.0)
frequency = st.number_input("Frequency (#orders)", min_value=0)
total_quantity = st.number_input("Total Quantity", min_value=0)

# Prepare payload
payload = {
    "Monetary": monetary,
    "Frequency": frequency,
    "TotalQuantity": total_quantity
}

# Predict button
if st.button("Predict Cluster"):
    url = f"{RENDER_URL}/predict/kmeans" if model_choice == "KMeans" else f"{RENDER_URL}/predict/gmm"
    
    try:
        response = requests.post(url, json=payload)
        if response.status_code == 200:
            result = response.json()
            st.success(f"Model: {result['model']} | Predicted Cluster: {result['cluster']}")
        else:
            st.error(f"Error {response.status_code}: Could not get prediction from API")
    except Exception as e:
        st.error(f"Request failed: {e}")

