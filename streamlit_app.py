import streamlit as st
import requests

st.title("Customer Clustering App")

# Choose model
model_choice = st.radio("Select Model:", ["KMeans", "GMM"])

# Input fields (match FastAPI schema)
monetary = st.number_input("Monetary (Total Spend)", min_value=0.0)
frequency = st.number_input("Frequency (#orders)", min_value=0)
total_quantity = st.number_input("Total Quantity", min_value=0)

# Prepare payload
payload = {
    "Monetary": monetary,
    "Frequency": frequency,
    "TotalQuantity": total_quantity
}

if st.button("Predict Cluster"):
    url = "http://127.0.0.1:8000/predict/kmeans" if model_choice == "KMeans" else "http://127.0.0.1:8000/predict/gmm"
    
    response = requests.post(url, json=payload)
    
    if response.status_code == 200:
        result = response.json()
        st.success(f"Model: {result['model']} | Predicted Cluster: {result['cluster']}")
    else:
        st.error(f"Error {response.status_code}: Could not get prediction from API")

