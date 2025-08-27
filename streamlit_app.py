import streamlit as st
import requests

# ----------------------------
# App Title
# ----------------------------
st.title("Customer Clustering App")
st.write("Enter customer features to predict their cluster using KMeans or GMM models.")

# ----------------------------
# Backend URL (Render)
# ----------------------------
RENDER_URL = "https://task3-fastapi.onrender.com"

# ----------------------------
# Model Selection
# ----------------------------
model_choice = st.radio("Select Model:", ["KMeans", "GMM"])

# ----------------------------
# Input Fields
# ----------------------------
monetary = st.number_input("Monetary (Total Spend)", min_value=0.0, step=0.1)
frequency = st.number_input("Frequency (#orders)", min_value=0, step=1)
total_quantity = st.number_input("Total Quantity", min_value=0, step=1)

# ----------------------------
# Predict Button
# ----------------------------
if st.button("Predict Cluster"):
    payload = {
        "Monetary": monetary,
        "Frequency": frequency,
        "TotalQuantity": total_quantity
    }

    # Determine endpoint based on model choice
    endpoint = "kmeans" if model_choice == "KMeans" else "gmm"
    url = f"{RENDER_URL}/predict/{endpoint}"

    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()  # Raise error for non-200 responses
        result = response.json()
        st.success(f"✅ Model: {result['model']} | Predicted Cluster: {result['cluster']}")
    except requests.exceptions.RequestException as e:
        st.error(f"❌ Request failed: {e}")
