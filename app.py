from fastapi import FastAPI
import joblib
import numpy as np
from pydantic import BaseModel

# Initialize FastAPI
app = FastAPI(title="Customer Clustering API")

# Load models and scaler
scaler = joblib.load("scaler.pkl")
kmeans = joblib.load("kmeans_model.pkl")
gmm = joblib.load("gmm_model.pkl")

# Define input schema (3 features only)
class CustomerData(BaseModel):
    Monetary: float
    Frequency: float
    TotalQuantity: float

@app.post("/predict/kmeans")
def predict_kmeans(data: CustomerData):
    # Convert input into array (1 sample, 3 features)
    X = np.array([[data.Monetary, data.Frequency, data.TotalQuantity]])
    X_scaled = scaler.transform(X)
    cluster = int(kmeans.predict(X_scaled)[0])
    return {"model": "KMeans", "cluster": cluster}

@app.post("/predict/gmm")
def predict_gmm(data: CustomerData):
    X = np.array([[data.Monetary, data.Frequency, data.TotalQuantity]])
    X_scaled = scaler.transform(X)
    cluster = int(gmm.predict(X_scaled)[0])
    return {"model": "GMM", "cluster": cluster}
