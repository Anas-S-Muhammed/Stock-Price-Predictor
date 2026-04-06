from fastapi import FastAPI
from fastapi.responses import FileResponse
import joblib
import numpy as np

app = FastAPI()

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    
    
)

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

@app.get('/')
def home():
    return FileResponse('index.html')

@app.post('/predict')
def predict(close: float, high: float, low: float, open: float,
            volume: float, ma_7: float, ma_30: float,
            lag1: float, lag2: float):
    
    features = np.array([[close, high, low, open, volume, ma_7, ma_30, lag1, lag2]])
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)
    
    direction = 'UP' if prediction[0] == 1 else 'DOWN'
    
    return {'prediction': direction}