"""
API Básica usando FastAPI para servir el modelo entrenado.
"""

from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# Inicializamos la app
app = FastAPI(title="API de Predicción de Precios de Vivienda (California)", version="1.0")

# INSTRUCCIONES: Define el esquema de datos esperado por la API (Las variables X que usa tu modelo)
class HousingFeatures(BaseModel):
    longitude: float
    latitude: float
    housing_median_age: float
    total_rooms: float
    total_bedrooms: float
    population: float
    households: float
    median_income: float
    ocean_proximity: str


# Variable global para cargar el modelo
model = None

@app.on_event("startup")
def load_model():
    """
    Carga el modelo globalmente al iniciar el servidor usando joblib.
    """
    global model
    try:
        model = joblib.load("models/best_model.pkl")
        print("Modelo cargado exitosamente.")
    except Exception as e:
        print("Advertencia: No se pudo cargar el modelo. ¿Ya lo entrenaste y guardaste?")
        model = None

# Endpoint para predicción
@app.post("/predict")
def predict_price(features: HousingFeatures):
    """
    Recibe los datos de entrada, los convierte en DataFrame y retorna la predicción del modelo.
    """
    if model is None:
        return {"error": "Modelo no cargado. Entrena y guarda el modelo primero."}
    # Convertir a DataFrame
    data = features.dict()
    input_df = pd.DataFrame([data])
    # Crear features derivados igual que en entrenamiento
    input_df['rooms_per_household'] = input_df['total_rooms'] / input_df['households']
    input_df['bedrooms_per_room'] = input_df['total_bedrooms'] / input_df['total_rooms']
    input_df['population_per_household'] = input_df['population'] / input_df['households']
    # Codificación one-hot de ocean_proximity
    dummies = pd.get_dummies(input_df['ocean_proximity'], prefix='ocean_proximity')
    input_df = pd.concat([input_df, dummies], axis=1)
    # Agregar columnas dummy faltantes
    dummy_cols = [
        'ocean_proximity_<1H OCEAN',
        'ocean_proximity_INLAND',
        'ocean_proximity_ISLAND',
        'ocean_proximity_NEAR BAY',
        'ocean_proximity_NEAR OCEAN'
    ]
    for col in dummy_cols:
        if col not in input_df.columns:
            input_df[col] = 0
    # Ordenar columnas igual que en entrenamiento (sin la columna target)
    ordered_cols = [
        'longitude','latitude','housing_median_age','total_rooms','total_bedrooms','population','households','median_income',
        'rooms_per_household','bedrooms_per_room','population_per_household',
        'ocean_proximity_<1H OCEAN','ocean_proximity_INLAND','ocean_proximity_ISLAND','ocean_proximity_NEAR BAY','ocean_proximity_NEAR OCEAN'
    ]
    input_df = input_df[ordered_cols]
    # Predecir
    pred = model.predict(input_df)[0]
    return {"predicted_price": float(pred)}

@app.get("/")
def home():
    return {"mensaje": "Bienvenido a la API del Proyecto Final de Ciencia de Datos"}

@app.post("/predict")
def predict_price(features: HousingFeatures):
    """
    INSTRUCCIONES:
    1. Convierte el objeto 'features' (Pydantic) a un formato que Scikit-Learn entienda (ej un DataFrame o Array 2D).
       Toma en cuenta que el modelo en producción espera exactamente las mismas columnas que usaste para entrenar.
    2. Usa model.predict()
    3. Retorna la predicción en un diccionario, ej: {"predicted_price": 250000.0}
    """
    if model is None:
        return {"error": "El modelo no se ha cargado."}
    
    # Tu código aquí para predecir
    prediction = 0.0 # Reemplazar con model.predict()
    
    return {"predicted_price": prediction}

# Instrucciones para correr la API localmente:
# En la terminal, ejecuta:
# uvicorn src.api.main:app --reload
