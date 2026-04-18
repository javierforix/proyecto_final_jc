"""
Script de entrenamiento para el modelo final y evaluación básica.
"""

import pandas as pd
import joblib
from pathlib import Path

# IMPORTANTE: Se debe importar los algoritmos que quieran usar, por ejemplo:
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.metrics import mean_squared_error

def train_best_model(processed_train_data_path: str, model_save_path: str):
    # 1. Cargar datos procesados
    df = pd.read_csv(processed_train_data_path)
    X = df.drop('median_house_value', axis=1)
    y = df['median_house_value']
    # 2. Instanciar el mejor modelo (ajusta hiperparámetros según tu experimentación)
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=100, max_features='sqrt', random_state=42)
    # 3. Entrenar
    model.fit(X, y)
    # 4. Guardar modelo
    Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_save_path)
    print(f"Modelo entrenado y guardado en {model_save_path}")

def evaluate_model(model_path: str, processed_test_data_path: str):
    # 1. Cargar modelo
    model = joblib.load(model_path)
    # 2. Cargar datos de prueba
    df = pd.read_csv(processed_test_data_path)
    X_test = df.drop('median_house_value', axis=1)
    y_test = df['median_house_value']
    # 3. Predicción
    y_pred = model.predict(X_test)
    # 4. Calcular RMSE
    from sklearn.metrics import mean_squared_error
    import numpy as np
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"RMSE en set de prueba: {rmse:.2f}")

if __name__ == "__main__":
    PROCESSED_TRAIN_PATH = "data/processed/train_processed.csv"
    PROCESSED_TEST_PATH = "data/processed/test_processed.csv"
    MODEL_OUTPUT_PATH = "models/best_model.pkl"
    train_best_model(PROCESSED_TRAIN_PATH, MODEL_OUTPUT_PATH)
    evaluate_model(MODEL_OUTPUT_PATH, PROCESSED_TEST_PATH)
