@echo off
REM Script de automatización para el flujo completo del proyecto usando Anaconda

REM 1. Instalar dependencias
C:/Users/JRG-LAP-80/anaconda3/python.exe -m pip install -r requirements.txt

REM 2. Descargar y extraer los datos
C:/Users/JRG-LAP-80/anaconda3/python.exe src/data/make_dataset.py

REM 3. Dividir los datos en train/test
C:/Users/JRG-LAP-80/anaconda3/python.exe src/data/split_data.py

REM 4. Procesar datos de entrenamiento y prueba
C:/Users/JRG-LAP-80/anaconda3/python.exe src/features/build_features.py data/interim/train_set.csv data/processed/train_processed.csv
C:/Users/JRG-LAP-80/anaconda3/python.exe src/features/build_features.py data/interim/test_set.csv data/processed/test_processed.csv

REM 5. Entrenar y evaluar el modelo
C:/Users/JRG-LAP-80/anaconda3/python.exe src/models/train_model.py

REM 6. Lanzar la API (deja este paso manual para que puedas ver la consola)
echo.
echo Para lanzar la API ejecuta:
echo C:/Users/JRG-LAP-80/anaconda3/python.exe -m uvicorn src.api.main:app --reload
echo.
pause
