@echo off
REM Script de automatización para el flujo completo del proyecto

REM 1. Activar entorno virtual (ajusta la ruta si usas otro entorno)
call .venv\Scripts\activate

REM 2. Instalar dependencias
pip install -r requirements.txt

REM 3. Descargar y extraer los datos
python src/data/make_dataset.py

REM 4. Dividir los datos en train/test
python src/data/split_data.py

REM 5. Procesar datos de entrenamiento y prueba
python src/features/build_features.py data/interim/train_set.csv data/processed/train_processed.csv
python src/features/build_features.py data/interim/test_set.csv data/processed/test_processed.csv

REM 6. Entrenar y evaluar el modelo
python src/models/train_model.py

REM 7. Lanzar la API (deja este paso manual para que puedas ver la consola)
echo.
echo Para lanzar la API ejecuta:
echo C:/Users/JRG-LAP-80/anaconda3/python.exe -m uvicorn src.api.main:app --reload
echo.
pause
