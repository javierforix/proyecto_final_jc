# Proyecto Final de Fundamentos de Ciencia de Datos - USFQ

## Realizado por:
- Javier Cuzco
- Fecha: 17-4-2026

---

## Índice
1. Introducción y Objetivo
2. Estructura del Repositorio
3. Fase 1: Recolección y Análisis Exploratorio
4. Fase 2: Ingeniería de Variables y Limpieza
5. Fase 3: Modelado y Optimización
6. Fase 4: Despliegue en Producción
7. Conclusiones Ejecutivas
8. Instrucciones de Ejecución

---

## Introducción y Objetivo
El objetivo de este proyecto es predecir los precios medios de las viviendas en distritos de California, partiendo desde los datos crudos hasta un despliegue básico en una API. Se implementa un flujo profesional de ciencia de datos, desde la exploración hasta el consumo en tiempo real.

## Estructura del Repositorio
- **data/**: Datos crudos, intermedios y procesados (no se suben a Git).
- **notebooks/**: EDA y experimentación de modelos.
- **src/**: Código fuente modular (carga, procesamiento, entrenamiento, API).
- **models/**: Modelos entrenados serializados.

## Fase 1: Recolección y Análisis Exploratorio
- Descarga de datos con `src/data/make_dataset.py`.
- Partición estratificada con `src/data/split_data.py`.
- EDA en `notebooks/01_exploracion.ipynb`: visualizaciones, correlaciones, hallazgos de calidad.

## Fase 2: Ingeniería de Variables y Limpieza
- Limpieza e imputación de valores faltantes.
- Codificación de variables categóricas (`ocean_proximity`).
- Creación de nuevas variables: `rooms_per_household`, `bedrooms_per_room`, `population_per_household`.
- Lógica trasladada a `src/features/build_features.py`.

## Fase 3: Modelado y Optimización
- Experimentación en `notebooks/03_experimentacion.ipynb` con LinearRegression, SGDRegressor, DecisionTree, RandomForest.
- Fine-tuning y selección del mejor modelo.
- Evaluación con RMSE y análisis de subajuste/sobreajuste.
- Entrenamiento final y guardado en `models/best_model.pkl`.

## Fase 4: Despliegue en Producción
- API desarrollada en `src/api/main.py` usando FastAPI.
- El endpoint `/predict` recibe un JSON con los features, incluyendo `ocean_proximity` como texto, y retorna la predicción.
- Ejemplo de petición:

```
{
  "longitude": -122.23,
  "latitude": 37.88,
  "housing_median_age": 41.0,
  "total_rooms": 880.0,
  "total_bedrooms": 129.0,
  "population": 322.0,
  "households": 126.0,
  "median_income": 8.3252,
  "ocean_proximity": "NEAR BAY"
}
```

- Ejemplo de respuesta:
```
{
  "predicted_price": 440419.19
}
```

## Conclusiones Ejecutivas
El modelo Random Forest entrenado predice precios de vivienda con un RMSE competitivo. El flujo profesional implementado permite reproducibilidad y despliegue inmediato. Se recomienda explorar más fuentes de datos y modelos avanzados para mejorar el desempeño.

## Instrucciones de Ejecución
1. Clonar el repositorio.
2. Crear y activar el entorno virtual.
3. Instalar dependencias: `pip install -r requirements.txt`
4. Ejecutar los scripts en orden: descarga, split, features, entrenamiento.
5. Lanzar la API:
   ```
   C:/Users/JRG-LAP-80/anaconda3/python.exe -m uvicorn src.api.main:app --reload
   ```
6. Probar la API en `http://127.0.0.1:8000/docs`.

---

