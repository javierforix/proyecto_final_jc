"""
Script para dividir los datos en conjunto de entrenamiento y conjunto de prueba.
"""

import os
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

def split_and_save_data(raw_data_path: str, interim_data_path: str):
    """
    INSTRUCCIONES:
    1. Lee el archivo CSV descargado previamente en `raw_data_path` usando pandas.
    2. Separa los datos con `train_test_split()`. Te recomendamos un test_size=0.2 y random_state=42.
    3. (Opcional pero recomendado) Puedes usar `StratifiedShuffleSplit` basado en la variable
       del ingreso medio (median_income) para que la muestra sea representativa.
    4. Guarda los archivos resultantes (ej. train_set.csv y test_set.csv) en la carpeta `interim_data_path`.
    """
    # 1. Leer el archivo CSV
    df = pd.read_csv(raw_data_path)
    # 2. Crear categoría de ingresos para estratificación
    df['income_cat'] = pd.cut(df['median_income'],
                              bins=[0., 1.5, 3.0, 4.5, 6., float('inf')],
                              labels=[1, 2, 3, 4, 5])
    # 3. Split estratificado
    from sklearn.model_selection import StratifiedShuffleSplit
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    for train_idx, test_idx in split.split(df, df['income_cat']):
        strat_train_set = df.loc[train_idx].drop('income_cat', axis=1)
        strat_test_set = df.loc[test_idx].drop('income_cat', axis=1)
    # 4. Crear directorio de salida
    Path(interim_data_path).mkdir(parents=True, exist_ok=True)
    # 5. Guardar archivos
    strat_train_set.to_csv(os.path.join(interim_data_path, 'train_set.csv'), index=False)
    strat_test_set.to_csv(os.path.join(interim_data_path, 'test_set.csv'), index=False)
    print(f"Datos de entrenamiento y prueba guardados en {interim_data_path}")

if __name__ == "__main__":
    RAW_PATH = "data/raw/housing/housing.csv"
    INTERIM_PATH = "data/interim/"
    split_and_save_data(RAW_PATH, INTERIM_PATH)
    print("Partición completada.")
