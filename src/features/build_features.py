"""
Módulo para limpieza y enriquecimiento (Feature Engineering) usando funciones simples.
"""

import pandas as pd

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    INSTRUCCIONES:
    1. Maneja los valores faltantes.
       Puedes llenarlos con la mediana de la columna.
    2. Retorna el DataFrame limpio.
    """
    # Llenar valores faltantes con la mediana
    df = df.copy()
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
    return df

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    INSTRUCCIONES:
    1. Agrega nuevas variables derivando las existentes, por ejemplo:
       - 'rooms_per_household' = total_rooms / households
       - 'population_per_household' = population / households
       - 'bedrooms_per_room' = total_bedrooms / total_rooms
    2. Retorna el DataFrame enriquecido.
    """
    # Crear nuevas variables
    df = df.copy()
    df['rooms_per_household'] = df['total_rooms'] / df['households']
    df['bedrooms_per_room'] = df['total_bedrooms'] / df['total_rooms']
    df['population_per_household'] = df['population'] / df['households']
    return df

def preprocess_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Función orquestadora que toma el DataFrame crudo y aplica limpieza y enriquecimiento.
    """
    df_clean = clean_data(df)
    df_featured = create_features(df_clean)
    # Codificación de variable categórica ocean_proximity (one-hot)
    if 'ocean_proximity' in df_featured.columns:
        df_featured = pd.get_dummies(df_featured, columns=['ocean_proximity'])
    return df_featured

if __name__ == "__main__":
    # Ejemplo de uso desde línea de comandos
    import sys
    import os
    if len(sys.argv) != 3:
        print("Uso: python build_features.py <input_csv> <output_csv>")
    else:
        input_csv = sys.argv[1]
        output_csv = sys.argv[2]
        if not os.path.exists(input_csv):
            print(f"No se encontró el archivo de entrada: {input_csv}")
        else:
            df = pd.read_csv(input_csv)
            df_proc = preprocess_pipeline(df)
            df_proc.to_csv(output_csv, index=False)
            print(f"Archivo procesado y guardado en {output_csv}")
