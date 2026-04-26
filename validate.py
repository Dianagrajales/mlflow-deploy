import joblib
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_diabetes
import sys
import os

# Umbral de MSE aceptable para el dataset diabetes
THRESHOLD = 5000.0

# --- Cargar dataset ---
print("--- Debug: Cargando dataset load_diabetes ---")
X, y = load_diabetes(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"--- Debug: Dimensiones de X_test: {X_test.shape} ---")

# --- Cargar modelo desde model.pkl ---
model_filename = "model.pkl"
model_path = os.path.abspath(os.path.join(os.getcwd(), model_filename))
print(f"--- Debug: Cargando modelo desde: {model_path} ---")

try:
    model = joblib.load(model_path)
except FileNotFoundError:
    print(f"--- ERROR: No se encontró '{model_path}'. Verifica que 'make train' se ejecutó correctamente. ---")
    print(f"--- Archivos en {os.getcwd()}: {os.listdir(os.getcwd())} ---")
    sys.exit(1)

# --- Predicción y validación ---
print("--- Debug: Realizando predicciones ---")
try:
    y_pred = model.predict(X_test)
except ValueError as e:
    print(f"--- ERROR en predicción: {e} ---")
    print(f"Modelo esperaba {model.n_features_in_} features, X_test tiene {X_test.shape[1]}.")
    sys.exit(1)

mse = mean_squared_error(y_test, y_pred)
print(f"🔍 MSE del modelo: {mse:.4f} (umbral: {THRESHOLD})")

if mse <= THRESHOLD:
    print("✅ El modelo cumple los criterios de calidad.")
    sys.exit(0)
else:
    print("❌ El modelo NO cumple el umbral. Deteniendo pipeline.")
    sys.exit(1)
