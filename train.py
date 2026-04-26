import os
import mlflow
import mlflow.sklearn
import joblib
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import sys
import traceback

print(f"--- Debug: CWD inicial: {os.getcwd()} ---")

# --- Rutas ---
workspace_dir = os.getcwd()
mlruns_dir = os.path.join(workspace_dir, "mlruns")
tracking_uri = "file://" + os.path.abspath(mlruns_dir)
artifact_location = "file://" + os.path.abspath(mlruns_dir)

print(f"--- Debug: Tracking URI: {tracking_uri} ---")

os.makedirs(mlruns_dir, exist_ok=True)

# --- Configurar MLflow ---
mlflow.set_tracking_uri(tracking_uri)

# --- Crear o recuperar experimento ---
experiment_name = "CI-CD-Lab2"
experiment_id = None

try:
    experiment_id = mlflow.create_experiment(
        name=experiment_name,
        artifact_location=artifact_location
    )
    print(f"--- Debug: Experimento creado con ID: {experiment_id} ---")
except mlflow.exceptions.MlflowException as e:
    if "RESOURCE_ALREADY_EXISTS" in str(e):
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment:
            experiment_id = experiment.experiment_id
            print(f"--- Debug: Experimento existente, ID: {experiment_id} ---")
        else:
            print("--- ERROR: No se pudo obtener el experimento existente ---")
            sys.exit(1)
    else:
        raise e

if experiment_id is None:
    print("--- ERROR FATAL: Sin ID de experimento ---")
    sys.exit(1)

# --- Datos y entrenamiento ---
X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
preds = model.predict(X_test)
mse = mean_squared_error(y_test, preds)
print(f"--- Debug: MSE calculado: {mse:.4f} ---")

# --- Guardar model.pkl para validate.py ---
model_pkl_path = os.path.join(workspace_dir, "model.pkl")
joblib.dump(model, model_pkl_path)
print(f"--- Debug: Modelo guardado como model.pkl en: {model_pkl_path} ---")

# --- Run de MLflow ---
try:
    with mlflow.start_run(experiment_id=experiment_id) as run:
        run_id = run.info.run_id
        print(f"--- Debug: Run ID: {run_id} ---")
        print(f"--- Debug: Artifact URI: {run.info.artifact_uri} ---")

        mlflow.log_metric("mse", mse)

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model"
        )

        # También guardar model.pkl como artefacto en MLflow
        mlflow.log_artifact(model_pkl_path, artifact_path="pkl")

        print(f"✅ Modelo registrado correctamente en MLflow. MSE: {mse:.4f}")

except Exception as e:
    print(f"\n--- ERROR durante la ejecución de MLflow ---")
    traceback.print_exc()
    sys.exit(1)
