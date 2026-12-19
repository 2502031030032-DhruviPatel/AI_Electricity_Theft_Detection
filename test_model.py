import joblib
import os

# Model file path
model_path = os.path.join(
    "models",
    "electricity_theft_model.joblib"
)

# Load trained model
try:
    model = joblib.load(model_path)

    print("--------------------------------")
    print("MODEL LOADED SUCCESSFULLY!")
    print("--------------------------------")

    print("Model Details:")
    print(model)

except FileNotFoundError:
    print("ERROR: Model file not found!")

except Exception as e:
    print("ERROR:", e)