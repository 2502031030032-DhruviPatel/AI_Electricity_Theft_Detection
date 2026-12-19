"""Train the electricity anomaly classification model on the bundled CSV."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

ROOT = Path(__file__).resolve().parent
data = pd.read_csv(ROOT / "data" / "electricity_consumption_synthetic.csv")
target = "Potential_Anomaly"
features = [c for c in data.columns if c != target]
X_train, X_test, y_train, y_test = train_test_split(
    data[features], data[target], test_size=0.2, random_state=42, stratify=data[target]
)
model = RandomForestClassifier(
    n_estimators=250, max_depth=10, min_samples_leaf=3,
    class_weight="balanced", random_state=42
)
model.fit(X_train, y_train)
pred = model.predict(X_test)
metrics = {
    "accuracy": accuracy_score(y_test, pred),
    "precision": precision_score(y_test, pred, zero_division=0),
    "recall": recall_score(y_test, pred, zero_division=0),
    "f1": f1_score(y_test, pred, zero_division=0)
}
(ROOT / "models").mkdir(exist_ok=True)
joblib.dump({"model": model, "features": features, "metrics": metrics},
            ROOT / "models" / "electricity_theft_model.joblib")
print("Model saved.")
print(json.dumps(metrics, indent=2))
print(classification_report(y_test, pred, zero_division=0))
