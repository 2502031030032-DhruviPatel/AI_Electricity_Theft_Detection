# AI-Based Electricity Theft Detection System

A beginner-friendly AI/ML project that demonstrates how electricity consumption patterns can be analyzed and unusual patterns flagged using a Random Forest classifier.

## Important limitation
The included dataset is **synthetic demonstration data**. The model learns patterns created by a simulation rule. Its metrics are not evidence of real-world theft-detection accuracy. A flagged result is not proof of theft. Real use requires authorized, representative, labelled utility data, careful validation, privacy safeguards, and human investigation.

## Project contents
- `app.py` — Streamlit dashboard with interactive prediction and dataset charts.
- `data/electricity_consumption_synthetic.csv` — 1,800 generated sample records.
- `train_model.py` — trains and evaluates the Random Forest model.
- `models/electricity_theft_model.joblib` — pre-trained model bundle.
- `requirements.txt` — Python dependencies.

## Run locally
1. Install Python 3.10 or newer.
2. Extract this ZIP and open the project folder in IBM Bob (or VS Code).
3. Open the terminal in the project folder.
4. Create and activate a virtual environment (recommended):
   - Windows: `py -m venv .venv` then `.venv\\Scripts\\activate`
   - macOS/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
5. Install packages: `pip install -r requirements.txt`
6. Optional: retrain the model: `python train_model.py`
7. Start the dashboard: `streamlit run app.py`
8. Open the local URL printed in the terminal (usually `http://localhost:8501`).

## IBM Bob instructions
Open the extracted folder in IBM Bob. Ask Bob:
> Read README.md and inspect the entire project. Explain the folder structure, verify that app.py and train_model.py use the same feature names as the CSV and model, install requirements if the environment permits, run the app, fix any errors without changing the project objective, and explain how I can demonstrate the prediction dashboard.

Do not paste secrets or private customer data into the coding assistant.

## Dataset columns
- `Average_Usage_kWh`: average monthly electricity usage.
- `Night_Usage_Ratio`: share of usage occurring at night (0–1).
- `Weekend_Usage_Ratio`: weekend usage relative to a reference level.
- `Monthly_Change_Percent`: percentage change compared with the previous month.
- `Average_Voltage_V`: average voltage.
- `Previous_Month_Usage_kWh`: previous month's consumption.
- `Potential_Anomaly`: target label (0 = no simulated anomaly, 1 = potential anomaly).

## Model
RandomForestClassifier with a stratified 80/20 train/test split. The dashboard displays held-out synthetic-data metrics from the model bundle.

## Suggested project presentation
1. Problem statement and motivation.
2. Dataset and feature descriptions.
3. Data preparation and train/test split.
4. Random Forest overview.
5. Evaluation metrics (accuracy, precision, recall, F1).
6. Dashboard demonstration with one normal-looking and one unusual input.
7. Limitations, ethics, and future scope.
## UI Verification & Sanity Check
- Normal baseline (`Potential_Anomaly = 0`, Row 0: `260.00` UI / `259.81` CSV kWh): **4.0%** (No unusual pattern)
- Normal secondary check (Row 1: `172.40` kWh, `0.00%` monthly change): **31.8%** (No unusual pattern)
- Anomaly cases (`Potential_Anomaly = 1`): **62.4%** and **65.8%** (Potentially unusual consumption pattern detected)
- Notes: Browser number-input `step` validation required `260.00` instead of `259.81`; slider ranges constrained exact decimals; dataset shows class imbalance; scores are raw uncalibrated model outputs (not theft probability) and require meter/billing verification.

### Screenshots
- screenshots/01_dataset_insights.png
- screenshots/02_sample_records.png
- screenshots/03_normal_0_4.0pct.png
- screenshots/04_anomaly_1_62.4_65.8.png
