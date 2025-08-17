
# Chemical Composition Control — Starter Kit

This repo helps you build a predictive model for steel properties (e.g., Ultimate Tensile Strength / Fatigue Strength) from chemical composition and processing data, and deploy a quick Streamlit app.

## Quickstart
1) Create a virtual environment and install deps:
```bash
pip install -r requirements.txt
```
2) Put a CSV into `data/` (e.g., Kaggle **Steel Ultimate Tensile Strength** or **Steel Fatigue Strength Prediction**), note the target column name (e.g., `Strength`, `fatigue_strength`).
3) Train:
```bash
python train.py --csv data/your_dataset.csv --target Strength --id-cols formula grade
```
4) Run the app:
```bash
streamlit run app.py
```
5) Open the Streamlit URL, enter composition/processing values, and get a prediction + feature importances.

## Notes
- The trainer saves the model and feature metadata under `artifacts/`.
- If `xgboost` isn't available, it falls back to `RandomForestRegressor`.
- Feature importances use permutation importances and SHAP (if available).
