import json, os, joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Steel Property Predictor", page_icon="🧪", layout="centered")
st.title("🧪 Steel Property Predictor")
st.caption("Predict mechanical properties from composition / processing inputs")

ARTIFACT_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACT_DIR, "model.joblib")
META_PATH = os.path.join(ARTIFACT_DIR, "meta.json")

if not os.path.exists(MODEL_PATH) or not os.path.exists(META_PATH):
    st.error("No trained model found. Train first: `python train.py --csv data/your.csv --target YourTarget`")
    st.stop()

pipe = joblib.load(MODEL_PATH)
with open(META_PATH) as f:
    meta = json.load(f)

feature_names = meta["features"]
target_name = meta.get("target", "Target")
bg_csv = os.path.join(ARTIFACT_DIR, meta.get("background_csv", ""))

# ---- Sidebar inputs
st.sidebar.header("Inputs")
values = {}
for feat in feature_names:
    lo, hi, default = 0.0, 5.0, 0.0
    fl = feat.lower()
    if fl in ["c", "carbon"]: lo, hi, default = 0.00, 2.50, 0.20
    elif fl in ["mn", "manganese"]: lo, hi, default = 0.00, 3.00, 1.00
    elif fl in ["si", "silicon"]: lo, hi, default = 0.00, 2.00, 0.25
    elif fl in ["ni", "nickel"]: lo, hi, default = 0.00, 5.00, 0.50
    elif fl in ["cr", "chromium"]: lo, hi, default = 0.00, 5.00, 0.50
    elif fl in ["mo", "molybdenum"]: lo, hi, default = 0.00, 2.50, 0.20
    elif fl in ["v", "vanadium"]: lo, hi, default = 0.00, 1.00, 0.10
    elif fl in ["cu", "copper"]: lo, hi, default = 0.00, 1.00, 0.10
    elif fl in ["p", "phosphorus"]: lo, hi, default = 0.000, 0.060, 0.015
    elif fl in ["s", "sulphur", "sulfur"]: lo, hi, default = 0.000, 0.060, 0.010
    elif "temp" in fl: lo, hi, default = 100.0, 1100.0, 300.0
    elif "quench" in fl: lo, hi, default = 0.0, 100.0, 20.0
    elif "time" in fl: lo, hi, default = 0.0, 600.0, 60.0

    step = 0.01 if hi <= 5 else 1.0
    values[feat] = st.sidebar.number_input(f"{feat}", min_value=float(lo), max_value=float(hi), value=float(default), step=step, format="%.4f" if step==0.01 else "%.2f")

df_input = pd.DataFrame([values])

# ---- Background data (for SHAP/permutation)
bg_df = None
if os.path.exists(bg_csv):
    try:
        raw_bg = pd.read_csv(bg_csv)
        # Keep only features; if the training saved target too, drop it.
        cols_present = [c for c in feature_names if c in raw_bg.columns]
        if cols_present:
            bg_df = raw_bg[cols_present].copy()
    except Exception:
        bg_df = None

uploaded_bg = st.file_uploader("Optional: Upload background CSV (same feature columns) for richer SHAP/importance", type=["csv"])
if uploaded_bg is not None:
    try:
        up = pd.read_csv(uploaded_bg)
        cols_present = [c for c in feature_names if c in up.columns]
        if len(cols_present) == len(feature_names):
            bg_df = up[feature_names].copy()
        else:
            st.warning("Uploaded CSV does not contain the expected feature columns; ignoring.")
    except Exception as e:
        st.warning(f"Could not read uploaded CSV: {e}")

# ---- Predict
if st.button("Predict"):
    pred = float(pipe.predict(df_input)[0])
    # Label the prediction clearly with units if target column hints them
    label = target_name
    unit = " (MPa)" if "mpa" in target_name.lower() else ""
    st.success(f"Predicted {label}{unit}: **{pred:.2f}**")

    # Permutation importance (needs background with true y; we estimate without y by using model variance on prediction)
    from sklearn.inspection import permutation_importance
    try:
        if bg_df is None or len(bg_df) < 20:
            st.info("Permutation importance needs a background dataset; upload one or train again to save background.")
        else:
            # Make a proxy y by predicting on bg and using variance-aware scoring
            def score_fn(estimator, X, y=None):
                # negative RMSE against its own prediction mean to get relative sensitivity
                p = estimator.predict(X)
                return -np.sqrt(np.mean((p - p.mean())**2) + 1e-12)
            res = permutation_importance(pipe, bg_df, np.zeros(len(bg_df)), n_repeats=5, random_state=42, scoring=score_fn)
            imp_df = pd.DataFrame({"feature": feature_names, "importance": res.importances_mean})
            imp_df = imp_df.sort_values("importance", ascending=False)
            st.subheader("Feature Importance (Permutation, proxy scoring)")
            st.bar_chart(imp_df.set_index("feature"))
    except Exception as e:
        st.error(f"Permutation importance error: {e}")

    # SHAP (global + local)
    try:
        import shap
        st.subheader("SHAP Summary (Model-level)")
        if bg_df is None or len(bg_df) < 20:
            st.info("Provide a background dataset for SHAP (use file uploader or artifacts/background.csv).")
        else:
            # Function-based explainer over the pipeline
            f = lambda X: pipe.predict(pd.DataFrame(X, columns=feature_names))
            explainer = shap.Explainer(f, bg_df.values, feature_names=feature_names)
            shap_values_bg = explainer(bg_df.values)
            # Beeswarm summary
            import matplotlib.pyplot as plt
            fig = shap.plots.beeswarm(shap_values_bg, show=False)
            st.pyplot(fig)

            # Local explanation for the current input
            st.subheader("SHAP Waterfall (Current Input)")
            shap_values_one = explainer(df_input[feature_names].values)
            fig2 = shap.plots.waterfall(shap_values_one[0], show=False)
            st.pyplot(fig2)
    except Exception as e:
        st.error(f"SHAP error: {e}")
