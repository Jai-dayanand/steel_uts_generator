import argparse, json, os, joblib, warnings
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")

def get_model():
    """Try XGBoost, else back off to RandomForest."""
    try:
        from xgboost import XGBRegressor
        return XGBRegressor(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.0,
            reg_lambda=1.0,
            random_state=42,
            tree_method="hist"
        )
    except Exception:
        return RandomForestRegressor(
            n_estimators=600,
            max_depth=None,
            min_samples_split=4,
            min_samples_leaf=1,
            n_jobs=-1,
            random_state=42
        )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Path to training CSV")
    parser.add_argument("--target", required=True, help="Target column, e.g., UTS_MPa / fatigue_strength")
    parser.add_argument("--id-cols", nargs="*", default=[], help="Non-feature columns to drop, e.g., heat_id grade")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--outdir", default="artifacts")
    parser.add_argument("--bg-size", type=int, default=200, help="Rows saved for SHAP background")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.csv)
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(axis=1, how="all")

    if args.target not in df.columns:
        raise ValueError(f"Target '{args.target}' not in columns: {df.columns.tolist()}")

    y = df[args.target].values
    drop_cols = set([args.target] + args.id_cols)
    X = df[[c for c in df.columns if c not in drop_cols]]
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        raise ValueError("No numeric features found after dropping id/target columns.")

    X = X[num_cols]

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=args.test_size, random_state=42
    )

    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    pre = ColumnTransformer([("num", num_pipe, num_cols)], remainder="drop")
    model = get_model()
    pipe = Pipeline(steps=[("pre", pre), ("model", model)])

    # Cross-val
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_mae = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error").mean()
    cv_rmse = np.sqrt(-cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_mean_squared_error").mean())
    cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2").mean()

    # Fit & evaluate
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_valid)
    mae = mean_absolute_error(y_valid, preds)
    rmse = np.sqrt(mean_squared_error(y_valid, preds))
    r2 = r2_score(y_valid, preds)

    # Save artifacts
    model_path = os.path.join(args.outdir, "model.joblib")
    meta_path = os.path.join(args.outdir, "meta.json")
    joblib.dump(pipe, model_path)

    # Save a small background sample (features + target) for SHAP/permutation
    bg = pd.concat([X_train, pd.Series(y_train, name=args.target)], axis=1).sample(
        min(args.bg_size, len(X_train)), random_state=42
    )
    bg_path = os.path.join(args.outdir, "background.csv")
    bg.to_csv(bg_path, index=False)

    metrics = {
        "cv": {"MAE": float(cv_mae), "RMSE": float(cv_rmse), "R2": float(cv_r2)},
        "holdout": {"MAE": float(mae), "RMSE": float(rmse), "R2": float(r2)},
        "n_train": int(len(X_train)),
        "n_valid": int(len(X_valid)),
        "features": num_cols,
        "target": args.target,
        "background_csv": "background.csv"
    }
    with open(meta_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("Saved:", model_path)
    print("Saved:", meta_path)
    print("Saved:", bg_path)
    print("Metrics:", json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
