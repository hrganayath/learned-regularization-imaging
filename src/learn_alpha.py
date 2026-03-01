import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_COLS = [
    "y_mean",
    "y_std",
    "y_norm",
    "noise_sigma",
    "blur_sigma",
    "log_kappa",
    "sv_slope",
    "log_smin",
    "log_smax",
]


def load_alpha_dataset(csv_path="results/alpha_dataset.csv"):
    df = pd.read_csv(csv_path)
    missing = [c for c in FEATURE_COLS + ["log_alpha_star"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")
    X = df[FEATURE_COLS].copy()
    y = df["log_alpha_star"].astype(float).to_numpy()
    return df, X, y


def train_models(X_train, y_train, seed=42):
    seed = int(seed)
    models = {
        "ridge": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "rf": RandomForestRegressor(
            n_estimators=300,
            random_state=seed,
            max_depth=None,
            min_samples_leaf=3,
            n_jobs=-1,
        ),
    }

    fitted = {}
    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        fitted[name] = mdl
    return fitted


def eval_model(model, X_test, y_test):
    pred = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    mae = float(mean_absolute_error(y_test, pred))
    r2 = float(r2_score(y_test, pred))
    return pred, {"rmse": rmse, "mae": mae, "r2": r2}


def train_eval(csv_path="results/alpha_dataset.csv", seed=42, test_size=0.2):
    _, X, y = load_alpha_dataset(csv_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=float(test_size),
        random_state=int(seed),
        shuffle=True,
    )

    models = train_models(X_train, y_train, seed=seed)

    results = {}
    preds = {}
    for name, mdl in models.items():
        pred, metrics = eval_model(mdl, X_test, y_test)
        results[name] = metrics
        preds[name] = pred

    return X_test, y_test, results, models, preds
