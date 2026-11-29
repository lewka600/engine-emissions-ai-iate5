"""
End-to-end training, validation, failure documentation, and XAI analysis pipeline
for engine exhaust emissions prediction (CO2, NOx, CO) and Euro 6 compliance screening.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.inspection import permutation_importance, partial_dependence


BASE_FEATURES = [
    "rpm",
    "engine_load_pct",
    "coolant_temp_c",
    "intake_air_temp_c",
    "boost_pressure_bar",
    "egr_rate_pct",
    "air_fuel_ratio",
    "injection_timing_btdc",
    "fuel_flow_kgh",
]

TARGETS = ["co2_g_km", "nox_mg_km", "co_mg_km"]

PHYSICAL_BOUNDS = {
    "rpm": (500, 5500),
    "engine_load_pct": (0, 105),
    "coolant_temp_c": (-10, 125),
    "intake_air_temp_c": (-20, 90),
    "boost_pressure_bar": (0.8, 3.2),
    "egr_rate_pct": (0, 65),
    "air_fuel_ratio": (0.9, 4.5),
    "injection_timing_btdc": (-5, 30),
    "fuel_flow_kgh": (0.1, 30.0),
    "co2_g_km": (40, 500),
    "nox_mg_km": (0, 500),
    "co_mg_km": (0, 2000),
}


def clean_dataset(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    n_raw = len(df_raw)
    missing_before = int(df_raw[BASE_FEATURES].isna().sum().sum())

    mask_valid = pd.Series(True, index=df_raw.index)
    outlier_counts = {}
    for col, (lo, hi) in PHYSICAL_BOUNDS.items():
        if col in df_raw.columns:
            col_bad = df_raw[col].notna() & ((df_raw[col] < lo) | (df_raw[col] > hi))
            n_bad = int(col_bad.sum())
            if n_bad > 0:
                outlier_counts[col] = n_bad
            mask_valid &= ~col_bad

    df_clean = df_raw.loc[mask_valid].copy().reset_index(drop=True)
    df_clean["euro6_exceedance"] = (
        (df_clean["nox_mg_km"] > 80.0) | (df_clean["co_mg_km"] > 500.0)
    ).astype(int)

    stats = {
        "raw_rows": n_raw,
        "removed_outlier_rows": int(n_raw - len(df_clean)),
        "clean_rows": int(len(df_clean)),
        "missing_values_before_imputation": missing_before,
        "outliers_by_column": outlier_counts,
        "euro6_exceedance_rate_pct": round(float(df_clean["euro6_exceedance"].mean() * 100), 2),
    }
    return df_clean, stats


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    X = df[BASE_FEATURES].copy()
    X["power_index"] = (X["rpm"] * X["engine_load_pct"]) / 1000.0
    X["thermal_load_proxy"] = X["engine_load_pct"] * X["boost_pressure_bar"] / (X["egr_rate_pct"] + 5.0)
    X["cold_deficit_c"] = np.maximum(0.0, 75.0 - X["coolant_temp_c"])
    X["fuel_per_krpm"] = X["fuel_flow_kgh"] / (X["rpm"] / 1000.0)
    return X


def eval_regression(y_true, y_pred) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": round(rmse, 3), "mae": round(mae, 3), "r2": round(r2, 4)}


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    df_raw = pd.read_csv(os.path.join("data", "engine_emissions_raw.csv"))
    df_clean, clean_stats = clean_dataset(df_raw)
    df_clean.to_csv(os.path.join("data", "engine_emissions_clean.csv"), index=False)

    # Documented Failure 1: Naive preprocessing on raw uncleaned data
    X_raw_naive = df_raw[BASE_FEATURES].fillna(0.0)
    y_raw_nox = df_raw["nox_mg_km"].values
    X_rn_tr, X_rn_te, y_rn_tr, y_rn_te = train_test_split(
        X_raw_naive, y_raw_nox, test_size=0.20, random_state=42
    )
    naive_lr = Pipeline([("scaler", StandardScaler()), ("lr", LinearRegression())])
    naive_lr.fit(X_rn_tr, y_rn_tr)
    failure1_metrics = eval_regression(y_rn_te, naive_lr.predict(X_rn_te))

    # Stratified 80/20 split
    train_idx, test_idx = train_test_split(
        np.arange(len(df_clean)),
        test_size=0.20,
        random_state=42,
        stratify=df_clean["regime"],
    )

    df_tr = df_clean.iloc[train_idx].reset_index(drop=True)
    df_te = df_clean.iloc[test_idx].reset_index(drop=True)

    imputer = SimpleImputer(strategy="median")
    tr_base_imp = pd.DataFrame(imputer.fit_transform(df_tr[BASE_FEATURES]), columns=BASE_FEATURES)
    te_base_imp = pd.DataFrame(imputer.transform(df_te[BASE_FEATURES]), columns=BASE_FEATURES)

    X_tr = add_engineered_features(tr_base_imp)
    X_te = add_engineered_features(te_base_imp)
    feature_names = list(X_tr.columns)

    def make_models():
        return {
            "Baseline_LinearRegression": Pipeline([
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]),
            "Failure2_Unreg_DecisionTree": DecisionTreeRegressor(random_state=42),
            "Benchmark_RandomForest": RandomForestRegressor(
                n_estimators=250, max_depth=14, min_samples_leaf=3, random_state=42, n_jobs=-1
            ),
            "Proposed_HistGradientBoosting": HistGradientBoostingRegressor(
                max_iter=350,
                learning_rate=0.045,
                max_depth=6,
                min_samples_leaf=10,
                l2_regularization=0.5,
                random_state=42,
            ),
        }

    results = {
        "cleaning_stats": clean_stats,
        "split_info": {
            "train_rows": int(len(df_tr)),
            "test_rows": int(len(df_te)),
            "features_base": BASE_FEATURES,
            "features_all": feature_names,
        },
        "failure1_naive_raw_nox": failure1_metrics,
        "targets": {},
    }

    trained_proposed = {}
    test_preds_df = df_te[["regime"] + BASE_FEATURES + TARGETS + ["euro6_exceedance"]].copy()

    depth_sweep = []
    for d in [2, 3, 4, 5, 6, 8, 10, 14, 20]:
        dt = DecisionTreeRegressor(max_depth=d, random_state=42)
        dt.fit(X_tr, df_tr["nox_mg_km"])
        dt_tr_rmse = float(np.sqrt(mean_squared_error(df_tr["nox_mg_km"], dt.predict(X_tr))))
        dt_te_rmse = float(np.sqrt(mean_squared_error(df_te["nox_mg_km"], dt.predict(X_te))))

        hgb = HistGradientBoostingRegressor(
            max_iter=350, learning_rate=0.045, max_depth=d, min_samples_leaf=10,
            l2_regularization=0.5, random_state=42
        )
        hgb.fit(X_tr, df_tr["nox_mg_km"])
        hgb_tr_rmse = float(np.sqrt(mean_squared_error(df_tr["nox_mg_km"], hgb.predict(X_tr))))
        hgb_te_rmse = float(np.sqrt(mean_squared_error(df_te["nox_mg_km"], hgb.predict(X_te))))
        depth_sweep.append({
            "max_depth": d,
            "dt_train_rmse": round(dt_tr_rmse, 3),
            "dt_test_rmse": round(dt_te_rmse, 3),
            "hgb_train_rmse": round(hgb_tr_rmse, 3),
            "hgb_test_rmse": round(hgb_te_rmse, 3),
        })
    results["depth_sweep_nox"] = depth_sweep

    xai_importances = {}
    for target in TARGETS:
        y_tr = df_tr[target].values
        y_te = df_te[target].values
        models = make_models()
        target_res = {}

        for mname, model in models.items():
            model.fit(X_tr, y_tr)
            pred_tr = model.predict(X_tr)
            pred_te = model.predict(X_te)
            target_res[mname] = {
                "train": eval_regression(y_tr, pred_tr),
                "test": eval_regression(y_te, pred_te),
            }
            if mname == "Baseline_LinearRegression":
                test_preds_df[f"{target}_pred_baseline"] = np.round(pred_te, 2)
            elif mname == "Proposed_HistGradientBoosting":
                test_preds_df[f"{target}_pred_proposed"] = np.round(pred_te, 2)
                trained_proposed[target] = model

                cv = KFold(n_splits=5, shuffle=True, random_state=42)
                cv_r2 = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="r2")
                target_res[mname]["cv5_r2_mean"] = round(float(cv_r2.mean()), 4)
                target_res[mname]["cv5_r2_std"] = round(float(cv_r2.std()), 4)

                perm = permutation_importance(
                    model, X_te, y_te, n_repeats=15, random_state=42, scoring="r2"
                )
                imp_dict = {
                    feat: {
                        "mean": round(float(perm.importances_mean[i]), 4),
                        "std": round(float(perm.importances_std[i]), 4),
                    }
                    for i, feat in enumerate(feature_names)
                }
                xai_importances[target] = imp_dict

        results["targets"][target] = target_res

    results["xai_permutation_importance"] = xai_importances

    pdp_egr = partial_dependence(trained_proposed["nox_mg_km"], X_te, features=["egr_rate_pct"], grid_resolution=30)
    pdp_load = partial_dependence(trained_proposed["nox_mg_km"], X_te, features=["engine_load_pct"], grid_resolution=30)
    pdp_cool = partial_dependence(trained_proposed["nox_mg_km"], X_te, features=["coolant_temp_c"], grid_resolution=30)
    results["pdp_nox"] = {
        "egr_grid": [round(float(v), 2) for v in pdp_egr["grid_values"][0]],
        "egr_avg": [round(float(v), 2) for v in pdp_egr["average"][0]],
        "load_grid": [round(float(v), 2) for v in pdp_load["grid_values"][0]],
        "load_avg": [round(float(v), 2) for v in pdp_load["average"][0]],
        "coolant_grid": [round(float(v), 2) for v in pdp_cool["grid_values"][0]],
        "coolant_avg": [round(float(v), 2) for v in pdp_cool["average"][0]],
    }

    y_cls_true = test_preds_df["euro6_exceedance"].values
    y_cls_base = (
        (test_preds_df["nox_mg_km_pred_baseline"] > 80.0)
        | (test_preds_df["co_mg_km_pred_baseline"] > 500.0)
    ).astype(int).values
    y_cls_prop = (
        (test_preds_df["nox_mg_km_pred_proposed"] > 80.0)
        | (test_preds_df["co_mg_km_pred_proposed"] > 500.0)
    ).astype(int).values

    def eval_cls(yt, yp):
        cm = confusion_matrix(yt, yp).tolist()
        return {
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "precision": round(float(precision_score(yt, yp)), 4),
            "recall": round(float(recall_score(yt, yp)), 4),
            "f1": round(float(f1_score(yt, yp)), 4),
            "confusion_matrix": cm,
        }

    results["euro6_classification"] = {
        "Baseline_LinearRegression": eval_cls(y_cls_true, y_cls_base),
        "Proposed_HistGradientBoosting": eval_cls(y_cls_true, y_cls_prop),
    }

    regime_errors = {}
    for reg in ["idle", "cruise", "high_load", "cold_start"]:
        sub = test_preds_df[test_preds_df["regime"] == reg]
        regime_errors[reg] = {
            "count": int(len(sub)),
            "baseline_nox_rmse": round(float(np.sqrt(mean_squared_error(sub["nox_mg_km"], sub["nox_mg_km_pred_baseline"]))), 2),
            "proposed_nox_rmse": round(float(np.sqrt(mean_squared_error(sub["nox_mg_km"], sub["nox_mg_km_pred_proposed"]))), 2),
            "proposed_co2_rmse": round(float(np.sqrt(mean_squared_error(sub["co2_g_km"], sub["co2_g_km_pred_proposed"]))), 2),
            "proposed_co_rmse": round(float(np.sqrt(mean_squared_error(sub["co_mg_km"], sub["co_mg_km_pred_proposed"]))), 2),
        }
    edge = test_preds_df[(test_preds_df["coolant_temp_c"] < 55) & (test_preds_df["engine_load_pct"] > 65)]
    if len(edge) > 0:
        regime_errors["cold_start_high_load_edge"] = {
            "count": int(len(edge)),
            "baseline_nox_rmse": round(float(np.sqrt(mean_squared_error(edge["nox_mg_km"], edge["nox_mg_km_pred_baseline"]))), 2),
            "proposed_nox_rmse": round(float(np.sqrt(mean_squared_error(edge["nox_mg_km"], edge["nox_mg_km_pred_proposed"]))), 2),
        }
    results["regime_errors"] = regime_errors

    test_preds_df["nox_abs_err_proposed"] = np.abs(
        test_preds_df["nox_mg_km"] - test_preds_df["nox_mg_km_pred_proposed"]
    )
    best_row = test_preds_df.nsmallest(1, "nox_abs_err_proposed").iloc[0].to_dict()
    worst_row = test_preds_df.nlargest(1, "nox_abs_err_proposed").iloc[0].to_dict()
    results["example_cases"] = {"best_nox_case": best_row, "worst_nox_case": worst_row}

    test_preds_df.to_csv(os.path.join("data", "test_predictions.csv"), index=False)
    with open(os.path.join("data", "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    bundle = {
        "imputer": imputer,
        "models": trained_proposed,
        "base_features": BASE_FEATURES,
        "feature_names": feature_names,
        "feature_medians": tr_base_imp.median().to_dict(),
    }
    with open(os.path.join("models", "emissions_bundle.pkl"), "wb") as f:
        pickle.dump(bundle, f)

    print("Training & evaluation complete.")


if __name__ == "__main__":
    main()
