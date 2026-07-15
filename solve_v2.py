"""
Playground Series S6E2 - Heart Disease Prediction (v2)
Advanced solution with feature engineering, Optuna HPO, and optimized ensemble.

Key improvements over v1:
- Clinically-motivated feature engineering (interactions, risk scores)
- Optuna-based hyperparameter optimization per model
- Scipy-optimized ensemble weights
- Multi-seed averaging for stability
- Apple Silicon optimized (hist tree method, full CPU threading)
"""

import os
import time
import warnings

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

N_CORES = os.cpu_count() or 4
print(f"Using {N_CORES} CPU cores (Apple Silicon)")

# =============================================================================
# 1. Load data
# =============================================================================
train = pd.read_csv("playground-series-s6e2/train.csv")
test = pd.read_csv("playground-series-s6e2/test.csv")
sample_sub = pd.read_csv("playground-series-s6e2/sample_submission.csv")

target_col = "Heart Disease"
id_col = "id"

le = LabelEncoder()
train[target_col] = le.fit_transform(train[target_col])
print(f"Label mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")

test_ids = test[id_col].copy()
train_ids = train[id_col].copy()


# =============================================================================
# 2. Feature Engineering
# =============================================================================
def engineer_features(df):
    """Create clinically-motivated features from heart disease data."""
    d = df.copy()

    # --- Cardiac physiology features ---
    # Age-predicted max HR and achievement ratio (key clinical metric)
    d["predicted_max_HR"] = 220 - d["Age"]
    d["pct_max_HR"] = d["Max HR"] / d["predicted_max_HR"]
    d["HR_deficit"] = d["predicted_max_HR"] - d["Max HR"]

    # --- ST segment composite features ---
    # ST depression + slope together describe ischemia severity
    d["ST_composite"] = d["ST depression"] * d["Slope of ST"]
    d["ST_depression_sq"] = d["ST depression"] ** 2
    d["ST_slope_depression_ratio"] = d["ST depression"] / (d["Slope of ST"] + 0.1)
    d["has_ST_depression"] = (d["ST depression"] > 0).astype(int)

    # --- Exercise stress features ---
    # Exercise angina + ST depression = exercise-induced ischemia
    d["exercise_ischemia"] = d["Exercise angina"] * d["ST depression"]
    d["exercise_ST_slope"] = d["Exercise angina"] * d["Slope of ST"]
    d["exercise_HR_response"] = d["Exercise angina"] * d["pct_max_HR"]

    # --- Imaging severity ---
    # Number of vessels + Thallium both come from cardiac imaging
    d["vessel_thallium"] = d["Number of vessels fluro"] * d["Thallium"]
    d["any_vessel_disease"] = (d["Number of vessels fluro"] > 0).astype(int)
    d["severe_vessel_disease"] = (d["Number of vessels fluro"] >= 2).astype(int)
    d["thallium_abnormal"] = (d["Thallium"] != 3).astype(int)
    d["imaging_severity"] = d["any_vessel_disease"] + d["thallium_abnormal"]

    # --- Chest pain features ---
    # Type 4 (asymptomatic) is most associated with disease
    d["asymptomatic_pain"] = (d["Chest pain type"] == 4).astype(int)
    d["chest_pain_exercise"] = d["Chest pain type"] * d["Exercise angina"]

    # --- Age-interaction features ---
    d["age_sex"] = d["Age"] * d["Sex"]
    d["age_chest_pain"] = d["Age"] * d["Chest pain type"]
    d["age_ST_depression"] = d["Age"] * d["ST depression"]

    # --- Blood pressure risk ---
    d["hypertension"] = (d["BP"] >= 140).astype(int)
    d["BP_age_interaction"] = d["BP"] * d["Age"]

    # --- Cholesterol risk ---
    d["high_cholesterol"] = (d["Cholesterol"] >= 240).astype(int)
    d["cholesterol_age"] = d["Cholesterol"] * d["Age"]

    # --- Composite clinical risk score ---
    # Sum of risk factors (mimics Framingham-like scoring)
    d["risk_score"] = (
        d["Sex"]  # male
        + (d["Age"] > 55).astype(int)
        + d["hypertension"]
        + d["high_cholesterol"]
        + d["FBS over 120"]
        + d["Exercise angina"]
        + d["has_ST_depression"]
        + d["any_vessel_disease"]
        + d["thallium_abnormal"]
        + d["asymptomatic_pain"]
    )

    # --- Top feature interactions (based on correlation with target) ---
    # Thallium (0.61), Chest pain type (0.46), Max HR (-0.44),
    # Exercise angina (0.44), Vessels (0.44), ST depression (0.43)
    d["thallium_x_vessels"] = d["Thallium"] * d["Number of vessels fluro"]
    d["thallium_x_exercise"] = d["Thallium"] * d["Exercise angina"]
    d["thallium_x_chest_pain"] = d["Thallium"] * d["Chest pain type"]
    d["thallium_x_maxHR"] = d["Thallium"] * d["Max HR"]
    d["vessels_x_exercise"] = d["Number of vessels fluro"] * d["Exercise angina"]
    d["vessels_x_ST"] = d["Number of vessels fluro"] * d["ST depression"]
    d["chest_pain_x_ST"] = d["Chest pain type"] * d["ST depression"]
    d["maxHR_x_ST"] = d["Max HR"] * d["ST depression"]

    # --- Ratio features ---
    d["cholesterol_per_age"] = d["Cholesterol"] / (d["Age"] + 1)
    d["BP_per_age"] = d["BP"] / (d["Age"] + 1)
    d["maxHR_per_age"] = d["Max HR"] / (d["Age"] + 1)

    return d


print("Engineering features...")
train_fe = engineer_features(train)
test_fe = engineer_features(test)

features = [c for c in train_fe.columns if c not in [id_col, target_col]]
X = train_fe[features].copy()
y = train_fe[target_col].copy()
X_test = test_fe[features].copy()

print(f"Features: {len(features)} (was 13 raw)")
print(f"Train: {X.shape}, Test: {X_test.shape}")
print(f"Target rate: {y.mean():.4f}")


# =============================================================================
# 3. Optuna Hyperparameter Optimization
# =============================================================================
N_FOLDS_HPO = 5
N_OPTUNA_TRIALS = 40
HPO_SAMPLE_SIZE = 100_000  # subsample for faster HPO

print(f"\n{'='*60}")
print(f"Hyperparameter optimization ({N_OPTUNA_TRIALS} trials, {HPO_SAMPLE_SIZE} samples)")
print(f"{'='*60}")

# Subsample for HPO speed
rng = np.random.RandomState(42)
hpo_idx = rng.choice(len(X), size=min(HPO_SAMPLE_SIZE, len(X)), replace=False)
X_hpo = X.iloc[hpo_idx].reset_index(drop=True)
y_hpo = y.iloc[hpo_idx].reset_index(drop=True)


def evaluate_cv(model_fn, X_data, y_data, n_folds=N_FOLDS_HPO):
    """Quick CV evaluation for HPO."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    scores = []
    for train_idx, val_idx in skf.split(X_data, y_data):
        X_tr, X_val = X_data.iloc[train_idx], X_data.iloc[val_idx]
        y_tr, y_val = y_data.iloc[train_idx], y_data.iloc[val_idx]
        model = model_fn()
        if isinstance(model, xgb.XGBClassifier):
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        elif isinstance(model, lgb.LGBMClassifier):
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
            )
        elif isinstance(model, CatBoostClassifier):
            model.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=50)
        preds = model.predict_proba(X_val)[:, 1]
        scores.append(roc_auc_score(y_val, preds))
    return np.mean(scores)


# --- XGBoost HPO ---
def xgb_objective(trial):
    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",  # optimal for Apple Silicon
        "max_depth": trial.suggest_int("max_depth", 4, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "max_bin": trial.suggest_categorical("max_bin", [256, 512]),
        "n_estimators": 2000,
        "early_stopping_rounds": 50,
        "nthread": N_CORES,
        "random_state": 42,
        "verbosity": 0,
    }
    return evaluate_cv(lambda: xgb.XGBClassifier(**params), X_hpo, y_hpo)


print("\n[1/3] Tuning XGBoost...")
t0 = time.time()
xgb_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
xgb_study.optimize(xgb_objective, n_trials=N_OPTUNA_TRIALS, show_progress_bar=True)
print(f"  Best XGB AUC: {xgb_study.best_value:.5f} ({time.time()-t0:.0f}s)")
xgb_best = xgb_study.best_params


# --- LightGBM HPO ---
def lgb_objective(trial):
    params = {
        "objective": "binary",
        "metric": "auc",
        "max_depth": trial.suggest_int("max_depth", 4, 10),
        "num_leaves": trial.suggest_int("num_leaves", 20, 150),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_float("min_child_weight", 0.1, 10.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 1.0),
        "n_estimators": 2000,
        "n_jobs": N_CORES,
        "random_state": 42,
        "verbose": -1,
    }
    return evaluate_cv(lambda: lgb.LGBMClassifier(**params), X_hpo, y_hpo)


print("\n[2/3] Tuning LightGBM...")
t0 = time.time()
lgb_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
lgb_study.optimize(lgb_objective, n_trials=N_OPTUNA_TRIALS, show_progress_bar=True)
print(f"  Best LGB AUC: {lgb_study.best_value:.5f} ({time.time()-t0:.0f}s)")
lgb_best = lgb_study.best_params


# --- CatBoost HPO ---
def cat_objective(trial):
    params = {
        "iterations": 2000,
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "depth": trial.suggest_int("depth", 4, 10),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-2, 10.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.5, 1.0),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 50),
        "random_strength": trial.suggest_float("random_strength", 0.0, 5.0),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 5.0),
        "eval_metric": "AUC",
        "random_seed": 42,
        "verbose": 0,
        "thread_count": N_CORES,
        "early_stopping_rounds": 50,
    }
    return evaluate_cv(lambda: CatBoostClassifier(**params), X_hpo, y_hpo)


print("\n[3/3] Tuning CatBoost...")
t0 = time.time()
cat_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
cat_study.optimize(cat_objective, n_trials=N_OPTUNA_TRIALS, show_progress_bar=True)
print(f"  Best CAT AUC: {cat_study.best_value:.5f} ({time.time()-t0:.0f}s)")
cat_best = cat_study.best_params


# =============================================================================
# 4. Full CV Training with Optimized Params + Multi-seed
# =============================================================================
N_FOLDS = 5
SEEDS = [42, 123, 456]

print(f"\n{'='*60}")
print(f"Full training: {N_FOLDS}-fold CV x {len(SEEDS)} seeds")
print(f"{'='*60}")

# Build final param dicts
xgb_final = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "tree_method": "hist",
    "n_estimators": 3000,
    "early_stopping_rounds": 100,
    "nthread": N_CORES,
    "verbosity": 0,
    **xgb_best,
}

lgb_final = {
    "objective": "binary",
    "metric": "auc",
    "n_estimators": 3000,
    "n_jobs": N_CORES,
    "verbose": -1,
    **lgb_best,
}

cat_final = {
    "iterations": 3000,
    "eval_metric": "AUC",
    "verbose": 0,
    "thread_count": N_CORES,
    "early_stopping_rounds": 100,
    **cat_best,
}

print(f"\nXGB params: {xgb_final}")
print(f"\nLGB params: {lgb_final}")
print(f"\nCAT params: {cat_final}")

# Accumulators across seeds
oof_all = {"xgb": np.zeros(len(X)), "lgb": np.zeros(len(X)), "cat": np.zeros(len(X))}
test_all = {"xgb": np.zeros(len(X_test)), "lgb": np.zeros(len(X_test)), "cat": np.zeros(len(X_test))}

for seed_i, seed in enumerate(SEEDS):
    print(f"\n--- Seed {seed} ({seed_i+1}/{len(SEEDS)}) ---")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)

    oof_preds = {"xgb": np.zeros(len(X)), "lgb": np.zeros(len(X)), "cat": np.zeros(len(X))}
    test_preds = {"xgb": np.zeros(len(X_test)), "lgb": np.zeros(len(X_test)), "cat": np.zeros(len(X_test))}

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # XGBoost
        xgb_p = {**xgb_final, "random_state": seed}
        model_xgb = xgb.XGBClassifier(**xgb_p)
        model_xgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        oof_preds["xgb"][val_idx] = model_xgb.predict_proba(X_val)[:, 1]
        test_preds["xgb"] += model_xgb.predict_proba(X_test)[:, 1] / N_FOLDS

        # LightGBM
        lgb_p = {**lgb_final, "random_state": seed}
        model_lgb = lgb.LGBMClassifier(**lgb_p)
        model_lgb.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
        )
        oof_preds["lgb"][val_idx] = model_lgb.predict_proba(X_val)[:, 1]
        test_preds["lgb"] += model_lgb.predict_proba(X_test)[:, 1] / N_FOLDS

        # CatBoost
        cat_p = {**cat_final, "random_seed": seed}
        model_cat = CatBoostClassifier(**cat_p)
        model_cat.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=100)
        oof_preds["cat"][val_idx] = model_cat.predict_proba(X_val)[:, 1]
        test_preds["cat"] += model_cat.predict_proba(X_test)[:, 1] / N_FOLDS

        print(
            f"  Fold {fold+1}: XGB={roc_auc_score(y_val, oof_preds['xgb'][val_idx]):.5f} "
            f"LGB={roc_auc_score(y_val, oof_preds['lgb'][val_idx]):.5f} "
            f"CAT={roc_auc_score(y_val, oof_preds['cat'][val_idx]):.5f}"
        )

    for name in oof_all:
        oof_all[name] += oof_preds[name] / len(SEEDS)
        test_all[name] += test_preds[name] / len(SEEDS)

    for name in oof_preds:
        print(f"  Seed {seed} OOF {name.upper()}: {roc_auc_score(y, oof_preds[name]):.5f}")


# =============================================================================
# 5. OOF Scores (seed-averaged)
# =============================================================================
print(f"\n{'='*60}")
print("Seed-averaged OOF AUC Scores")
print(f"{'='*60}")
for name in oof_all:
    print(f"  {name.upper()}: {roc_auc_score(y, oof_all[name]):.5f}")

# Simple equal-weight ensemble
oof_equal = (oof_all["xgb"] + oof_all["lgb"] + oof_all["cat"]) / 3
print(f"  EQUAL ENSEMBLE: {roc_auc_score(y, oof_equal):.5f}")


# =============================================================================
# 6. Optimize Ensemble Weights
# =============================================================================
print(f"\n{'='*60}")
print("Optimizing ensemble weights...")
print(f"{'='*60}")

oof_matrix = np.column_stack([oof_all["xgb"], oof_all["lgb"], oof_all["cat"]])


def neg_auc(weights):
    w = np.abs(weights)
    w = w / w.sum()
    blend = oof_matrix @ w
    return -roc_auc_score(y, blend)


best_result = None
best_score = -1

# Try multiple starting points
for start in [
    [1, 1, 1],
    [0.5, 0.3, 0.2],
    [0.2, 0.3, 0.5],
    [0.3, 0.5, 0.2],
    [0.4, 0.4, 0.2],
    [0.2, 0.4, 0.4],
]:
    result = minimize(
        neg_auc,
        x0=start,
        method="Nelder-Mead",
        options={"maxiter": 10000, "xatol": 1e-8, "fatol": 1e-10},
    )
    if -result.fun > best_score:
        best_score = -result.fun
        best_result = result

w_opt = np.abs(best_result.x)
w_opt = w_opt / w_opt.sum()
print(f"  Optimal weights: XGB={w_opt[0]:.4f}, LGB={w_opt[1]:.4f}, CAT={w_opt[2]:.4f}")

oof_optimized = oof_matrix @ w_opt
print(f"  OPTIMIZED ENSEMBLE: {roc_auc_score(y, oof_optimized):.5f}")


# =============================================================================
# 7. Generate Submissions
# =============================================================================
print(f"\n{'='*60}")
print("Generating submissions...")
print(f"{'='*60}")

test_matrix = np.column_stack([test_all["xgb"], test_all["lgb"], test_all["cat"]])
test_optimized = test_matrix @ w_opt

os.makedirs("submissions", exist_ok=True)

# Binary submission (threshold 0.5)
sub = pd.DataFrame({id_col: test_ids, target_col: (test_optimized > 0.5).astype(int)})
sub.to_csv("submissions/submission_v2.csv", index=False)
print(f"  Binary submission: submissions/submission_v2.csv")
print(f"  Distribution: {sub[target_col].value_counts().to_dict()}")

# Probability submission
sub_proba = pd.DataFrame({id_col: test_ids, target_col: test_optimized})
sub_proba.to_csv("submissions/submission_v2_proba.csv", index=False)
print(f"  Proba submission:  submissions/submission_v2_proba.csv")

# Also save equal-weight versions
test_equal = (test_all["xgb"] + test_all["lgb"] + test_all["cat"]) / 3
sub_eq = pd.DataFrame({id_col: test_ids, target_col: (test_equal > 0.5).astype(int)})
sub_eq.to_csv("submissions/submission_v2_equal.csv", index=False)

print(f"\nDone!")
