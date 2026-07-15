"""
Playground Series S6E2 - Single model runs with best HPO configs from v2.
Generates individual submissions for XGB, LGB, CAT plus raw-features versions.
"""

import os
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")

N_CORES = os.cpu_count() or 4
N_FOLDS = 5
SEEDS = [42, 123, 456]

# =============================================================================
# 1. Load data
# =============================================================================
train = pd.read_csv("playground-series-s6e2/train.csv")
test = pd.read_csv("playground-series-s6e2/test.csv")

target_col = "Heart Disease"
id_col = "id"

le = LabelEncoder()
train[target_col] = le.fit_transform(train[target_col])
print(f"Label mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")

test_ids = test[id_col].copy()


# =============================================================================
# 2. Feature Engineering
# =============================================================================
def engineer_features(df):
    d = df.copy()
    d["predicted_max_HR"] = 220 - d["Age"]
    d["pct_max_HR"] = d["Max HR"] / d["predicted_max_HR"]
    d["HR_deficit"] = d["predicted_max_HR"] - d["Max HR"]
    d["ST_composite"] = d["ST depression"] * d["Slope of ST"]
    d["ST_depression_sq"] = d["ST depression"] ** 2
    d["ST_slope_depression_ratio"] = d["ST depression"] / (d["Slope of ST"] + 0.1)
    d["has_ST_depression"] = (d["ST depression"] > 0).astype(int)
    d["exercise_ischemia"] = d["Exercise angina"] * d["ST depression"]
    d["exercise_ST_slope"] = d["Exercise angina"] * d["Slope of ST"]
    d["exercise_HR_response"] = d["Exercise angina"] * d["pct_max_HR"]
    d["vessel_thallium"] = d["Number of vessels fluro"] * d["Thallium"]
    d["any_vessel_disease"] = (d["Number of vessels fluro"] > 0).astype(int)
    d["severe_vessel_disease"] = (d["Number of vessels fluro"] >= 2).astype(int)
    d["thallium_abnormal"] = (d["Thallium"] != 3).astype(int)
    d["imaging_severity"] = d["any_vessel_disease"] + d["thallium_abnormal"]
    d["asymptomatic_pain"] = (d["Chest pain type"] == 4).astype(int)
    d["chest_pain_exercise"] = d["Chest pain type"] * d["Exercise angina"]
    d["age_sex"] = d["Age"] * d["Sex"]
    d["age_chest_pain"] = d["Age"] * d["Chest pain type"]
    d["age_ST_depression"] = d["Age"] * d["ST depression"]
    d["hypertension"] = (d["BP"] >= 140).astype(int)
    d["BP_age_interaction"] = d["BP"] * d["Age"]
    d["high_cholesterol"] = (d["Cholesterol"] >= 240).astype(int)
    d["cholesterol_age"] = d["Cholesterol"] * d["Age"]
    d["risk_score"] = (
        d["Sex"]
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
    d["thallium_x_vessels"] = d["Thallium"] * d["Number of vessels fluro"]
    d["thallium_x_exercise"] = d["Thallium"] * d["Exercise angina"]
    d["thallium_x_chest_pain"] = d["Thallium"] * d["Chest pain type"]
    d["thallium_x_maxHR"] = d["Thallium"] * d["Max HR"]
    d["vessels_x_exercise"] = d["Number of vessels fluro"] * d["Exercise angina"]
    d["vessels_x_ST"] = d["Number of vessels fluro"] * d["ST depression"]
    d["chest_pain_x_ST"] = d["Chest pain type"] * d["ST depression"]
    d["maxHR_x_ST"] = d["Max HR"] * d["ST depression"]
    d["cholesterol_per_age"] = d["Cholesterol"] / (d["Age"] + 1)
    d["BP_per_age"] = d["BP"] / (d["Age"] + 1)
    d["maxHR_per_age"] = d["Max HR"] / (d["Age"] + 1)
    return d


# Prepare both raw and engineered feature sets
raw_features = [c for c in train.columns if c not in [id_col, target_col]]
train_fe = engineer_features(train)
test_fe = engineer_features(test)
eng_features = [c for c in train_fe.columns if c not in [id_col, target_col]]

y = train[target_col].copy()

print(f"Raw features: {len(raw_features)}, Engineered features: {len(eng_features)}")

# =============================================================================
# 3. Best HPO configs from v2
# =============================================================================
xgb_params = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "tree_method": "hist",
    "n_estimators": 3000,
    "early_stopping_rounds": 100,
    "nthread": N_CORES,
    "verbosity": 0,
    "max_depth": 4,
    "learning_rate": 0.04403973892496082,
    "subsample": 0.81891373043308,
    "colsample_bytree": 0.7681550552466809,
    "min_child_weight": 5,
    "reg_alpha": 1.758534331520385,
    "reg_lambda": 0.017300402924061018,
    "gamma": 1.9404645056168612,
    "max_bin": 256,
}

lgb_params = {
    "objective": "binary",
    "metric": "auc",
    "n_estimators": 3000,
    "n_jobs": N_CORES,
    "verbose": -1,
    "max_depth": 4,
    "num_leaves": 114,
    "learning_rate": 0.02690495371162124,
    "subsample": 0.8470851867111202,
    "colsample_bytree": 0.8051576992510072,
    "min_child_weight": 5.160047906862195,
    "reg_alpha": 2.221138284499218,
    "reg_lambda": 0.08412786907208482,
    "min_split_gain": 0.985494724543938,
}

cat_params = {
    "iterations": 3000,
    "eval_metric": "AUC",
    "verbose": 0,
    "thread_count": N_CORES,
    "early_stopping_rounds": 100,
    "learning_rate": 0.03853185246355298,
    "depth": 4,
    "l2_leaf_reg": 0.1867746849091627,
    "subsample": 0.9764767657073304,
    "colsample_bylevel": 0.8531249777381079,
    "min_data_in_leaf": 38,
    "random_strength": 1.3730721218797863,
    "bagging_temperature": 2.4428505096685162,
}


# =============================================================================
# 4. Single-model training function
# =============================================================================
def train_single_model(model_name, model_params, X_train, X_test_data, y_train, seeds, n_folds):
    """Train a single model with multi-seed averaging."""
    oof = np.zeros(len(X_train))
    test_preds = np.zeros(len(X_test_data))

    for seed_i, seed in enumerate(seeds):
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        oof_seed = np.zeros(len(X_train))
        test_seed = np.zeros(len(X_test_data))

        for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

            if model_name == "xgb":
                p = {**model_params, "random_state": seed}
                model = xgb.XGBClassifier(**p)
                model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
            elif model_name == "lgb":
                p = {**model_params, "random_state": seed}
                model = lgb.LGBMClassifier(**p)
                model.fit(
                    X_tr, y_tr,
                    eval_set=[(X_val, y_val)],
                    callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
                )
            elif model_name == "cat":
                p = {**model_params, "random_seed": seed}
                model = CatBoostClassifier(**p)
                model.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=100)

            oof_seed[val_idx] = model.predict_proba(X_val)[:, 1]
            test_seed += model.predict_proba(X_test_data)[:, 1] / n_folds

            fold_auc = roc_auc_score(y_val, oof_seed[val_idx])
            print(f"  Seed {seed} Fold {fold+1}: {fold_auc:.5f}")

        oof += oof_seed / len(seeds)
        test_preds += test_seed / len(seeds)
        print(f"  Seed {seed} OOF: {roc_auc_score(y_train, oof_seed):.5f}")

    final_auc = roc_auc_score(y_train, oof)
    print(f"  >> FINAL OOF AUC: {final_auc:.5f}\n")
    return oof, test_preds, final_auc


# =============================================================================
# 5. Run all single models
# =============================================================================
os.makedirs("submissions", exist_ok=True)
results = {}

# --- With engineered features ---
X_eng = train_fe[eng_features]
X_test_eng = test_fe[eng_features]

for name, params in [("xgb", xgb_params), ("lgb", lgb_params), ("cat", cat_params)]:
    print(f"{'='*60}")
    print(f"{name.upper()} - Engineered features ({len(eng_features)})")
    print(f"{'='*60}")
    oof, test_p, auc = train_single_model(name, params, X_eng, X_test_eng, y, SEEDS, N_FOLDS)
    results[f"{name}_eng"] = {"oof": oof, "test": test_p, "auc": auc}

    sub = pd.DataFrame({id_col: test_ids, target_col: test_p})
    sub.to_csv(f"submissions/submission_v2_{name}_eng.csv", index=False)

# --- With raw features only ---
X_raw = train[raw_features]
X_test_raw = test[raw_features]

for name, params in [("xgb", xgb_params), ("lgb", lgb_params), ("cat", cat_params)]:
    print(f"{'='*60}")
    print(f"{name.upper()} - Raw features ({len(raw_features)})")
    print(f"{'='*60}")
    oof, test_p, auc = train_single_model(name, params, X_raw, X_test_raw, y, SEEDS, N_FOLDS)
    results[f"{name}_raw"] = {"oof": oof, "test": test_p, "auc": auc}

    sub = pd.DataFrame({id_col: test_ids, target_col: test_p})
    sub.to_csv(f"submissions/submission_v2_{name}_raw.csv", index=False)

# =============================================================================
# 6. Summary
# =============================================================================
print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
print(f"{'Model':<20} {'OOF AUC':>10}")
print(f"{'-'*30}")
for key in sorted(results.keys()):
    print(f"  {key:<18} {results[key]['auc']:.5f}")

print(f"\nSubmissions saved to submissions/submission_v2_*.csv")
