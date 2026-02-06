"""
Playground Series S6E2 - Heart Disease Prediction
Ensemble of XGBoost, LightGBM, and CatBoost with 5-fold CV.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import warnings
import os

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 1. Load & prep
# ---------------------------------------------------------------------------
train = pd.read_csv("playground-series-s6e2/train.csv")
test = pd.read_csv("playground-series-s6e2/test.csv")

target_col = "Heart Disease"
id_col = "id"

# Encode target: Presence=1, Absence=0
le = LabelEncoder()
train[target_col] = le.fit_transform(train[target_col])
# Presence -> 1, Absence -> 0
print(f"Label mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")

features = [c for c in train.columns if c not in [id_col, target_col]]
X = train[features].copy()
y = train[target_col].copy()
X_test = test[features].copy()
test_ids = test[id_col].copy()

print(f"Train: {X.shape}, Test: {X_test.shape}")
print(f"Target rate: {y.mean():.4f}")

# ---------------------------------------------------------------------------
# 2. Cross-validation setup
# ---------------------------------------------------------------------------
N_FOLDS = 5
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

oof_preds = {"xgb": np.zeros(len(X)), "lgb": np.zeros(len(X)), "cat": np.zeros(len(X))}
test_preds = {"xgb": np.zeros(len(X_test)), "lgb": np.zeros(len(X_test)), "cat": np.zeros(len(X_test))}

# ---------------------------------------------------------------------------
# 3. Model configs
# ---------------------------------------------------------------------------
xgb_params = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_estimators": 1000,
    "verbosity": 0,
}

lgb_params = {
    "objective": "binary",
    "metric": "auc",
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_estimators": 1000,
    "verbose": -1,
}

cat_params = {
    "iterations": 1000,
    "learning_rate": 0.05,
    "depth": 6,
    "eval_metric": "AUC",
    "random_seed": 42,
    "verbose": 0,
    "l2_leaf_reg": 3.0,
    "subsample": 0.8,
}

# ---------------------------------------------------------------------------
# 4. Train with CV
# ---------------------------------------------------------------------------
for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    print(f"\n--- Fold {fold + 1}/{N_FOLDS} ---")
    X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

    # XGBoost
    model_xgb = xgb.XGBClassifier(**xgb_params, early_stopping_rounds=50)
    model_xgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    oof_preds["xgb"][val_idx] = model_xgb.predict_proba(X_val)[:, 1]
    test_preds["xgb"] += model_xgb.predict_proba(X_test)[:, 1] / N_FOLDS
    print(f"  XGB  AUC: {roc_auc_score(y_val, oof_preds['xgb'][val_idx]):.5f}")

    # LightGBM
    model_lgb = lgb.LGBMClassifier(**lgb_params)
    model_lgb.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )
    oof_preds["lgb"][val_idx] = model_lgb.predict_proba(X_val)[:, 1]
    test_preds["lgb"] += model_lgb.predict_proba(X_test)[:, 1] / N_FOLDS
    print(f"  LGB  AUC: {roc_auc_score(y_val, oof_preds['lgb'][val_idx]):.5f}")

    # CatBoost
    model_cat = CatBoostClassifier(**cat_params)
    model_cat.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=50)
    oof_preds["cat"][val_idx] = model_cat.predict_proba(X_val)[:, 1]
    test_preds["cat"] += model_cat.predict_proba(X_test)[:, 1] / N_FOLDS
    print(f"  CAT  AUC: {roc_auc_score(y_val, oof_preds['cat'][val_idx]):.5f}")

# ---------------------------------------------------------------------------
# 5. OOF scores
# ---------------------------------------------------------------------------
print("\n========== OOF AUC Scores ==========")
for name in oof_preds:
    score = roc_auc_score(y, oof_preds[name])
    print(f"  {name.upper()}: {score:.5f}")

# Simple average ensemble
oof_ensemble = (oof_preds["xgb"] + oof_preds["lgb"] + oof_preds["cat"]) / 3
print(f"  ENSEMBLE: {roc_auc_score(y, oof_ensemble):.5f}")

# ---------------------------------------------------------------------------
# 6. Submission
# ---------------------------------------------------------------------------
test_ensemble = (test_preds["xgb"] + test_preds["lgb"] + test_preds["cat"]) / 3

# Check sample submission format
sample_sub = pd.read_csv("playground-series-s6e2/sample_submission.csv")
print(f"\nSample submission columns: {sample_sub.columns.tolist()}")
print(f"Sample submission head:\n{sample_sub.head()}")

# The submission expects integer labels (0/1) based on sample
sub = pd.DataFrame({id_col: test_ids, target_col: (test_ensemble > 0.5).astype(int)})
os.makedirs("submissions", exist_ok=True)
sub.to_csv("submissions/submission_v1.csv", index=False)
print(f"\nSubmission saved: submissions/submission_v1.csv")
print(f"Submission shape: {sub.shape}")
print(f"Prediction distribution:\n{sub[target_col].value_counts()}")

# Also save probability version in case submission expects probabilities
sub_proba = pd.DataFrame({id_col: test_ids, target_col: test_ensemble})
sub_proba.to_csv("submissions/submission_v1_proba.csv", index=False)
print(f"\nProbability submission also saved: submissions/submission_v1_proba.csv")
