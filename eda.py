# %% [markdown]
# # Playground Series S6E2 - Heart Disease Prediction EDA
# Binary classification: predict Heart Disease (Presence/Absence)

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)

# %%
train = pd.read_csv("playground-series-s6e2/train.csv")
test = pd.read_csv("playground-series-s6e2/test.csv")
print(f"Train shape: {train.shape}")
print(f"Test shape:  {test.shape}")

# %% [markdown]
# ## 1. Data Overview

# %%
train.info()

# %%
train.describe()

# %%
train.head(10)

# %% [markdown]
# ## 2. Missing Values

# %%
missing_train = train.isnull().sum()
missing_test = test.isnull().sum()
missing_df = pd.DataFrame({"train_missing": missing_train, "test_missing": missing_test})
print(missing_df[missing_df.sum(axis=1) > 0] if missing_df.sum(axis=1).any() else "No missing values!")

# %% [markdown]
# ## 3. Target Distribution

# %%
fig, ax = plt.subplots(1, 1, figsize=(6, 4))
target_counts = train["Heart Disease"].value_counts()
target_counts.plot(kind="bar", ax=ax, color=["steelblue", "salmon"])
ax.set_title("Target Distribution (Heart Disease)")
ax.set_ylabel("Count")
for i, v in enumerate(target_counts.values):
    ax.text(i, v + 1000, f"{v} ({v/len(train)*100:.1f}%)", ha="center", fontsize=11)
plt.tight_layout()
plt.savefig("eda_target_dist.png", dpi=100)
plt.show()

# %% [markdown]
# ## 4. Feature Distributions - Train vs Test Comparison
# This is critical: we look for distribution shift between train and test.

# %%
features = [c for c in train.columns if c not in ["id", "Heart Disease"]]
print(f"Features ({len(features)}): {features}")

# %%
# Numerical features: overlay train vs test histograms
numerical_feats = ["Age", "BP", "Cholesterol", "Max HR", "ST depression"]
categorical_feats = [f for f in features if f not in numerical_feats]

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()
for i, feat in enumerate(numerical_feats):
    ax = axes[i]
    ax.hist(train[feat], bins=50, alpha=0.6, density=True, label="Train", color="steelblue")
    ax.hist(test[feat], bins=50, alpha=0.6, density=True, label="Test", color="salmon")
    ax.set_title(f"{feat} - Train vs Test")
    ax.legend()

# KS test summary in last subplot
from scipy.stats import ks_2samp

ks_results = []
for feat in features:
    stat, pval = ks_2samp(train[feat], test[feat])
    ks_results.append({"Feature": feat, "KS Statistic": stat, "p-value": pval})
ks_df = pd.DataFrame(ks_results).sort_values("KS Statistic", ascending=False)

ax = axes[-1]
ax.axis("off")
ax.set_title("KS Test: Train vs Test", fontsize=12)
table_data = ks_df[["Feature", "KS Statistic", "p-value"]].values.tolist()
table = ax.table(
    cellText=[[r[0], f"{r[1]:.4f}", f"{r[2]:.2e}"] for r in table_data],
    colLabels=["Feature", "KS Stat", "p-value"],
    cellLoc="center",
    loc="center",
)
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.4)

plt.tight_layout()
plt.savefig("eda_train_vs_test_numerical.png", dpi=100)
plt.show()

# %%
# Categorical features: bar chart comparison (normalized)
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
axes = axes.flatten()
for i, feat in enumerate(categorical_feats):
    ax = axes[i]
    train_vc = train[feat].value_counts(normalize=True).sort_index()
    test_vc = test[feat].value_counts(normalize=True).sort_index()
    idx = sorted(set(train_vc.index) | set(test_vc.index))
    x = np.arange(len(idx))
    width = 0.35
    ax.bar(x - width / 2, [train_vc.get(k, 0) for k in idx], width, label="Train", color="steelblue")
    ax.bar(x + width / 2, [test_vc.get(k, 0) for k in idx], width, label="Test", color="salmon")
    ax.set_title(feat)
    ax.set_xticks(x)
    ax.set_xticklabels(idx)
    ax.legend(fontsize=8)
# hide unused subplots
for j in range(len(categorical_feats), len(axes)):
    axes[j].set_visible(False)
plt.tight_layout()
plt.savefig("eda_train_vs_test_categorical.png", dpi=100)
plt.show()

# %% [markdown]
# ## 5. Correlation Matrix

# %%
# Encode target for correlation
train_encoded = train.copy()
train_encoded["Heart Disease"] = (train_encoded["Heart Disease"] == "Presence").astype(int)

fig, ax = plt.subplots(figsize=(12, 10))
corr = train_encoded.drop(columns=["id"]).corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
ax.set_title("Feature Correlation Matrix (train)")
plt.tight_layout()
plt.savefig("eda_correlation.png", dpi=100)
plt.show()

# %% [markdown]
# ## 6. Feature vs Target

# %%
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()
for i, feat in enumerate(numerical_feats):
    ax = axes[i]
    for label, color in [("Absence", "steelblue"), ("Presence", "salmon")]:
        subset = train[train["Heart Disease"] == label]
        ax.hist(subset[feat], bins=50, alpha=0.6, density=True, label=label, color=color)
    ax.set_title(f"{feat} by Heart Disease")
    ax.legend()
axes[-1].set_visible(False)
plt.tight_layout()
plt.savefig("eda_features_vs_target.png", dpi=100)
plt.show()

# %%
# Categorical features vs target (proportion of Presence)
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
axes = axes.flatten()
for i, feat in enumerate(categorical_feats):
    ax = axes[i]
    ct = pd.crosstab(train[feat], train["Heart Disease"], normalize="index")
    if "Presence" in ct.columns:
        ct["Presence"].plot(kind="bar", ax=ax, color="salmon")
    ax.set_title(f"{feat} - % Presence")
    ax.set_ylabel("Proportion")
    ax.axhline(y=train_encoded["Heart Disease"].mean(), color="black", linestyle="--", alpha=0.5)
for j in range(len(categorical_feats), len(axes)):
    axes[j].set_visible(False)
plt.tight_layout()
plt.savefig("eda_categorical_vs_target.png", dpi=100)
plt.show()

# %% [markdown]
# ## 7. Summary Statistics - Train vs Test

# %%
print("=== Train describe ===")
print(train[features].describe().round(2))
print("\n=== Test describe ===")
print(test[features].describe().round(2))
print("\n=== Difference (train - test) in means ===")
diff = train[features].mean() - test[features].mean()
print(diff.round(4))

# %% [markdown]
# ## 8. KS Test Summary - Distribution Shift Detection

# %%
print(ks_df.to_string(index=False))
print("\nFeatures with significant shift (p < 0.01):")
print(ks_df[ks_df["p-value"] < 0.01]["Feature"].tolist())
