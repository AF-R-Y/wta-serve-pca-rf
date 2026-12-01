# -*- coding: utf-8 -*-
"""
随机森林 + Permutation Importance
2021-2025 所有赛季数据合并（包含同一球员跨年记录）
按球员分组划分（GroupShuffleSplit / StratifiedGroupKFold）避免数据泄漏

标签定义：
  label = 1 -> Higher
  label = 0 -> Lower
"""

import os
import warnings
warnings.filterwarnings("ignore")

import unicodedata
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    GroupShuffleSplit, StratifiedGroupKFold, cross_validate
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_auc_score, roc_curve
)

# ============================================================
# 1. 配置
# ============================================================
FILE_HIGH = "../data/球员原始数据_簇1_1100条.xlsx"   # Higher (label=1)
FILE_LOW  = "../data/球员原始数据_簇0_514条.xlsx"    # Lower (label=0)

OUTPUT_DIR = "rf_results_2021_2025_merged"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.30
N_ESTIMATORS = 500
N_REPEATS_PERM = 30
CV_FOLDS = 5

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ============================================================
# 2. 姓名标准化
# ============================================================
def norm_name(s):
    if pd.isna(s):
        return ""
    s = str(s).strip().lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9 ]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# ============================================================
# 3. 读取并合并
# ============================================================
print("=" * 60)
print("Reading and merging data")
print("=" * 60)

df_high = pd.read_excel(FILE_HIGH)
df_low  = pd.read_excel(FILE_LOW)

for d in [df_high, df_low]:
    if "ACE %" in d.columns and "ACES %" not in d.columns:
        d.rename(columns={"ACE %": "ACES %"}, inplace=True)

df_high["label"] = 1
df_low["label"]  = 0

df = pd.concat([df_high, df_low], ignore_index=True)
df["name_key"] = df["PLAYER"].map(norm_name)

print(f"Total records: {len(df)}")
print(f"High Overall Performance (label=1): {len(df_high)}")
print(f"Low  Overall Performance (label=0): {len(df_low)}")
print(f"Unique players: {df['name_key'].nunique()}")

# ============================================================
# 4. 标签方向校验（基于综合表现指数，不依赖单一发球指标）
# ============================================================
print("\n" + "=" * 60)
print("Label direction check (overall performance index)")
print("=" * 60)

POS_COLS = ["ACES%", "1ST SRV PTS %", "SRV PTS WON %", "BP SVD %", "SRV GM WON %",
            "1ST RTN PTS %", "2ND RTN PTS %", "RTN GM WON %", "BP CONV %", "RTN PTS WON %"]
NEG_COLS = ["DF%"]

z_parts = []
for c in POS_COLS:
    if c in df.columns:
        mu, sd = df[c].mean(), df[c].std(ddof=1)
        if sd > 0:
            z_parts.append((df[c] - mu) / sd)
for c in NEG_COLS:
    if c in df.columns:
        mu, sd = df[c].mean(), df[c].std(ddof=1)
        if sd > 0:
            z_parts.append(-(df[c] - mu) / sd)

if z_parts:
    df["_overall_z"] = sum(z_parts) / len(z_parts)
    m = df.groupby("label")["_overall_z"].mean()
    print(f"label=1 (High Overall) mean overall index: {m.get(1, np.nan):.4f}")
    print(f"label=0 (Low  Overall) mean overall index: {m.get(0, np.nan):.4f}")
    if m.get(1, 0) < m.get(0, 0):
        print("  ⚠ Label direction inverted -> flipping labels")
        df["label"] = 1 - df["label"]
        m = df.groupby("label")["_overall_z"].mean()
        print(f"  After flip: label=1 -> {m.get(1, np.nan):.4f}, "
              f"label=0 -> {m.get(0, np.nan):.4f}")
    else:
        print("  ✓ Label direction correct (1=High Overall, 0=Low Overall)")
    df.drop(columns=["_overall_z"], inplace=True)

# ============================================================
# 5. 特征与缺失处理
# ============================================================
FEATURE_COLS = [
    "ACES%", "DF%",
    "1ST SRV %", "1ST SRV PTS %", "2ND SRV %",
    "SRV PTS WON %", "BP SVD %", "SRV GM WON %",
    "1ST RTN PTS %", "2ND RTN PTS %", "RTN GM WON %",
    "BP CONV %", "RTN PTS WON %"
]

missing_cols = [c for c in FEATURE_COLS if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing feature columns: {missing_cols}")

X = df[FEATURE_COLS].copy()
y = df["label"].copy()
groups = df["name_key"].copy()

mask = X.notna().all(axis=1)
X = X[mask]
y = y[mask]
groups = groups[mask]

print(f"\nAfter removing missing: {len(X)} (High {int((y==1).sum())} / Low {int((y==0).sum())})")
print(f"Unique player groups: {groups.nunique()}")

# ============================================================
# 6. 按球员分组划分训练 / 测试集
# ============================================================
gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
train_idx, test_idx = next(gss.split(X, y, groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
g_train, g_test = groups.iloc[train_idx], groups.iloc[test_idx]

overlap = set(g_train) & set(g_test)
print("\n" + "=" * 60)
print("Grouped train/test split")
print("=" * 60)
print(f"Train: {len(X_train)} records, {g_train.nunique()} players "
      f"(High {int((y_train==1).sum())} / Low {int((y_train==0).sum())})")
print(f"Test : {len(X_test)} records, {g_test.nunique()} players "
      f"(High {int((y_test==1).sum())} / Low {int((y_test==0).sum())})")
print(f"Player overlap between train and test: {len(overlap)}  <- must be 0")

# ============================================================
# 7. 训练随机森林
# ============================================================
rf = RandomForestClassifier(
    n_estimators=N_ESTIMATORS,
    max_depth=None,
    min_samples_split=2,
    random_state=RANDOM_STATE,
    class_weight="balanced",
    n_jobs=-1
)
rf.fit(X_train, y_train)

# ============================================================
# 8. 测试集评估
# ============================================================
y_pred  = rf.predict(X_test)
y_proba = rf.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
cm  = confusion_matrix(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)
report = classification_report(
    y_test, y_pred,
    target_names=["Low Overall Performance (0)", "High Overall Performance (1)"],
    digits=4
)

print("\n" + "=" * 60)
print("Test set evaluation (grouped split)")
print("=" * 60)
print(f"Accuracy : {acc:.4f}")
print(f"ROC-AUC  : {auc:.4f}")
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(report)

tn, fp, fn, tp = cm.ravel()
print(f"\nTN={tn}, FP={fp}, FN={fn}, TP={tp}")

train_acc = accuracy_score(y_train, rf.predict(X_train))
print(f"\nTrain accuracy: {train_acc:.4f}")
print(f"Test  accuracy: {acc:.4f}")
print(f"Gap           : {train_acc - acc:.4f}")

# ============================================================
# 9. 5 折分层分组交叉验证
# ============================================================
sgkf = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

cv_results = cross_validate(
    rf, X, y,
    groups=groups,
    cv=sgkf,
    scoring={"accuracy": "accuracy", "roc_auc": "roc_auc", "f1": "f1"},
    n_jobs=-1,
    return_train_score=False
)

print("\n" + "=" * 60)
print(f"{CV_FOLDS}-fold StratifiedGroupKFold")
print("=" * 60)
for metric in ["accuracy", "roc_auc", "f1"]:
    scores = cv_results[f"test_{metric}"]
    print(f"{metric:>8}: {scores.mean():.4f} +/- {scores.std():.4f}  "
          f"(folds: {', '.join(f'{s:.4f}' for s in scores)})")

print("\n逐折球员分组泄漏检查：")

for fold, (train_idx, val_idx) in enumerate(
    sgkf.split(X, y, groups),
    start=1
):
    train_players = set(groups.iloc[train_idx])
    val_players = set(groups.iloc[val_idx])

    overlap = train_players & val_players

    print(
        f"Fold {fold}: "
        f"训练球员={len(train_players)}, "
        f"验证球员={len(val_players)}, "
        f"重复球员={len(overlap)}"
    )

    assert len(overlap) == 0, (
        f"第 {fold} 折存在球员数据泄漏！"
    )

print("检查通过：五折交叉验证中不存在同一球员跨训练折和验证折的情况。")
# ============================================================
# 10. Permutation Importance (仅此一种，不做 Gini 对比)
# ============================================================
perm_result = permutation_importance(
    rf, X_test, y_test,
    n_repeats=N_REPEATS_PERM,
    random_state=RANDOM_STATE,
    scoring="roc_auc",
    n_jobs=-1
)

perm_df = pd.DataFrame({
    "feature": FEATURE_COLS,
    "perm_importance_mean": perm_result.importances_mean,
    "perm_importance_std":  perm_result.importances_std
}).sort_values("perm_importance_mean", ascending=False).reset_index(drop=True)
perm_df["significant"] = (perm_df["perm_importance_mean"] - perm_df["perm_importance_std"]) > 0

print("\n" + "=" * 60)
print("Permutation Importance (on grouped test set)")
print("=" * 60)
print(perm_df.to_string(index=False))

# ============================================================
# 11. 绘图（全部英文）
# ============================================================
# ---------- (a) ROC 曲线 ----------
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color="#d62728", lw=2.2,
         label=f"Random Forest (AUC = {auc:.4f})")
plt.plot([0, 1], [0, 1], "k--", lw=1, label="Chance (AUC = 0.5)")
plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate", fontsize=12)
plt.title("ROC Curve: Random Forest Classification\n"
          "(High vs. Low Overall Performance, Grouped Split)", fontsize=12)
plt.legend(loc="lower right", fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_curve.png"), dpi=300)
plt.close()

# ---------- (b) Confusion Matrix ----------
plt.figure(figsize=(5.5, 4.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Pred Low", "Pred High"],
            yticklabels=["True Low", "True High"])
plt.xlabel("Predicted Label"); plt.ylabel("True Label")
plt.title("Confusion Matrix\n"
          "(High vs. Low Overall Performance, Grouped Split)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300)
plt.close()

# ---------- (c) Permutation Importance 柱状图 ----------
plot_df = perm_df.sort_values("perm_importance_mean", ascending=True).reset_index(drop=True)

plt.figure(figsize=(8.5, 6.5))
colors = ["#d62728" if sig else "#7f7f7f" for sig in plot_df["significant"]]
bars = plt.barh(
    plot_df["feature"],
    plot_df["perm_importance_mean"],
    xerr=plot_df["perm_importance_std"],
    color=colors,
    ecolor="black",
    capsize=3,
    alpha=0.85,
    edgecolor="black",
    linewidth=0.5
)
plt.axvline(0, color="black", lw=0.8, linestyle="--")
plt.xlabel("Mean Decrease in AUC after Permutation", fontsize=12)
plt.ylabel("Feature", fontsize=12)
plt.title("Permutation Feature Importance\n"
          "(Random Forest, High vs. Low Overall Performance, Grouped Split)", fontsize=12)
plt.grid(axis="x", alpha=0.3)

# 柱末标注数值
for bar, val in zip(bars, plot_df["perm_importance_mean"]):
    x = bar.get_width()
    plt.text(x + 0.001, bar.get_y() + bar.get_height() / 2,
             f"{val:.4f}", va="center", ha="left", fontsize=8.5)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "permutation_importance.png"), dpi=300)
plt.close()

print("\nPlots saved:")
print(f"  - {os.path.join(OUTPUT_DIR, 'roc_curve.png')}")
print(f"  - {os.path.join(OUTPUT_DIR, 'permutation_importance.png')}")
print(f"  - {os.path.join(OUTPUT_DIR, 'confusion_matrix.png')}")

# ============================================================
# 12. 保存
# ============================================================
pd.DataFrame(cm,
             index=["True_Low(0)", "True_High(1)"],
             columns=["Pred_Low(0)", "Pred_High(1)"]
).to_csv(os.path.join(OUTPUT_DIR, "confusion_matrix.csv"), encoding="utf-8-sig")

with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w", encoding="utf-8") as f:
    f.write("Data: 2021-2025 merged records, grouped split by player\n")
    f.write("Labels: 1 = High Overall Performance, 0 = Low Overall Performance\n")
    f.write(f"N = {len(X)} records, {groups.nunique()} unique players\n")
    f.write(f"High {int((y==1).sum())}, Low {int((y==0).sum())}\n")
    f.write(f"Train {len(X_train)} / Test {len(X_test)}\n")
    f.write(f"Train/Test player overlap: {len(overlap)}\n\n")
    f.write(f"Test Accuracy: {acc:.4f}\n")
    f.write(f"Test ROC-AUC: {auc:.4f}\n")
    f.write(f"Train Accuracy: {train_acc:.4f}\n")
    f.write(f"Gap: {train_acc - acc:.4f}\n\n")
    f.write("Confusion Matrix:\n"); f.write(str(cm) + "\n\n")
    f.write("Classification Report:\n"); f.write(report + "\n\n")
    f.write(f"{CV_FOLDS}-fold StratifiedGroupKFold:\n")
    for metric in ["accuracy", "roc_auc", "f1"]:
        scores = cv_results[f"test_{metric}"]
        f.write(f"  {metric}: {scores.mean():.4f} +/- {scores.std():.4f}\n")

perm_df.to_csv(os.path.join(OUTPUT_DIR, "permutation_importance.csv"),
               index=False, encoding="utf-8-sig")

print("\n" + "=" * 60)
print(f"Results saved to: {os.path.abspath(OUTPUT_DIR)}")
print("=" * 60)