# -*- coding: utf-8 -*-
"""
球员-年份级别聚类（标准化得分，可选是否按 β 加权）
+ Higher/Lower 自动标签（不固定簇号，强簇=1，弱簇=0）
+ 所有输出文件统一保存到 ./clustering_results/ 目录

开关：
  USE_WEIGHTS = True  -> 标准化 + β 加权
  USE_WEIGHTS = False -> 标准化 + 等权（= 普通 K-Means，欧氏距离）

  USE_CUSTOM_LABELS = True -> K=2 时自动判定 higher/lower 并重编号
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (silhouette_score, pairwise_distances,
                             davies_bouldin_score, calinski_harabasz_score)
from sklearn.preprocessing import StandardScaler
from mpl_toolkits.mplot3d import Axes3D

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 0. 配置
# ============================================================
PCA_FILE = '../data/21-25yearsPCA.xlsx'
RAW_FILE = '../data/2125-ALL.xlsx'

# ---- 结果输出目录（当前目录下新建，已存在则复用）----
OUTPUT_DIR = 'clustering_results'
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"结果输出目录: {os.path.abspath(OUTPUT_DIR)}")

# ---- 是否加权 ----
USE_WEIGHTS = False
# BETA = np.array([0.369, 0.207, 0.117])          # 旧版
BETA = np.array([0.307, 0.261, 0.125])            # 解释方差比例权重

weights = BETA if USE_WEIGHTS else np.ones(3)
print(f"USE_WEIGHTS = {USE_WEIGHTS}，实际权重 = {weights}")

RANDOM_STATE = 42
N_INIT = 20
MAX_K = 6

# =====  标签 =====
USE_CUSTOM_LABELS = True
HIGHER_LABEL = 'Higher serve-scoring profile group'
LOWER_LABEL  = 'Lower serve-scoring profile group'
# 判定规则（避免发球标签过强）：
#   'FAC1'      -> 只看发球得分能力
#   'srv+rtn'   -> 发球 + 接发
#   'composite' -> 发球 + 接发 - 稳定性风险（推荐）
DECISION_RULE = 'composite'

# ============================================================
# 1. 读取球员-年份级别 PCA 得分
# ============================================================
df = pd.read_excel(PCA_FILE)
print("PCA 文件记录数:", len(df))
print("列名:", df.columns.tolist())

for c in ['年份', 'PLAYER', 'FAC1_1', 'FAC2_1', 'FAC3_1']:
    if c not in df.columns:
        raise ValueError(f"PCA 文件缺少列: {c}")

df = df.dropna(subset=['FAC1_1', 'FAC2_1', 'FAC3_1']).reset_index(drop=True)
print(f"去掉缺失后记录数: {len(df)}")
print(f"唯一球员数: {df['PLAYER'].nunique()}")
print(f"年份分布:\n{df['年份'].value_counts().sort_index()}")

X_raw = df[['FAC1_1', 'FAC2_1', 'FAC3_1']].values
print("\n原始 PC 得分各列方差:", X_raw.var(axis=0).round(4))

scaler = StandardScaler()
X = scaler.fit_transform(X_raw)
print("标准化后各列方差:", X.var(axis=0).round(4))
print(f"距离公式: d_ij = sqrt( sum_k w_k * (z_ik - z_jk)^2 )，w = {weights}")

# ============================================================
# 2. 加权 K-Means
# ============================================================
class WeightedKMeans:
    def __init__(self, n_clusters=2, weights=None, max_iter=300, tol=1e-4,
                 n_init=20, random_state=42, verbose=False):
        self.n_clusters = n_clusters
        self.weights = np.ones(3) if weights is None else np.asarray(weights, dtype=float)
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.random_state = random_state
        self.verbose = verbose

    def _assign(self, X, centroids):
        n = X.shape[0]
        D = np.zeros((n, self.n_clusters))
        for j in range(self.n_clusters):
            diff = X - centroids[j]
            D[:, j] = np.sqrt(np.sum(self.weights * diff ** 2, axis=1))
        return D

    def _fit_once(self, X, seed):
        np.random.seed(seed)
        n_samples = X.shape[0]
        init_idx = np.random.choice(n_samples, self.n_clusters, replace=False)
        centroids = X[init_idx].copy()

        it = 0
        for it in range(self.max_iter):
            D = self._assign(X, centroids)
            labels = np.argmin(D, axis=1)

            new_centroids = np.zeros_like(centroids)
            for j in range(self.n_clusters):
                pts = X[labels == j]
                new_centroids[j] = pts.mean(axis=0) if len(pts) > 0 else centroids[j]

            shift = max(
                np.sqrt(np.sum(self.weights * (new_centroids[j] - centroids[j]) ** 2))
                for j in range(self.n_clusters)
            )
            centroids = new_centroids
            if shift < self.tol:
                break

        D = self._assign(X, centroids)
        labels = np.argmin(D, axis=1)
        inertia = float(np.sum(np.min(D, axis=1) ** 2))
        return labels, centroids, inertia, it + 1

    def fit(self, X):
        best = None
        best_seed = self.random_state
        for k in range(self.n_init):
            seed = self.random_state + k
            labels, centroids, inertia, n_iter = self._fit_once(X, seed)
            if best is None or inertia < best[2]:
                best = (labels, centroids, inertia, n_iter)
                best_seed = seed
        self.labels_, self.centroids, self.inertia_, self.n_iter_ = best
        self.best_seed_ = best_seed
        if self.verbose:
            print(f"  n_init={self.n_init}, 最佳种子={best_seed}, "
                  f"迭代={self.n_iter_} 次, WCSS={self.inertia_:.4f}")
        return self


def distance_matrix(X, w):
    Xw = X * np.sqrt(w)
    D = pairwise_distances(Xw, metric='euclidean')
    np.fill_diagonal(D, 0.0)
    return D


def cluster_indices(X, labels, w):
    Xw = X * np.sqrt(w)
    if len(np.unique(labels)) <= 1:
        return -1.0, np.nan, np.nan
    D = distance_matrix(X, w)
    sil = silhouette_score(D, labels, metric='precomputed')
    db = davies_bouldin_score(Xw, labels)
    ch = calinski_harabasz_score(Xw, labels)
    return sil, db, ch


# ============================================================
# 3. 寻找最佳 K
# ============================================================
def evaluate_clusters(X, w, max_k=6):
    rows = []
    tag = "标准化+β加权" if USE_WEIGHTS else "标准化+等权(普通K-Means)"
    print("\n" + "=" * 78)
    print(f"逐个 K 评估（K=2..{max_k}，{tag}，n_init={N_INIT}）")
    print("=" * 78)
    for k in range(2, max_k + 1):
        km = WeightedKMeans(n_clusters=k, weights=w,
                            n_init=N_INIT, random_state=RANDOM_STATE)
        km.fit(X)
        sil, db, ch = cluster_indices(X, km.labels_, w)
        sizes = np.bincount(km.labels_, minlength=k).tolist()
        rows.append({
            'K': k,
            'WCSS': round(km.inertia_, 3),
            '轮廓系数↑': round(sil, 4),
            'Davies-Bouldin↓': round(db, 4),
            'Calinski-Harabasz↑': round(ch, 2),
            '簇规模': '/'.join(map(str, sizes)),
            '最佳种子': km.best_seed_,
        })
        print(f"  K={k}: WCSS={km.inertia_:.3f}, 轮廓={sil:.4f}, "
              f"DB={db:.4f}, CH={ch:.2f}, 簇规模={sizes}")
    return pd.DataFrame(rows)


k_table = evaluate_clusters(X, weights, max_k=MAX_K)

print("\n" + "=" * 78)
print("K 值评估汇总表")
print("=" * 78)
print(k_table.to_string(index=False))

# ★ 输出到 OUTPUT_DIR
k_path = os.path.join(OUTPUT_DIR, 'K值评估汇总.csv')
k_table.to_csv(k_path, index=False, encoding='utf-8-sig')
print(f"\n已保存: {k_path}")

k_sil = int(k_table.loc[k_table['轮廓系数↑'].idxmax(), 'K'])
k_db = int(k_table.loc[k_table['Davies-Bouldin↓'].idxmin(), 'K'])
k_ch = int(k_table.loc[k_table['Calinski-Harabasz↑'].idxmax(), 'K'])
print("\n各指标推荐 K：")
print(f"  轮廓系数最大 -> K={k_sil}")
print(f"  DB 最小      -> K={k_db}")
print(f"  CH 最大      -> K={k_ch}")

optimal_k = k_sil
print(f"\n最终采用 K = {optimal_k}（按轮廓系数）")

# ============================================================
# 4. 最终聚类
# ============================================================
print("\n" + "=" * 78)
print(f"执行最终聚类，K={optimal_k}")
print("=" * 78)
final_km = WeightedKMeans(n_clusters=optimal_k, weights=weights,
                          n_init=N_INIT, random_state=RANDOM_STATE, verbose=True)
final_km.fit(X)

df['Cluster'] = final_km.labels_
print("\n各簇记录数（重映射前）:")
print(df.groupby('Cluster').size())
print("\n各簇唯一球员数（重映射前）:")
print(df.groupby('Cluster')['PLAYER'].nunique())

# ============================================================
# 4b. 标签
# ============================================================
label_map = {c: f'簇{c}' for c in range(optimal_k)}

if USE_CUSTOM_LABELS and optimal_k == 2:
    centroids_std_before = final_km.centroids.copy()

    if DECISION_RULE == 'FAC1':
        scores = centroids_std_before[:, 0]
    elif DECISION_RULE == 'srv+rtn':
        scores = centroids_std_before[:, 0] + centroids_std_before[:, 1]
    else:  # 'composite'
        scores = (centroids_std_before[:, 0] + centroids_std_before[:, 1]
                  - centroids_std_before[:, 2])

    higher_old = int(np.argmax(scores))
    lower_old  = int(np.argmin(scores))
    renumber   = {higher_old: 1, lower_old: 0}

    df['Cluster'] = df['Cluster'].map(renumber)
    final_km.labels_ = np.array([renumber[l] for l in final_km.labels_])

    new_cent = np.zeros_like(final_km.centroids)
    for old, new in renumber.items():
        new_cent[new] = centroids_std_before[old]
    final_km.centroids = new_cent

    label_map = {1: HIGHER_LABEL, 0: LOWER_LABEL}

    print("\n[标签] 判定规则 =", DECISION_RULE)
    print(f"  簇1：{HIGHER_LABEL}")
    print(f"  簇0：{LOWER_LABEL}")
    print(f"  综合强弱分：{np.round(scores, 3)}")
    print(f"  映射后质心:\n{np.round(final_km.centroids, 3)}")
elif USE_CUSTOM_LABELS:
    print(f"\n[提示] optimal_k={optimal_k} != 2，跳过 Higher/Lower 重映射")

df['Cluster_Label'] = df['Cluster'].map(label_map)

print("\n各簇记录数:")
print(df.groupby('Cluster').size())
print("\n各簇唯一球员数:")
print(df.groupby('Cluster')['PLAYER'].nunique())
print("\n标签映射：")
for c in sorted(label_map.keys()):
    print(f"  簇{c} -> {label_map[c]}")

# ============================================================
# 5. 3D 可视化
# ============================================================
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7',
          '#DDA0DD', '#F0E68C', '#87CEEB']

for i in range(optimal_k):
    sub = df[df['Cluster'] == i]
    ax.scatter(sub['FAC1_1'], sub['FAC2_1'], sub['FAC3_1'],
               c=colors[i % len(colors)], s=25, alpha=0.7,
               label=f'簇{i}：{label_map[i]}')

centroids_raw = scaler.inverse_transform(final_km.centroids)
ax.scatter(centroids_raw[:, 0], centroids_raw[:, 1], centroids_raw[:, 2],
           marker='X', s=300, c='black', label='质心')
ax.set_xlabel('FAC1_1（发球得分能力）')
ax.set_ylabel('FAC2_1（接发球得分能力）')
ax.set_zlabel('FAC3_1（稳定性，高=差）')
mode = 'β 加权' if USE_WEIGHTS else '等权'
ax.set_title(f'球员-年份级别聚类（K={optimal_k}，标准化后 {mode}）')
ax.legend()
plt.tight_layout()

# ★ 输出到 OUTPUT_DIR
png_path = os.path.join(OUTPUT_DIR, 'player_year_cluster_3d.png')
plt.savefig(png_path, dpi=200)
print(f"\n已保存图: {png_path}")
plt.show()

# ============================================================
# 6. 与原始数据合并
# ============================================================
print("\n" + "=" * 78)
print("合并原始数据（键 = 年份 + PLAYER）")
print("=" * 78)

raw = pd.read_excel(RAW_FILE)
print("原始数据记录数:", len(raw))
print("原始数据列名:", raw.columns.tolist())

if 'PLAYER' not in raw.columns:
    raise ValueError("原始数据缺少 PLAYER 列")
if '年份' not in raw.columns:
    raise ValueError("原始数据缺少 年份 列")

df['年份_str'] = df['年份'].astype(str).str.strip()
df['PLAYER_str'] = df['PLAYER'].astype(str).str.strip()
raw['年份_str'] = raw['年份'].astype(str).str.strip()
raw['PLAYER_str'] = raw['PLAYER'].astype(str).str.strip()

key_cols = ['年份_str', 'PLAYER_str']

dup = df.duplicated(subset=key_cols, keep=False)
if dup.any():
    print(f"\n警告：PCA 文件中有 {dup.sum()} 条 年份+PLAYER 重复记录")
    print(df[dup][['年份', 'PLAYER']].head(10).to_string(index=False))

merged = raw.merge(
    df[key_cols + ['Cluster', 'Cluster_Label', 'FAC1_1', 'FAC2_1', 'FAC3_1']],
    on=key_cols, how='inner'
)

print(f"\n合并后记录数: {len(merged)}")
print(f"未匹配到簇标签的原始记录数: {len(raw) - len(merged)}")

if len(raw) - len(merged) > 0:
    unmatched = raw.merge(df[key_cols], on=key_cols, how='left', indicator=True)
    unmatched = unmatched[unmatched['_merge'] == 'left_only']
    print("未匹配示例（前 10 条）:")
    print(unmatched[['年份', 'PLAYER']].head(10).to_string(index=False))

# ============================================================
# 7. 按簇拆分输出（文件名带标签）
# ============================================================
print("\n" + "=" * 78)
print("按簇拆分原始数据")
print("=" * 78)

for c in range(optimal_k):
    sub = merged[merged['Cluster'] == c].copy()
    drop_cols = [col for col in ['年份_str', 'PLAYER_str', 'Cluster',
                                 'Cluster_Label', 'FAC1_1', 'FAC2_1', 'FAC3_1']
                 if col in sub.columns]
    sub_out = sub.drop(columns=drop_cols).reset_index(drop=True)

    label_safe = str(label_map[c]).replace('/', '_').replace('（', '(').replace('）', ')')
    out_name = f'球员原始数据_簇{c}_{len(sub_out)}条.xlsx'

    # ★ 输出到 OUTPUT_DIR
    out_path = os.path.join(OUTPUT_DIR, out_name)
    sub_out.to_excel(out_path, index=False)

    n_players = sub_out['PLAYER'].nunique()
    print(f"簇{c}（{label_map[c]}）: {len(sub_out)} 条记录，"
          f"{n_players} 个唯一球员 -> {out_path}")

# ============================================================
# 8. 跨簇校验
# ============================================================
print("\n" + "=" * 78)
print("跨簇校验")
print("=" * 78)

cross = merged.groupby('PLAYER_str')['Cluster'].nunique()
n_cross = (cross > 1).sum()
print(f"跨簇球员数（同一球员不同年份分属不同簇）: {n_cross}")

if n_cross > 0:
    examples = cross[cross > 1].index[:8].tolist()
    print("\n示例球员（年份 -> 簇 -> 标签）:")
    for p in examples:
        rows = merged[merged['PLAYER_str'] == p][
            ['年份', 'PLAYER', 'Cluster', 'Cluster_Label']
        ].sort_values('年份')
        print(rows.to_string(index=False))
        print()

# ============================================================
# 9. 保存带簇标签的完整合并表
# ============================================================
merged_out = merged.drop(columns=[c for c in ['年份_str', 'PLAYER_str'] if c in merged.columns])
merged_path = os.path.join(OUTPUT_DIR, '球员原始数据_带簇标签_全部.xlsx')
merged_out.to_excel(merged_path, index=False)
print(f"已保存带簇标签的完整合并表: {merged_path}")

df_out = df.drop(columns=[c for c in ['年份_str', 'PLAYER_str'] if c in df.columns])
fac_path = os.path.join(OUTPUT_DIR, '球员年份聚类标签_FAC得分.xlsx')
df_out.to_excel(fac_path, index=False)
print(f"已保存球员-年份聚类标签表: {fac_path}")

# ============================================================
# 10. 最终聚类质量总结
# ============================================================
sil_final, db_final, ch_final = cluster_indices(X, final_km.labels_, weights)

print("\n" + "=" * 78)
print(f"最终聚类质量总结（K={optimal_k}，{'β 加权' if USE_WEIGHTS else '等权'}）")
print("=" * 78)
print(f"轮廓系数           : {sil_final:.4f}（越大越好）")
print(f"Davies-Bouldin     : {db_final:.4f}（越小越好）")
print(f"Calinski-Harabasz  : {ch_final:.4f}（越大越好）")
if sil_final > 0.7:
    print("聚类质量: 优秀 (强结构)")
elif sil_final > 0.5:
    print("聚类质量: 良好 (合理结构)")
elif sil_final > 0.25:
    print("聚类质量: 一般 (弱结构)")
else:
    print("聚类质量: 较差 (无显著结构)")

print(f"\n总记录数: {len(merged)}")
for c in range(optimal_k):
    n = (merged['Cluster'] == c).sum()
    n_players = merged[merged['Cluster'] == c]['PLAYER'].nunique()
    print(f"  簇{c}（{label_map[c]}）: {n} 条 ({n / len(merged) * 100:.1f}%)，"
          f"{n_players} 名球员")

print("\n" + "=" * 60)
print(f"聚类分析完成，所有结果已保存到: {os.path.abspath(OUTPUT_DIR)}")
print("=" * 60)