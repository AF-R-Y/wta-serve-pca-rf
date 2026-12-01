# -*- coding: utf-8 -*-
"""
球员-年份级别聚类（加入详细分析报告 + Higher/Lower 自定义标签版）
+ 所有结果统一输出到 ./clustering_results/ 目录

在原稿基础上增加：
  1) 自动 higher/lower 标签（不固定簇号，根据规则自动判定强弱）
  2) 强簇统一编号为 1，弱簇统一编号为 0
  3) 标签统一使用 Higher/Lower serve-scoring profile group
  4) 其余分析：FAC 统计、分簇均值、距离统计、质量总结、拆文件等保持一致
  5) 所有导出文件统一保存到 OUTPUT_DIR
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (silhouette_score, pairwise_distances,
                             davies_bouldin_score, calinski_harabasz_score)
from sklearn.preprocessing import StandardScaler
from mpl_toolkits.mplot3d import Axes3D
from collections import Counter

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

beta = np.array([0.369, 0.207, 0.117])   # 解释方差比例权重

RANDOM_STATE = 42
N_INIT = 20
MAX_K = 6

# 主成分含义
# FAC1 高 = 发球得分能力强
# FAC2 高 = 接发球得分能力强
# FAC3 高 = 双误率高 / 一发成功率低（稳定性反向指标）
PC_NAMES = ['发球得分能力', '接发球得分能力', '发球稳定性(反向:高=差)']

CLUSTER_LABEL_MAP = {}   # 手动覆盖用（本版本保持为空，靠 4.1b 自动判定）

KEY_METRICS = [
    'SRV PTS WON %', 'SRV GM WON %', '1ST SRV PTS %', '2ND SRV %',
    'BP SVD %', 'ACES%', 'RTN PTS WON %', 'RTN GM WON %',
    '1ST RTN PTS %', '2ND RTN PTS %', 'BP CONV %', 'DF%', '1ST SRV %'
]

# ===== 4.1b 自定义 higher/lower 标签（不固定簇号，自动判定）=====
USE_CUSTOM_LABELS = True
HIGHER_LABEL = 'Higher serve-scoring profile group'
LOWER_LABEL  = 'Lower serve-scoring profile group'
# 判定"更高"的规则（避免发球标签过强）：
#   'FAC1'      -> 只看发球得分能力（最贴字面，但发球主导）
#   'srv+rtn'   -> 发球 + 接发 综合
#   'composite' -> 发球 + 接发 - 稳定性风险（推荐，综合）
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
print(f"\n维度权重 β = {beta}")
print(f"主成分含义: FAC1={PC_NAMES[0]}, FAC2={PC_NAMES[1]}, FAC3={PC_NAMES[2]}")

# ============================================================
# 2. 加权 K-Means（含 n_init 多次重启）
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
                  f"迭代={self.n_iter_} 次, 加权WCSS={self.inertia_:.4f}")
        return self


def weighted_distance_matrix(X, w):
    Xw = X * np.sqrt(w)
    D = pairwise_distances(Xw, metric='euclidean')
    np.fill_diagonal(D, 0.0)
    return D


def cluster_indices(X, labels, w):
    Xw = X * np.sqrt(w)
    n_labels = len(np.unique(labels))
    if n_labels <= 1:
        return -1.0, np.nan, np.nan
    D = weighted_distance_matrix(X, w)
    sil = silhouette_score(D, labels, metric='precomputed')
    db = davies_bouldin_score(Xw, labels)
    ch = calinski_harabasz_score(Xw, labels)
    return sil, db, ch


# ============================================================
# 3. 寻找最佳 K
# ============================================================
def evaluate_clusters(X, weights, max_k=6):
    rows = []
    print("\n" + "=" * 78)
    print(f"逐个 K 评估（K=2..{max_k}，标准化得分 + β 加权，n_init={N_INIT}）")
    print("=" * 78)
    for k in range(2, max_k + 1):
        km = WeightedKMeans(n_clusters=k, weights=weights,
                            n_init=N_INIT, random_state=RANDOM_STATE)
        km.fit(X)
        sil, db, ch = cluster_indices(X, km.labels_, weights)
        sizes = np.bincount(km.labels_, minlength=k).tolist()

        rows.append({
            'K': k,
            '加权WCSS': round(km.inertia_, 3),
            '轮廓系数↑': round(sil, 4),
            'Davies-Bouldin↓': round(db, 4),
            'Calinski-Harabasz↑': round(ch, 2),
            '簇规模': '/'.join(map(str, sizes)),
            '最佳种子': km.best_seed_,
        })
        print(f"  K={k}: WCSS={km.inertia_:.3f}, 轮廓={sil:.4f}, "
              f"DB={db:.4f}, CH={ch:.2f}, 簇规模={sizes}")

    return pd.DataFrame(rows)


k_table = evaluate_clusters(X, beta, max_k=MAX_K)

print("\n" + "=" * 78)
print("K 值评估汇总表")
print("=" * 78)
print(k_table.to_string(index=False))

# ★ 修改：保存到 OUTPUT_DIR
k_path = os.path.join(OUTPUT_DIR, 'K值评估汇总.csv')
k_table.to_csv(k_path, index=False, encoding='utf-8-sig')
print(f"\n已保存: {k_path}")

k_sil = int(k_table.loc[k_table['轮廓系数↑'].idxmax(), 'K'])
k_db = int(k_table.loc[k_table['Davies-Bouldin↓'].idxmin(), 'K'])
k_ch = int(k_table.loc[k_table['Calinski-Harabasz↑'].idxmax(), 'K'])

print("\n各指标推荐 K：")
print(f"  轮廓系数最大 -> K={k_sil}（值={k_table.loc[k_table['K']==k_sil,'轮廓系数↑'].values[0]}）")
print(f"  DB 最小      -> K={k_db}（值={k_table.loc[k_table['K']==k_db,'Davies-Bouldin↓'].values[0]}）")
print(f"  CH 最大      -> K={k_ch}（值={k_table.loc[k_table['K']==k_ch,'Calinski-Harabasz↑'].values[0]}）")

optimal_k = k_sil
print(f"\n最终采用 K = {optimal_k}（按轮廓系数）")

# ============================================================
# 4. 最终聚类 + 标签
# ============================================================
print("\n" + "=" * 78)
print(f"执行最终聚类，K={optimal_k}（标准化得分 + β 加权）")
print("=" * 78)
final_km = WeightedKMeans(n_clusters=optimal_k, weights=beta,
                          n_init=N_INIT, random_state=RANDOM_STATE, verbose=True)
final_km.fit(X)

df['Cluster'] = final_km.labels_

# ---- 4.1 生成描述性标签（基于标准化质心方向）----
centroids_std = final_km.centroids
centroids_raw = scaler.inverse_transform(centroids_std)


def describe_cluster(c):
    parts = []
    if c[0] >= 0.5:
        parts.append('发球强')
    elif c[0] <= -0.5:
        parts.append('发球弱')
    else:
        parts.append('发球中')
    if c[1] >= 0.5:
        parts.append('接发强')
    elif c[1] <= -0.5:
        parts.append('接发弱')
    else:
        parts.append('接发中')
    if c[2] >= 0.5:
        parts.append('稳定性差')
    elif c[2] <= -0.5:
        parts.append('稳定性好')
    else:
        parts.append('稳定性中')
    return '｜'.join(parts)


def concise_label(c):
    srv = '强' if c[0] >= 0.5 else ('弱' if c[0] <= -0.5 else '中')
    rtn = '强' if c[1] >= 0.5 else ('弱' if c[1] <= -0.5 else '中')

    if srv != '中' and rtn == '中':
        base = f'发球{srv}势型'
    elif rtn != '中' and srv == '中':
        base = f'接发球{srv}势型'
    elif srv != '中' and rtn != '中':
        if srv == rtn == '强':
            base = '全面进攻型'
        elif srv == rtn == '弱':
            base = '全面防守型'
        else:
            base = f'发球{srv}·接发{rtn}型'
    else:
        base = '均衡型'

    if c[2] >= 0.5:
        base += '（高风险）'
    elif c[2] <= -0.5:
        base += '（稳定）'
    return base


descriptive_labels = {j: describe_cluster(centroids_std[j]) for j in range(optimal_k)}
concise_labels = {j: concise_label(centroids_std[j]) for j in range(optimal_k)}

cnt = Counter(concise_labels.values())
seen = Counter()
auto_labels = {}
for j in range(optimal_k):
    base = concise_labels[j]
    seen[base] += 1
    auto_labels[j] = f'{base}#{seen[base]}' if cnt[base] > 1 else base

cluster_label = {}
for j in range(optimal_k):
    if j in CLUSTER_LABEL_MAP:
        cluster_label[j] = CLUSTER_LABEL_MAP[j]
    else:
        cluster_label[j] = auto_labels[j]

# ============================================================
# 4.1b 自定义 higher / lower 标签
#   - 自动判定哪个簇"更强"
#   - 强簇 -> 新编号 1；弱簇 -> 新编号 0
# ============================================================
if USE_CUSTOM_LABELS and optimal_k == 2:
    if DECISION_RULE == 'FAC1':
        scores = centroids_std[:, 0]
    elif DECISION_RULE == 'srv+rtn':
        scores = centroids_std[:, 0] + centroids_std[:, 1]
    else:  # 'composite'
        scores = centroids_std[:, 0] + centroids_std[:, 1] - centroids_std[:, 2]

    higher_old = int(np.argmax(scores))
    lower_old  = int(np.argmin(scores))
    renumber   = {higher_old: 1, lower_old: 0}

    # 重写 df['Cluster'] 与 final_km.labels_
    df['Cluster'] = df['Cluster'].map(renumber)
    final_km.labels_ = np.array([renumber[l] for l in final_km.labels_])

    # 重排质心
    new_cent = np.zeros_like(final_km.centroids)
    for old, new in renumber.items():
        new_cent[new] = final_km.centroids[old]
    final_km.centroids = new_cent
    centroids_std = final_km.centroids
    centroids_raw = scaler.inverse_transform(centroids_std)

    # 覆盖标签字典
    descriptive_labels = {
        1: f"Higher serve-scoring profile group（{describe_cluster(centroids_std[1])}）",
        0: f"Lower serve-scoring profile group（{describe_cluster(centroids_std[0])}）",
    }
    cluster_label = {1: HIGHER_LABEL, 0: LOWER_LABEL}

    print("\n[标签] 判定规则 =", DECISION_RULE)
    print(f"  簇1：{HIGHER_LABEL}")
    print(f"  簇0：{LOWER_LABEL}")
    print(f"  综合强弱分：{np.round(scores, 3)}")
    print("\n[标签映射]：")
    for j in sorted(cluster_label.keys()):
        print(f"  簇{j}: 标签='{cluster_label[j]}'，"
              f"标准化质心={np.round(centroids_std[j], 3)}，"
              f"原始FAC质心={np.round(centroids_raw[j], 3)}")

# 写回
df['Cluster_Label'] = df['Cluster'].map(cluster_label)
df['Cluster_Desc']  = df['Cluster'].map(descriptive_labels)

# ---- 4.2 各簇 FAC 统计与优势特征分析 ----
print("\n" + "=" * 78)
print("4. 聚类结果详细分析（基于 FAC 得分）")
print("=" * 78)

fac_cols = ['FAC1_1', 'FAC2_1', 'FAC3_1']
fac_stats = df.groupby('Cluster')[fac_cols].agg(['mean', 'std']).round(3)
fac_stats.columns = ['F1均值', 'F1标准差', 'F2均值', 'F2标准差', 'F3均值', 'F3标准差']
fac_stats['记录数'] = df.groupby('Cluster').size()
fac_stats['唯一球员数'] = df.groupby('Cluster')['PLAYER'].nunique()
fac_stats['标签'] = [cluster_label[j] for j in fac_stats.index]
print(fac_stats.to_string())

print("\n各簇优势特征分析：")
for j in range(optimal_k):
    sub = df[df['Cluster'] == j]
    f1, f2, f3 = sub[fac_cols].mean().values
    strengths = []
    if f1 >= 0.5:
        strengths.append("发球得分能力强")
    elif f1 <= -0.5:
        strengths.append("发球得分能力弱")
    if f2 >= 0.5:
        strengths.append("接发球得分能力强")
    elif f2 <= -0.5:
        strengths.append("接发球得分能力弱")
    if f3 >= 0.5:
        strengths.append("发球稳定性差（双误/一发风险高）")
    elif f3 <= -0.5:
        strengths.append("发球稳定性好")
    if not strengths:
        strengths.append("三项能力相对均衡")

    print(f"\n  簇{j}（{cluster_label[j]}）:")
    print(f"    记录数={len(sub)}，唯一球员数={sub['PLAYER'].nunique()}")
    print(f"    FAC1(发球)={f1:.3f} ± {sub['FAC1_1'].std():.3f}")
    print(f"    FAC2(接发)={f2:.3f} ± {sub['FAC2_1'].std():.3f}")
    print(f"    FAC3(稳定性,高=差)={f3:.3f} ± {sub['FAC3_1'].std():.3f}")
    print(f"    优势特征: {', '.join(strengths)}")

# ============================================================
# 5. 3D 可视化（用原始 FAC 列作图，图例带标签）
# ============================================================
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7',
          '#DDA0DD', '#F0E68C', '#87CEEB']

for i in range(optimal_k):
    sub = df[df['Cluster'] == i]
    ax.scatter(sub['FAC1_1'], sub['FAC2_1'], sub['FAC3_1'],
               c=colors[i % len(colors)], s=25, alpha=0.7,
               label=f"簇{i}：{cluster_label[i]}")

ax.scatter(centroids_raw[:, 0], centroids_raw[:, 1], centroids_raw[:, 2],
           marker='X', s=300, c='black', label='质心')

ax.set_xlabel('FAC1_1（发球得分能力）')
ax.set_ylabel('FAC2_1（接发球得分能力）')
ax.set_zlabel('FAC3_1（稳定性，高=差）')
ax.set_title(f'球员-年份级别聚类（K={optimal_k}，标准化后 β 加权）')
ax.legend(loc='best', fontsize=8)
plt.tight_layout()

# ★ 修改：保存到 OUTPUT_DIR
png_path = os.path.join(OUTPUT_DIR, 'player_year_cluster_3d.png')
plt.savefig(png_path, dpi=200)
print(f"\n已保存图: {png_path}")
plt.show()

# ============================================================
# 6. 与原始数据合并（键 = 年份 + PLAYER）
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
    df[key_cols + ['Cluster', 'Cluster_Label', 'Cluster_Desc',
                   'FAC1_1', 'FAC2_1', 'FAC3_1']],
    on=key_cols,
    how='inner'
)

print(f"\n合并后记录数: {len(merged)}")
print(f"未匹配到簇标签的原始记录数: {len(raw) - len(merged)}")

if len(raw) - len(merged) > 0:
    unmatched = raw.merge(df[key_cols], on=key_cols, how='left', indicator=True)
    unmatched = unmatched[unmatched['_merge'] == 'left_only']
    print("未匹配示例（前 10 条）:")
    print(unmatched[['年份', 'PLAYER']].head(10).to_string(index=False))

# ============================================================
# 7. 原始关键指标的分簇均值分析
# ============================================================
print("\n" + "=" * 78)
print("7. 原始关键指标分簇均值分析")
print("=" * 78)

available_metrics = [c for c in KEY_METRICS if c in merged.columns]
if not available_metrics:
    print("原始数据中未找到预设关键指标列，跳过该分析。")
else:
    print(f"参与分析的关键指标（{len(available_metrics)} 个）:")
    print(available_metrics)

    metric_mean = merged.groupby('Cluster')[available_metrics].mean().round(3)
    metric_mean.index = [f"簇{i}（{cluster_label.get(i, '')}）" for i in metric_mean.index]

    overall_mean = merged[available_metrics].mean().round(3)
    metric_diff = (metric_mean - overall_mean).round(3)

    print("\n各簇关键指标均值：")
    print(metric_mean.to_string())
    print("\n各簇关键指标相对全体均值的差异（正=更高，负=更低）：")
    print(metric_diff.to_string())

    print("\n各簇最突出的指标（|差异| 最大的前 5 个）：")
    for idx in metric_diff.index:
        row = metric_diff.loc[idx]
        top = row.abs().sort_values(ascending=False).head(5)
        print(f"\n  {idx}:")
        for m in top.index:
            v = row[m]
            flag = '↑' if v > 0 else '↓'
            print(f"    {m}: {v:+.3f} {flag}")

    # ★ 修改：保存到 OUTPUT_DIR
    mean_path = os.path.join(OUTPUT_DIR, '各簇关键指标均值.xlsx')
    diff_path = os.path.join(OUTPUT_DIR, '各簇关键指标差异.xlsx')
    metric_mean.to_excel(mean_path)
    metric_diff.to_excel(diff_path)
    print(f"\n已保存: {mean_path}")
    print(f"已保存: {diff_path}")

# ============================================================
# 8. 按簇拆分输出（文件名带标签）
# ============================================================
print("\n" + "=" * 78)
print("按簇拆分原始数据")
print("=" * 78)

for c in range(optimal_k):
    sub = merged[merged['Cluster'] == c].copy()
    drop_cols = [col for col in ['年份_str', 'PLAYER_str', 'Cluster',
                                 'Cluster_Label', 'Cluster_Desc',
                                 'FAC1_1', 'FAC2_1', 'FAC3_1'] if col in sub.columns]
    sub_out = sub.drop(columns=drop_cols).reset_index(drop=True)

    label_safe = str(cluster_label[c]).replace('/', '_').replace('（', '(').replace('）', ')')
    out_name = f'球员原始数据_簇{c}_{len(sub_out)}条.xlsx'

    # ★ 修改：保存到 OUTPUT_DIR
    out_path = os.path.join(OUTPUT_DIR, out_name)
    sub_out.to_excel(out_path, index=False)

    n_players = sub_out['PLAYER'].nunique()
    print(f"簇{c}（{cluster_label[c]}）: {len(sub_out)} 条记录，"
          f"{n_players} 个唯一球员 -> {out_path}")

# ============================================================
# 9. 跨簇校验
# ============================================================
print("\n" + "=" * 78)
print("跨簇校验")
print("=" * 78)

cross = merged.groupby('PLAYER_str')['Cluster'].nunique()
n_cross = (cross > 1).sum()
print(f"跨簇球员数（同一球员不同年份分属不同簇）: {n_cross}")

if n_cross > 0:
    examples = cross[cross > 1].index[:8].tolist()
    print("\n示例球员（年份 -> 簇）：")
    for p in examples:
        rows = merged[merged['PLAYER_str'] == p][['年份', 'PLAYER', 'Cluster', 'Cluster_Label']]
        rows = rows.sort_values('年份')
        print(rows.to_string(index=False))
        print()

# ============================================================
# 10. 保存带簇标签的完整合并表
# ============================================================
merged_out = merged.drop(columns=[c for c in ['年份_str', 'PLAYER_str'] if c in merged.columns])

# ★ 修改：保存到 OUTPUT_DIR
merged_path = os.path.join(OUTPUT_DIR, '球员原始数据_带簇标签_全部.xlsx')
merged_out.to_excel(merged_path, index=False)
print(f"已保存带簇标签的完整合并表: {merged_path}")

df_out = df.drop(columns=[c for c in ['年份_str', 'PLAYER_str'] if c in df.columns])
fac_path = os.path.join(OUTPUT_DIR, '球员年份聚类标签_FAC得分.xlsx')
df_out.to_excel(fac_path, index=False)
print(f"已保存球员-年份聚类标签表: {fac_path}")

# ============================================================
# 11. 最终聚类质量总结 + 距离统计 + 簇分布
# ============================================================
sil_final, db_final, ch_final = cluster_indices(X, final_km.labels_, beta)

print("\n" + "=" * 78)
print(f"最终聚类质量总结（K={optimal_k}，标准化得分 + β 加权）")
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

D = weighted_distance_matrix(X, beta)
iu = np.triu_indices_from(D, k=1)
dists = D[iu]
print("\n加权欧氏距离统计（样本对）：")
print(f"  均值: {np.mean(dists):.3f}")
print(f"  标准差: {np.std(dists):.3f}")
print(f"  最小值: {np.min(dists):.3f}")
print(f"  最大值: {np.max(dists):.3f}")

print("\n簇规模分布：")
total = len(df)
for c in range(optimal_k):
    n = (df['Cluster'] == c).sum()
    print(f"  簇{c}（{cluster_label[c]}）: {n} 条 ({n / total * 100:.1f}%)，"
          f"唯一球员 {df[df['Cluster'] == c]['PLAYER'].nunique()} 人")

print("\n" + "=" * 60)
print("聚类分析总结报告")
print("=" * 60)
print(f"最佳聚类数量: K={optimal_k}")
print(f"轮廓系数: {sil_final:.3f}")
print(f"Davies-Bouldin: {db_final:.3f}")
print(f"Calinski-Harabasz: {ch_final:.2f}")
print(f"加权WCSS: {final_km.inertia_:.3f}")
print("\n各主成分解释的方差比例（权重）：")
print(f"  FAC1({PC_NAMES[0]}): {beta[0]:.1%}")
print(f"  FAC2({PC_NAMES[1]}): {beta[1]:.1%}")
print(f"  FAC3({PC_NAMES[2]}): {beta[2]:.1%}")
print("\n簇标签与规模：")
for c in range(optimal_k):
    n = (df['Cluster'] == c).sum()
    print(f"  簇{c}: {cluster_label[c]}  |  {n} 条记录，"
          f"{df[df['Cluster'] == c]['PLAYER'].nunique()} 名球员")
print("\n" + "=" * 60)
print(f"聚类分析完成，所有结果已保存到: {os.path.abspath(OUTPUT_DIR)}")
print("=" * 60)