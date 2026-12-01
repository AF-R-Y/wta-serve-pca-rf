# Methods and reproduction notes

This document records every computational choice needed to reproduce the reported results and, for each step, the script that implements it, its inputs, its outputs, and where it appears in the manuscript. PCA is performed in SPSS; all remaining steps are implemented in Python.

## 0. Repository layout

wta-serve/
├── 1Dataprocess/
│ ├── 1rawdataprocess/ # raw event statistics + player-season technical summary
│ │ ├── total.py # aggregate total serves / ACES / DF / matches from raw WTA CSV
│ │ └── pipei.py # merge the player-season summary with the aggregated table by name
│ └── 2mergedata/
│ └── merge.py # concatenate yearly *-ALL.xlsx into merged_all_years.xlsx
├── 3Weight-cluster/
│ ├── weight/ # main pipeline: standardise + β-weighted K-Means (Higher/Lower)
│ │ └── 21-25code.py
│ ├── unweight/ # sensitivity arm: standardise + equal weights (ordinary K-Means)
│ │ └── 21-25noweightkmenas.py
│ └── Standardization/ # sensitivity arm: no standardisation, raw FAC scores
│ └── 21-25standardzation-compare.py
└── 4Random-Forest/
└── code/
└── 21-25randomforest.py # random forest with cluster-derived labels + permutation importance

## 1. Data aggregation (`1Dataprocess/1rawdataprocess/total.py`)

* **Input**: official WTA season CSV (`wta_matches_YYYY.csv`, one file per season).
* **Processing**: extract winner / loser `*_svpt`, `*_df` (and `*_ace` when present), concatenate vertically and rename to common columns; drop rows with missing name or missing base metrics; cast serves / double faults / aces to integers; group by player name to obtain `Total serves / Total ACES / Total double faults`, and count `Total matches`.
* **Output**: new sheet `运动员总发球数统计（胜败合并）` inside `2021-322.xlsx`; cleaned per-match data saved as `wta_matches_2021_cleaned.xlsx`.
* If the source CSV lacks `w_ace / l_ace`, the ACES step is skipped with a warning.

## 2. Player-season technical summary ↔ aggregated table (`1Dataprocess/1rawdataprocess/pipei.py`)

* **Input**: `Sheet1` of `2021-322.xlsx` and the aggregation sheet produced in §1.
* **Name standardisation**: trim → map accented characters (Ś/ñ/á/é/í/ó/ú/ü/ä/ö/ç/Š/š/Ž/ž) to ASCII → lower-case → replace `- . _ /` with spaces → collapse whitespace → if the name has more than two tokens and the last token is longer than 2 characters, keep `first + last`, otherwise keep `first + second`.
* **Matching**: left join on the standardised name; duplicated names in the aggregated sheet are de-duplicated (first kept) to prevent row inflation; unmatched cells are filled with `"未匹配到数据"`.
* **Output**: new sheet `Sheet1_含总发球数_ACES数_双误数` inside `2021-322.xlsx`, retaining all original `Sheet1` columns and appending `Total serves / Total ACES / Total double faults`. Match rate is printed.
* The per-season `*-ALL.xlsx` workbooks consumed downstream are produced by this step.

## 3. Multi-season concatenation (`1Dataprocess/2mergedata/merge.py`)

* **Input**: every `*-ALL.xlsx` in the current directory (only `Sheet1` is read).
* **Processing**: unify column names (`COUNTY→COUNTRY`, `ALL→Total serves`, `ACE% / ACES% → ACES%`, `DF % → DF%`); drop fully-empty rows; derive `Year` from the filename and add a `Source file` column; recompute `ACES%` and `DF%` as `ACES / total serves` and `DF / total serves` when Excel formulas did not evaluate; sort by `Year, POS`.
* **Output**: `merged_all_years.xlsx` (columns: `Year / Source file / …original fields…`), used as input to the SPSS PCA step and, as `2125-ALL.xlsx`, to the clustering scripts.

## 4. Principal component analysis (SPSS, outside the Python code)

PCA is performed **in SPSS**; the Python side only reads the exported factor scores `21-25yearsPCA.xlsx` (`Year / PLAYER / FAC1_1 / FAC2_1 / FAC3_1`).

* The 13 technical/tactical indicators are z-scored and PCA is run on the correlation matrix, retaining components with eigenvalue > 1 and applying varimax rotation.
* Component interpretation (from the rotated component matrix):
  * **FAC1 high = strong service-point winning**
  * **FAC2 high = strong return-point winning**
  * **FAC3 high = high double-fault rate / low first-serve percentage (reverse stability indicator)**
* Explained-variance ratios `β = (0.369, 0.207, 0.117)` are copied from the SPSS output and used as clustering weights.

## 5. Main pipeline: standardise + β-weighted K-Means (`3Weight-cluster/weight/21-25code.py`)

* **Input**: `../data/21-25yearsPCA.xlsx` (SPSS FAC scores) and `../data/2125-ALL.xlsx` (raw indicators for the per-cluster mean comparison in §7).
* **Standardisation**: z-score FAC1_1 / FAC2_1 / FAC3_1 via `sklearn.StandardScaler`.
* **Weighted distance**: `d_ij = sqrt( Σ_k β_k (z_ik − z_jk)² )`, `β = (0.369, 0.207, 0.117)`.
* **Clustering**: `WeightedKMeans`, weighted Lloyd iterations; `n_init = 20` random restarts (seeds 42…61) per K; up to 300 iterations, stop when the largest centroid shift is below 1e-4; keep the solution with the smallest weighted WCSS.
* **Choosing K**: for K = 2…6 the script reports weighted WCSS, silhouette, Davies–Bouldin and Calinski–Harabasz. The final K = 2 is chosen by the highest silhouette coefficient; the DB/CH-recommended K values are also printed for transparency.
* **Higher/Lower labels (automatic, not tied to cluster IDs)**:
  * Decision score `scores = z̄1 + z̄2 − z̄3` (`z̄k` = the k-th component of each cluster's standardised centroid; `DECISION_RULE = 'composite'`).
  * The cluster with the higher score is renumbered **cluster 1 = Higher serve-scoring profile group**; the other becomes **cluster 0 = Lower serve-scoring profile group**.
  * Setting `DECISION_RULE` to `'FAC1'` or `'srv+rtn'` switches to a serve-only or serve+return rule.
* **Output directory**: `clustering_results/`
  * `K值评估汇总.csv` — weighted WCSS / silhouette / DB / CH / cluster sizes / best seed for K = 2…6
  * `player_year_cluster_3d.png` — 3-D scatter in the raw FAC space, legend shows labels
  * `各簇关键指标均值.xlsx`, `各簇关键指标差异.xlsx` — per-cluster means of the 13 indicators and their deviations from the global mean
  * `球员原始数据_簇1_<N>条.xlsx`, `球员原始数据_簇0_<N>条.xlsx` — per-cluster raw data splits
  * `球员原始数据_带簇标签_全部.xlsx` — merged raw data + `Cluster / Cluster_Label / Cluster_Desc / FAC scores`
  * `球员年份聚类标签_FAC得分.xlsx` — PCA-level cluster assignments
* **Cross-cluster check**: counts and examples of players whose records fall into different clusters across seasons.

## 6. Sensitivity arms

### 6.1 Equal-weight arm (`3Weight-cluster/unweight/21-25noweightkmeans.py`)

* Same records, seeds, restarts and K range as the main pipeline, but `USE_WEIGHTS = False` (weights = (1, 1, 1)), i.e. plain Euclidean K-Means on the standardised factor scores.
* Higher/Lower labelling follows the same `composite` rule with the same renumbering.
* Output structure is identical; the directory is the module-local `clustering_results/`.

### 6.2 Unstandardised arm (`3Weight-cluster/Standardization/21-25standardzation-compare.py`)

* **No standardisation**: raw FAC scores are clustered directly. `USE_WEIGHTS = True`, `β = (0.369, 0.207, 0.117)`.
* Because the raw dimensions have unequal variances, the distance is dominated by the high-variance dimension; the script header explicitly flags the result as a control only.
* For labelling, the raw-space centroids are first converted to z-space using the global mean/SD, then the same `composite` rule is applied — this keeps label semantics aligned with the main pipeline.
* **All output filenames carry the `_未标准化` suffix** (`K值评估汇总_未标准化.csv`, `player_year_cluster_3d_未标准化.png`, `球员原始数据_未标准化_簇0/1_*.xlsx`, etc.), so they coexist with the main-pipeline outputs in the same `clustering_results/`.

## 7. Random forest (`4Random-Forest/code/21-25randomforest.py`)

* **Input**: `球员原始数据_簇1_1100条.xlsx` (`label = 1`) and `球员原始数据_簇0_514条.xlsx` (`label = 0`) produced by the main pipeline.
* **Label-direction check**: a composite z-index built from ten positive indicators and `DF%` (negative) is compared between the two label groups; the labels are automatically flipped if the direction is inverted.
* **Features**: the 13 raw indicators (`ACES% / DF% / 1ST SRV % / 1ST SRV PTS % / 2ND SRV % / SRV PTS WON % / BP SVD % / SRV GM WON % / 1ST RTN PTS % / 2ND RTN PTS % / RTN GM WON % / BP CONV % / RTN PTS WON %`).
* **Split**: 70/30 `GroupShuffleSplit` grouped by standardised player name; the script asserts zero player overlap between train and test.
* **Model**: 500 trees, `max_depth=None`, `min_samples_split=2`, `class_weight="balanced"`, `random_state=42`.
* **Cross-validation**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`; per-fold player-overlap is asserted to be 0.
* **Importance**: `permutation_importance` on the held-out set (`scoring="roc_auc"`, `n_repeats=30`, `random_state=42`); `mean − std > 0` flags significant features.
* **Output directory**: `rf_results_2021_2025_merged/`
  * `roc_curve.png`, `confusion_matrix.png`, `permutation_importance.png`
  * `confusion_matrix.csv`, `classification_report.txt`, `permutation_importance.csv`
* **Note**: labels and features are derived from the same 13 indicators (via PCA), so the classification metrics quantify **internal consistency** of the partition; the substantive result is the permutation-importance ranking.

## 8. Software and sources of randomness

| Component | Version                              |
| --------- | ------------------------------------ |
| Python    | 3.x (≥ 3.8)                          |
| SPSS      | used for PCA; exports the FAC scores |

Random seeds: `RANDOM_STATE = 42` (global), K-Means restarts 42…61, random forest training / splitting / cross-validation / permutation importance all seeded at 42.

