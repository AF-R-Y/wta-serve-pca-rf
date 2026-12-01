# Data dictionary

## Files

| File | Rows | Content |
|---|---|---|
| `1Dataprocess/2mergedata/2021-ALL.xlsx` … `1Dataprocess/2mergedata/2025-ALL.xlsx` | 320 / 318 / 332 / 308 / 336 | One season per workbook, sheet 1, one row per player-season, as assembled from the public season statistics. |
| `1Dataprocess/2mergedata/merged_all_years.xlsx` | 1614 | Merged player-season table with harmonised headers (output of step 01). 603 distinct player names |
| `2PCA/21-25yearsPCA.xlsx` |1614|`  `season`, `source_file`, `POS`, `PLAYER` + the three factor scores (factor scores as exported from the original SPSS run).|
| `3Weight-cluster\weight\clustering_results/球员原始数据_簇0_514条.xlsx`<br>`3Weight-cluster\weight\clustering_results/球员原始数据_簇1_1100条.xlsx` | 1614 | Merged table + factor scores + `Cluster` / `Cluster_Label` (output of step 03). |

## Variables in `merged_all_years.xlsx`

| Column | Type | Definition |
|---|---|---|
| `season` | integer | Season (2021–2025). |
| `source_file` | text | Workbook the record came from. |
| `POS` | integer | Position of the player in the season statistics table (ordering of the published list, not a ranking). |
| `PLAYER` | text | Player name as published. |
| `COUNTRY` | text | Three-letter country code; missing for some records in the source tables (not used in any analysis). |
| `RANK` | integer | Season-end WTA singles ranking. **`9999` is the workbook's code for "not ranked"** (288 player-seasons); it is excluded from the ranking analysis and the ANCOVA in step 06. |
| `MATCHES` | integer | Singles matches played in the season. |
| `ACES` | integer | Aces in the season. |
| `DF` | integer | Double faults in the season. |
| `TOTAL_SERVES` | integer | Service points played in the season (the source column is labelled `总发球数` / `ALL`). |
| `ACES%` | proportion | `ACES / TOTAL_SERVES`. Taken from the source table where present, otherwise recomputed (the whole 2023 season). |
| `DF%` | proportion | `DF / TOTAL_SERVES`. Taken from the source table where present, otherwise recomputed (the whole 2023 season). |
| `1ST SRV %` | proportion | First serves in / service points played. |
| `1ST SRV PTS %` | proportion | Points won on the first serve / first serves in. |
| `2ND SRV %` | proportion | Points won on the second serve / second-serve points played. |
| `SRV PTS WON %` | proportion | Service points won / service points played. |
| `BP SVD %` | proportion | Break points saved / break points faced. |
| `SRV GM WON %` | proportion | Service games won / service games played. |
| `1ST RTN PTS %` | proportion | Points won on the opponent's first serve / first-serve returns. |
| `2ND RTN PTS %` | proportion | Points won on the opponent's second serve / second-serve returns. |
| `RTN GM WON %` | proportion | Return games won / return games played. |
| `BP CONV %` | proportion | Break points converted / break points held. |
| `RTN PTS WON %` | proportion | Return points won / return points played. |

All proportions are stored as fractions (0.6439 = 64.39 %). The 13 indicators
used in the analysis are `ACES%` … `RTN PTS WON %`, i.e. the thirteen
columns listed above from `ACES%` onward.

## Variables added by the pipeline

| Column | File | Definition |
|---|---|---|
| `FAC1_1` | `21-25yearsPCA.xlsx` | Score on the first retained component ("serving dominance"), mean 0, SD 1. |
| `FAC2_1` | same | Score on the second component ("return ability"), mean 0, SD 1. |
| `FAC3_1` | same | Score on the third component ("serving stability"), mean 0, SD 1; higher values = more double faults and a lower first-serve percentage. |
| `Cluster` | `球员原始数据_簇0_514条.xlsx`<br>`球员原始数据_簇1_1100条.xlsx` | 1 = Higher serve-scoring profile group (n = 1100), 0 = Lower serve-scoring profile group (n = 514). |
| `Cluster_Label` | same | Human-readable cluster name. |

## Missing data and exclusions

* The five distributed workbooks contain 1614 rows in total, all of which have a
  complete set of the 13 indicators; no record is dropped by step 01.
  
* When the two sources were originally merged, two player-seasons could not be
  given a `TOTAL_SERVES` value (and therefore no `ACES%` / `DF%`); those two records were removed before the workbooks distributed here were built. 
  
* No minimum-match filter is applied. Each record is a season aggregate, so a player who played few matches contributes a noisier aggregate but is not removed.

  

## Output 

All scripts in this repository write their results into **module-local `clustering_results/` or `rf_results_*/` subdirectories** and never pollute the source tree. The table below lists, for each output directory, the producing script, the key files it contains, and how those files map to tables/figures in the manuscript.

| Directory                                             | Produced by                                                  | Key contents                                                 |
| ----------------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| `2PCA`                                                | `21-25data-result.spv`                                       | `Results generated by running principal component analysis (PCA) in SPSS.` |
| `3Weight-cluster/weight/clustering_results/`          | `21-25code.py` (**main pipeline**: z-score standardization followed by β-weighted K-Means with explained-variance weights β=[0.369, 0.207, 0.117]; | `K值评估汇总.csv` (WCSS / silhouette / Davies–Bouldin / Calinski–Harabasz for K=2..6); `player_year_cluster_3d.png` (3-D cluster scatter); <br>`各簇关键指标均值.xlsx`, `各簇关键指标差异.xlsx`; per-cluster splits `球员原始数据_簇1_1100条.xlsx` / `球员原始数据_簇0_514条.xlsx`; `球员原始数据_带簇标签_全部.xlsx`; `球员年份聚类标签_FAC得分.xlsx` |
| `3Weight-cluster/unweight/clustering_results/`        | `21-25noweightkmeans.py` (**sensitivity check**: z-score standardization only, equal weights → ordinary Euclidean K-Means) | Same structure as the `weight/` directory (`K值评估汇总.csv`, 3-D figure, cluster means/differences, per-cluster splits, full labelled table) |
| `3Weight-cluster/Standardization/clustering_results/` | `21-25standardzation-compare.py` (**control**: no standardization — raw FAC scores fed directly to clustering; `USE_WEIGHTS` may be on/off; every output carries the `_未标准化` suffix) | `K值评估汇总_未标准化.csv`; `player_year_cluster_3d_未标准化.png`; `球员原始数据_未标准化_簇{0,1}_*.xlsx`; `球员原始数据_带簇标签_全部_未标准化.xlsx`; `球员年份聚类标签_FAC得分_未标准化.xlsx` |
| `4Random-Forest/code/rf_results_2021_2025_merged/`    | `21-25randomforest.py` (Random Forest: trained/evaluated on the 2021–2025 merged sample, with cluster-derived Higher/Lower as the target label) | Feature-importance ranking (`feature_importance.csv/png`); classification report (`classification_report.csv`, incl. Accuracy/Precision/Recall/F1); confusion matrix (`confusion_matrix.png`); ROC/AUC (`roc_curve.png`); cross-validation results (`cv_results.csv`); merged prediction table (`rf_results_merged.xlsx`) |
