import pandas as pd

# ---------------------- 1. 配置参数 ----------------------
excel_path = "2021-322.xlsx" #文件路径
sheet1_name = "Sheet1"
stats_sheet_name = "运动员总发球数统计（胜败合并）"

sheet1_name_col = "PLAYER"
stats_name_col = "运动员姓名"
stats_svpt_col = "总发球数"

# 统计表中可能存在的两个指标列
stats_aces_col = "总ACES数"
stats_df_col = "总双误数（DF）"

# 输出工作表名
output_sheet_name = "Sheet1_含总发球数_ACES数_双误数"

# ---------------------- 2. 读取 Sheet1 ----------------------
try:
    sheet1_df = pd.read_excel(excel_path, sheet_name=sheet1_name)
    print(f" 成功读取Sheet1，包含{len(sheet1_df)}条记录")
    print(f"   原有字段：{sheet1_df.columns.tolist()}")
except Exception as e:
    raise ValueError(f" 读取Sheet1失败！请确认工作表名'{sheet1_name}'。错误：{e}")

# ---------------------- 3. 读取统计表（动态检查列） ----------------------
try:
    stats_raw = pd.read_excel(excel_path, sheet_name=stats_sheet_name)
except Exception as e:
    raise ValueError(f" 读取统计表失败！请确认工作表名'{stats_sheet_name}'。错误：{e}")

required_stats_cols = [stats_name_col, stats_svpt_col]
missing_required = [c for c in required_stats_cols if c not in stats_raw.columns]
if missing_required:
    raise ValueError(
        f" 统计表缺少必要列：{missing_required}\n"
        f"   当前统计表列名：{stats_raw.columns.tolist()}"
    )

# 动态决定要匹配哪些指标列
merge_value_cols = [stats_svpt_col]

if stats_aces_col in stats_raw.columns:
    merge_value_cols.append(stats_aces_col)
    print(f"统计表包含「{stats_aces_col}」，将匹配总ACES数。")
else:
    print(f" 统计表未找到「{stats_aces_col}」，跳过总ACES数匹配。")
    print(f"统计表现有列：{stats_raw.columns.tolist()}")

if stats_df_col in stats_raw.columns:
    merge_value_cols.append(stats_df_col)
    print(f"统计表包含「{stats_df_col}」，将匹配总双误数。")
else:
    print(f"统计表未找到「{stats_df_col}」，跳过总双误数匹配。")

# 取需要的列
stats_df = stats_raw[[stats_name_col] + merge_value_cols].copy()

# 防止统计表同姓名重复导致 merge 后行数膨胀
dup_names = stats_df[stats_df.duplicated(stats_name_col, keep=False)]
if len(dup_names) > 0:
    print(f"统计表中有重复姓名 {len(dup_names)} 行，将保留第一条。")
    stats_df = stats_df.drop_duplicates(subset=[stats_name_col], keep="first")

print(f"✅ 统计表读取完成：{len(stats_df)} 名运动员，匹配列：{merge_value_cols}")

# ---------------------- 4. 姓名标准化 ----------------------
def standardize_player_name(name):
    if pd.isna(name):
        return "未知运动员"

    name_str = str(name).strip()

    special_char_map = {
        "Ś": "S", "ś": "s", "ñ": "n", "á": "a", "é": "e",
        "í": "i", "ó": "o", "ú": "u", "ü": "u", "ä": "a",
        "ö": "o", "ç": "c", "Š": "S", "š": "s", "Ž": "Z", "ž": "z"
    }
    for old_char, new_char in special_char_map.items():
        name_str = name_str.replace(old_char, new_char)

    name_str = name_str.lower()

    # 连字符/点/下划线转空格，减少 "Jia-Jing Lu" vs "Jia Jing Lu" 这类差异
    for ch in ["-", ".", "_", "/"]:
        name_str = name_str.replace(ch, " ")
    name_str = " ".join(name_str.split())

    name_parts = name_str.split()
    if len(name_parts) > 2:
        if len(name_parts[-1]) > 2:
            name_str = f"{name_parts[0]} {name_parts[-1]}"
        else:
            name_str = f"{name_parts[0]} {name_parts[1]}"

    return name_str

sheet1_df["标准化姓名"] = sheet1_df[sheet1_name_col].apply(standardize_player_name)
stats_df["标准化姓名"] = stats_df[stats_name_col].apply(standardize_player_name)

# ---------------------- 5. 左连接匹配 ----------------------
matched_df = pd.merge(
    left=sheet1_df,
    right=stats_df[["标准化姓名"] + merge_value_cols],
    on="标准化姓名",
    how="left"
)

# 未匹配到的指标列填 "未匹配到数据"
for col in merge_value_cols:
    matched_df[col] = matched_df[col].fillna("未匹配到数据")

matched_df = matched_df.drop(columns=["标准化姓名"])

# ---------------------- 6. 写入新工作表 ----------------------
with pd.ExcelWriter(excel_path, engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
    matched_df.to_excel(writer, sheet_name=output_sheet_name, index=False)

# ---------------------- 7. 输出统计 ----------------------
total_players = len(matched_df)
matched_success = len(matched_df[matched_df[stats_svpt_col] != "未匹配到数据"])
matched_failed = total_players - matched_success
match_rate = (matched_success / total_players * 100) if total_players > 0 else 0

print("\n" + "=" * 70)
print(" PLAYER 与统计表匹配完成！")
print("=" * 70)
print(f"匹配结果统计：")
print(f"   - Sheet1总运动员数：{total_players}人")
print(f"   - 匹配成功：{matched_success}人")
print(f"   - 未匹配成功：{matched_failed}人")
print(f"   - 匹配成功率：{match_rate:.1f}%")

if matched_failed > 0:
    print(f"\n未匹配成功的运动员示例（前5人）：")
    unmatched_players = matched_df[matched_df[stats_svpt_col] == "未匹配到数据"][sheet1_name_col].head(5)
    for idx, player in enumerate(unmatched_players, 1):
        print(f"     {idx}. {player}")

print(f"\n结果位置：{excel_path} → 新工作表「{output_sheet_name}」")
print(f"  新表保留Sheet1原有字段，新增列：")
for col in merge_value_cols:
    print(f"       - 「{col}」")
print("=" * 70)

# ---------------------- 8. 预览  ----------------------
print("\n匹配结果预览（前3条，关键列）：")
preview_cols = []
for c in [sheet1_name_col, "RANK", "ACES", "DF"] + merge_value_cols:
    if c in matched_df.columns and c not in preview_cols:
        preview_cols.append(c)

print(matched_df[preview_cols].head(3))