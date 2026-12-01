import pandas as pd
import os

#处理不同年份数据，只需更换文件名称即可
# --- 配置区域 ---
csv_file_path = "wta_matches_2021.csv" #原始数据总文件
excel_stats_path = "2021-322.xlsx"     #生成文件
excel_clean_data_path = "wta_matches_2021_cleaned.xlsx" #生成文件
stats_sheet_name = "运动员总发球数统计（胜败合并）"
clean_data_sheet_name = "清洗后完整参赛数据"

# --- 代码 ---
try:
    # 1. 读取CSV文件
    df = pd.read_csv(csv_file_path)
    print(f"成功读取CSV文件: {csv_file_path}")

    # 检查是否有 ACES 列
    has_ace = ("w_ace" in df.columns) and ("l_ace" in df.columns)
    if has_ace:
        print("✅ 检测到 w_ace / l_ace 列，将统计总 ACES 数。")
    else:
        print("⚠️ 未检测到 w_ace / l_ace 列，将跳过 ACES 统计。")

    # 定义需要的字段
    winner_cols = ["winner_name", "w_svpt", "w_df"] + (["w_ace"] if has_ace else [])
    loser_cols = ["loser_name", "l_svpt", "l_df"] + (["l_ace"] if has_ace else [])

    # 检查字段是否存在
    missing_cols = [col for col in winner_cols + loser_cols if col not in df.columns]
    if missing_cols:
        print(f"错误：CSV文件中缺少必要字段：{missing_cols}")
        print(f"当前文件所有列名：{df.columns.tolist()}")
    else:
        # 2. 提取并统一列名
        new_names = ["运动员姓名", "单场发球数", "单场双误（DF）"] + (["单场ACES"] if has_ace else [])

        winner_data = df[winner_cols].copy()
        winner_data.columns = new_names

        loser_data = df[loser_cols].copy()
        loser_data.columns = new_names

        # 3. 合并胜败方数据
        all_data = pd.concat([winner_data, loser_data], ignore_index=True)
        print(f"合并后总参赛记录数：{len(all_data)}（胜方{len(winner_data)}条 + 败方{len(loser_data)}条）")

        # 4. 数据清洗
        base_cols = ["运动员姓名", "单场发球数", "单场双误（DF）"]
        numeric_cols = ["单场发球数", "单场双误（DF）"]
        if has_ace:
            base_cols.append("单场ACES")
            numeric_cols.append("单场ACES")

        # 先删姓名为空、基础指标为空的行
        all_data_clean = all_data.dropna(subset=base_cols).copy()

        # 转数值
        for c in numeric_cols:
            all_data_clean[c] = pd.to_numeric(all_data_clean[c], errors="coerce")

        # 再删转换失败的行
        all_data_clean = all_data_clean.dropna(subset=base_cols)

        # 转整数
        for c in numeric_cols:
            all_data_clean[c] = all_data_clean[c].astype(int)

        print(f"清洗后有效参赛记录数：{len(all_data_clean)} / 合并后总记录数：{len(all_data)}")

        if has_ace:
            print(f"ACES 有效记录数：{all_data_clean['单场ACES'].notna().sum()} / {len(all_data_clean)}")

        # 5. 按运动员姓名统计
        # 需要求和的字段
        sum_cols = ["单场发球数", "单场双误（DF）"]
        if has_ace:
            sum_cols.insert(1, "单场ACES")  # 顺序：发球数, ACES, 双误

        # 先求和
        athlete_total_stats = all_data_clean.groupby("运动员姓名")[sum_cols].sum()

        # 再单独统计参赛场次（避免多级列顺序问题）
        athlete_total_stats["总参赛场次"] = all_data_clean.groupby("运动员姓名").size()

        # 重命名
        rename_map = {
            "单场发球数": "总发球数",
            "单场ACES": "总ACES数",
            "单场双误（DF）": "总双误数（DF）",
        }
        athlete_total_stats = athlete_total_stats.rename(columns=rename_map).reset_index()

        # 调整列顺序
        if has_ace:
            order = ["运动员姓名", "总发球数", "总参赛场次", "总ACES数", "总双误数（DF）"]
        else:
            order = ["运动员姓名", "总发球数", "总参赛场次", "总双误数（DF）"]

        athlete_total_stats = athlete_total_stats[order]

        # 按总发球数降序排序
        athlete_total_stats = athlete_total_stats.sort_values("总发球数", ascending=False).reset_index(drop=True)

        print("\n统计结果预览（前10名）：")
        print(athlete_total_stats.head(10))

        # 6. 写入统计结果到Excel
        try:
            with pd.ExcelWriter(excel_stats_path, engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
                athlete_total_stats.to_excel(writer, sheet_name=stats_sheet_name, index=False)
            print(f"\n✅ 统计结果已写入：{excel_stats_path} -> 工作表「{stats_sheet_name}」")
        except FileNotFoundError:
            with pd.ExcelWriter(excel_stats_path, engine="openpyxl") as writer:
                athlete_total_stats.to_excel(writer, sheet_name=stats_sheet_name, index=False)
            print(f"✅ 已创建新Excel文件：{excel_stats_path}")
        except Exception as e:
            print(f"❌ 写入统计结果失败：{e}")

        # 7. 写入清洗后的完整数据
        try:
            with pd.ExcelWriter(excel_clean_data_path, engine="openpyxl", mode="w") as writer:
                all_data_clean.to_excel(writer, sheet_name=clean_data_sheet_name, index=False)
            print(f"✅ 清洗后的完整数据已写入：{excel_clean_data_path}")
        except Exception as e:
            print(f"❌ 写入完整数据失败：{e}")

except FileNotFoundError:
    print(f"❌ 未找到CSV文件：{csv_file_path}，请检查路径是否正确")
except Exception as e:
    print(f"❌ 数据处理异常：{e}")