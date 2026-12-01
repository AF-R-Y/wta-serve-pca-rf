import re
from pathlib import Path
import pandas as pd

# 输出文件名
output_file = "merged_all_years.xlsx"

# 自动读取当前目录下所有 *-ALL.xlsx，排除输出文件
files = sorted(Path(".").glob("*-ALL.xlsx"))
files = [f for f in files if f.name != output_file]

# 统一列名
rename_map = {
    "COUNTY": "COUNTRY",
    "ALL": "总发球数",
    "ACES %": "ACES%",
    "ACES%": "ACES%",
    "ACE%": "ACES%",
    "DF %": "DF%",
    "DF%": "DF%",
}

frames = []

for f in files:
    print(f"读取：{f.name}")

    # 只合并每个文件的 Sheet1；不要 zscore 的 Sheet
    df = pd.read_excel(f, sheet_name="Sheet1")

    # 清理列名空格
    df.columns = [str(c).strip() for c in df.columns]

    # 统一列名
    df = df.rename(columns=rename_map)

    # 删除全空行
    df = df.dropna(how="all")

    # 提取年份
    m = re.search(r"(\d{4})", f.name)
    year = int(m.group(1)) if m else None

    df["年份"] = year
    df["源文件"] = f.name

    frames.append(df)

# 纵向合并
merged = pd.concat(frames, ignore_index=True, sort=False)

# 数值列转换
for col in ["总发球数", "ACES", "DF", "ACES%", "DF%"]:
    if col in merged.columns:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")

# 如果 Excel 公式没有读到值，则用 ACES/总发球数、DF/总发球数补算
if {"ACES", "总发球数", "ACES%"}.issubset(merged.columns):
    merged["ACES%"] = merged["ACES%"].fillna(
        merged["ACES"] / merged["总发球数"]
    )

if {"DF", "总发球数", "DF%"}.issubset(merged.columns):
    merged["DF%"] = merged["DF%"].fillna(
        merged["DF"] / merged["总发球数"]
    )

# 按年份、POS 排序
sort_cols = [c for c in ["年份", "POS"] if c in merged.columns]
if sort_cols:
    merged = merged.sort_values(sort_cols).reset_index(drop=True)

# 把“年份”“源文件”放前面
front_cols = ["年份", "源文件"]
merged = merged[front_cols + [c for c in merged.columns if c not in front_cols]]

# 导出
merged.to_excel(output_file, index=False)

print("\n合并完成：", output_file)
print("数据形状：", merged.shape)
print("列名：")
print(merged.columns.tolist())