import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# 字体设置：尽量保证中文可显示
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False  # 负号正常显示

def main():
    inputfile = "D:/download/pythonproject/chapter10/data/original_data.xlsx"
    if not Path(inputfile).exists():
        raise FileNotFoundError(f"未找到文件：{inputfile}")

    # 读取数据（若提示缺少引擎：pip install openpyxl）
    data = pd.read_excel(inputfile)

    # 基本列校验
    required_cols = ["有无水流", "水流量"]
    for c in required_cols:
        if c not in data.columns:
            raise KeyError(f"缺少必需列：{c}，请检查表头。现有列：{list(data.columns)}")

    # 1) “有无水流”分布（条形图）
    counts = data["有无水流"].astype(str).value_counts()
    # 保证顺序为“无”“有”，不存在的置 0
    lv_non = int(counts.get("无", 0))
    lv_move = int(counts.get("有", 0))

    fig = plt.figure(figsize=(6, 5))
    x = [0, 1]
    y = [lv_non, lv_move]
    plt.bar(x, y, width=0.4, alpha=0.8, color="skyblue")  # 用 x 而不是 left
    plt.xticks(x, ["无", "有"])
    plt.xlabel("水流状态")
    plt.ylabel("记录数")
    plt.title("不同水流状态记录数")
    # 可选：在柱顶显示数值
    for i, v in enumerate(y):
        plt.text(i, v, str(v), ha="center", va="bottom")
    plt.tight_layout()
    plt.show()
    plt.close(fig)

    # 2) 水流量分布（箱型图）
    water = pd.to_numeric(data["水流量"], errors="coerce").dropna()
    fig2 = plt.figure(figsize=(5, 8))
    plt.boxplot(
        water,
        patch_artist=True,
        tick_labels=["水流"],  # x 轴标题
        boxprops={"facecolor": "lightblue"}  # 盒体填充颜色
    )
    plt.title("水流量分布箱型图")
    plt.grid(axis="y")
    plt.tight_layout()
    plt.show()
    plt.close(fig2)

if __name__ == "__main__":
    main()
