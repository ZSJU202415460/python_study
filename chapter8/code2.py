#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于原有脚本的 Apriori 分析（修正版）
修复点：
- 修复 KMeans 聚类后对类别重新编号时发生 KeyError 的问题：
  之前把 kmodel.labels_ 加 1 后再用 0-based 的聚类索引 remap，导致 remap 中找不到键（例如 4）。
  现在先用原始 0-based labels 做 remap，再生成 1-based 等级标签。
其他功能与之前脚本保持一致（离散化 6 个证型系数 -> 构建事务 -> one-hot -> apriori）。
"""
import os
import time
import warnings
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from mlxtend.frequent_patterns import apriori, association_rules

# 在 Windows+MKL 环境下，sklearn 的 KMeans 可能有内存泄漏警告，设置线程数可缓解
os.environ.setdefault("OMP_NUM_THREADS", "4")
warnings.filterwarnings("ignore")


# ---------- 配置区（可按需修改） ----------
DATA_FILE = "data/data.xls"               # 输入数据（保留原始路径），也可用 .xlsx
OUT_DIR = "tmp"
FREQ_OUTFILE = os.path.join(OUT_DIR, "frequent_itemsets.xlsx")
RULES_OUTFILE = os.path.join(OUT_DIR, "apriori_rules.xlsx")

TYPENAME_TO_LABEL = {
    "肝气郁结证型系数": "A",
    "热毒蕴结证型系数": "B",
    "冲任失调证型系数": "C",
    "气血两虚证型系数": "D",
    "脾胃虚弱证型系数": "E",
    "肝肾阴虚证型系数": "F",
}

COL_STAGE = "病程阶段"
COL_SITE = "转移部位"
COL_YEARS = "确诊后几年发现转移"

K = 4

MIN_SUPPORT = 0.06
MIN_CONFIDENCE = 0.75
MAX_LEN = None


def ensure_out_dir(path: str):
    d = Path(path)
    if not d.exists():
        d.mkdir(parents=True, exist_ok=True)


def safe_str(x):
    if pd.isna(x):
        return ""
    return str(x).strip()


def standardize_category(prefix: str, raw_val) -> str:
    v = safe_str(raw_val)
    if v == "":
        return ""
    v_upper = v.upper()
    if (v_upper[0] in ["S", "R", "J"]) and len(v_upper) >= 2 and v_upper[1:].replace(".", "").isalnum():
        code = v_upper
    else:
        try:
            iv = int(float(v))
            code = f"{prefix}{iv}"
        except Exception:
            code = f"{prefix}{v_upper}"
    return f"{prefix}_{code}"  # e.g., "S_S1"


def discretize_coefficients_kmeans(df: pd.DataFrame, coeff_cols: dict, k=4, random_state=42):
    """
    修正后的 KMeans 离散化函数：
    - 对每列使用单变量 KMeans 聚类（k 簇）。
    - 在对标签重编号时使用原始 0-based 聚类标签 remap，避免 KeyError。
    - 最终输出格式为 'A_level' 列，值为 'A_1'..'A_k'。
    """
    result = pd.DataFrame(index=df.index)
    for col_name, label in coeff_cols.items():
        if col_name not in df.columns:
            raise KeyError(f"输入数据缺少列：{col_name}")
        # 将列转为 float，出现不可转的将抛异常
        values = df[[col_name]].astype(float).values  # shape (n,1)
        # 若所有值相同，直接全部归为第 1 类
        if pd.Series(values.flatten()).nunique() == 1:
            new_labels = [1] * len(values)
        else:
            kmodel = KMeans(n_clusters=k, n_init=10, random_state=random_state)
            kmodel.fit(values)
            # 原始 0-based labels
            orig_labels = kmodel.labels_.astype(int)  # values in 0..k-1
            centers = kmodel.cluster_centers_.flatten()
            # 按中心值从小到大排序，得到原始簇索引到等级(1..k)的映射
            order = centers.argsort()  # e.g., array([2,0,1,3]) means center index 2 is smallest -> rank1
            remap = {int(order[i]): i + 1 for i in range(len(order))}
            # 使用 remap 将原始 0-based label -> 1..k 等级
            try:
                new_labels = [remap[int(l)] for l in orig_labels]
            except KeyError:
                # 容错：若 remap 有异常（例如重复中心导致意外），退回按原始 label +1
                new_labels = (orig_labels + 1).tolist()

        # 生成列值 'A_1' 等
        result[f"{label}_level"] = [f"{label}_{int(i)}" for i in new_labels]
    return result


def build_transaction_matrix(df, coeff_cols, col_stage, col_site, col_years):
    coeff_df = discretize_coefficients_kmeans(df, coeff_cols, k=K)

    stage_items = df[col_stage].apply(lambda x: standardize_category("S", x))
    site_items = df[col_site].apply(lambda x: standardize_category("R", x))
    years_items = df[col_years].apply(lambda x: standardize_category("J", x))

    transactions = []
    for idx in df.index:
        items = []
        for c in coeff_df.columns:
            val = coeff_df.at[idx, c]
            if val:
                items.append(val)
        for it in (stage_items.at[idx], site_items.at[idx], years_items.at[idx]):
            if it:
                items.append(it)
        transactions.append(items)

    all_items = sorted({it for t in transactions for it in t})
    if not all_items:
        raise ValueError("未能从数据中提取到任何项目，请检查输入数据和列名。")
    onehot_rows = []
    for t in transactions:
        row = {it: (1 if it in t else 0) for it in all_items}
        onehot_rows.append(row)
    onehot_df = pd.DataFrame(onehot_rows, index=df.index).astype(int)

    return transactions, onehot_df


def run_apriori(onehot_df, min_support=MIN_SUPPORT, min_confidence=MIN_CONFIDENCE, max_len=MAX_LEN):
    start = time.perf_counter()
    freq_itemsets = apriori(onehot_df, min_support=min_support, use_colnames=True, max_len=max_len)
    freq_itemsets["length"] = freq_itemsets["itemsets"].apply(lambda s: len(s))
    rules = association_rules(freq_itemsets, metric="confidence", min_threshold=min_confidence)
    end = time.perf_counter()
    return freq_itemsets, rules, end - start


def main():
    print("加载数据：", DATA_FILE)
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"未找到数据文件：{DATA_FILE}。")

    df = pd.read_excel(DATA_FILE)

    missing = [c for c in list(TYPENAME_TO_LABEL.keys()) + [COL_STAGE, COL_SITE, COL_YEARS] if c not in df.columns]
    if missing:
        print("错误：输入数据中缺少下列列，请确认列名是否正确：")
        for m in missing:
            print("  -", m)
        raise KeyError(f"输入数据缺少必须列：{missing}")

    print("开始把记录转换为事务并构建 one-hot 矩阵...")
    transactions, onehot_df = build_transaction_matrix(df, TYPENAME_TO_LABEL, COL_STAGE, COL_SITE, COL_YEARS)
    print(f"样本数：{len(transactions)}，不同项目数：{onehot_df.shape[1]}")

    print("\n运行 Apriori ...")
    freq_itemsets, rules, elapsed = run_apriori(onehot_df, MIN_SUPPORT, MIN_CONFIDENCE, MAX_LEN)
    print(f"Apriori 运行完成，用时 {elapsed:.2f}s")
    print(f"发现频繁项集数量：{len(freq_itemsets)}，规则数量：{len(rules)}")

    ensure_out_dir(OUT_DIR)
    freq_itemsets_to_save = freq_itemsets.copy()
    freq_itemsets_to_save["itemsets"] = freq_itemsets_to_save["itemsets"].apply(lambda s: ", ".join(sorted(s)))
    freq_itemsets_to_save.to_excel(FREQ_OUTFILE, index=False)

    rules_to_save = rules.copy()
    rules_to_save["antecedents"] = rules_to_save["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    rules_to_save["consequents"] = rules_to_save["consequents"].apply(lambda s: ", ".join(sorted(s)))
    out_cols = ["antecedents", "consequents", "antecedent_support", "consequent_support",
                "support", "confidence", "lift", "leverage", "conviction"]
    out_cols = [c for c in out_cols if c in rules_to_save.columns]
    rules_to_save[out_cols].to_excel(RULES_OUTFILE, index=False)

    print("\nTop 10 规则（按 confidence 排序）：")
    if not rules.empty:
        disp = rules.sort_values(by="confidence", ascending=False).head(10)
        for _, row in disp.iterrows():
            ant = ", ".join(sorted(row["antecedents"]))
            con = ", ".join(sorted(row["consequents"]))
            print(f"  {ant}  ==>  {con}  (sup={row['support']:.3f}, conf={row['confidence']:.3f}, lift={row.get('lift', 0):.3f})")
    else:
        print("  未生成满足阈值的关联规则。")

    print("\n完成。结果保存在目录：", OUT_DIR)
    return freq_itemsets, rules


if __name__ == "__main__":
    main()