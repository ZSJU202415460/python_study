#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于你原始脚本的风格和逻辑，扩展完成：
对“6 个中医证型系数 + 病程阶段(S) + 转移部位(R) + 确诊后几年发现转移(J)”
按原来程序的思路（用 KMeans 离散化证型系数 -> 每行转为事务 -> 构建 0-1 矩阵 -> 用原始 find_rule 逻辑按 support/confidence 查找关联规则）进行实现。

使用方法：
- 把数据放在 data/data.xls，列名需包含脚本顶部 typelabel 的中文列名和三列：病程阶段、转移部位、确诊后几年发现转移
- 直接运行：python code.py
- 结果会在控制台输出，并与原始 find_rule 一样打印最终 result DataFrame

保持与原始脚本一致的参数（可在 programmer_2() 中直接修改）：
    support = 0.06
    confidence = 0.75
    ms = "---"

兼容性与鲁棒性：
- KMeans 采用 sklearn 新版参数（无 n_jobs），并按聚类中心大小对等级重编号（与之前修正版相同）
- 对 S/R/J 三类字段提供常见字符/数字的映射容错（例如接受 S1/S2/数字/中文描述等）
- 严格保留原始 find_rule、connect_string 的实现和流程
"""
from __future__ import annotations

import os
import time
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

# 在 Windows+MKL 环境下可能出现警告，用户可按需设置环境变量 OMP_NUM_THREADS
os.environ.setdefault("OMP_NUM_THREADS", "4")


def discretize_series_kmeans(s: pd.Series, k: int = 4, random_state: int = 42) -> List[int]:
    """
    对单列数值进行 KMeans 单变量聚类并返回按聚类中心从小到大排序后的等级（1..k）。
    返回长度与 s 相同的列表，每个元素为 1..k。
    """
    vals = s.astype(float).values.reshape(-1, 1)
    # 若所有值相同，则全部归为等级1
    if pd.Series(vals.flatten()).nunique() == 1:
        return [1] * len(vals)

    kmodel = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    kmodel.fit(vals)
    orig_labels = kmodel.labels_.astype(int)  # 0..k-1
    centers = kmodel.cluster_centers_.flatten()
    order = centers.argsort()  # 索引按中心值从小到大排列
    remap = {int(order[i]): i + 1 for i in range(len(order))}  # 0-based cluster -> 1..k等级
    try:
        new_labels = [remap[int(l)] for l in orig_labels]
    except Exception:
        # 容错回退：直接使用 label+1
        new_labels = (orig_labels + 1).tolist()
    return new_labels


def standardize_stage(v) -> str:
    """
    将病程阶段字段标准化为 S1/S2/S3/S4 等字符串（返回 '' 表示缺失/无法解析）
    支持直接 'S1'/'s1'、数字 1/2/3/4、常见中文名称映射。
    """
    if pd.isna(v):
        return ""
    s = str(v).strip()
    if s == "":
        return ""
    upp = s.upper()
    # 已经是 S1 形式
    if upp.startswith("S") and len(upp) >= 2 and upp[1:].isdigit():
        return "S" + str(int(upp[1:]))
    # 纯数字
    try:
        iv = int(float(s))
        if 1 <= iv <= 4:
            return "S" + str(iv)
    except Exception:
        pass
    # 常见中文描述映射（根据你提供的表）
    zh_map = {
        "围手术期": "S1",
        "围化疗期": "S2",
        "围放疗期": "S3",
        "巩固期": "S4",
    }
    if s in zh_map:
        return zh_map[s]
    # 其他：返回大写首字母 + 原串的数字部分或最后一位（尽量提取数字）
    import re
    m = re.search(r"\d+", s)
    if m:
        iv = int(m.group())
        return "S" + str(iv)
    # 退回：返回 S_ + raw (避免包含 ms 分隔符)
    return "S_" + s.replace(" ", "_")


def standardize_site(v) -> str:
    """
    转移部位 R0..R5 映射：
    R1: 骨, R2: 肺, R3: 脑, R4: 肝, R5: 其他, R0: 无转移
    支持 'R1'/'1'/'骨'/'肺' 等输入。
    """
    if pd.isna(v):
        return ""
    s = str(v).strip()
    if s == "":
        return ""
    upp = s.upper()
    if upp.startswith("R") and len(upp) >= 2 and upp[1:].isdigit():
        return "R" + str(int(upp[1:]))
    try:
        iv = int(float(s))
        return "R" + str(iv)
    except Exception:
        pass
    zh_map = {
        "骨": "R1",
        "肺": "R2",
        "脑": "R3",
        "肝": "R4",
        "其他": "R5",
        "无转移": "R0",
        "未转移": "R0",
    }
    if s in zh_map:
        return zh_map[s]
    # 尝试匹配关键字
    if "骨" in s:
        return "R1"
    if "肺" in s:
        return "R2"
    if "脑" in s:
        return "R3"
    if "肝" in s:
        return "R4"
    if "无" in s or "未" in s:
        return "R0"
    return "R_" + s.replace(" ", "_")


def standardize_years(v) -> str:
    """
    确诊后几年发现转移：J0..J3
    J0: 未转移
    J1: 小于等于3年
    J2: 3年以上且小于等于5年
    J3: 5年以上
    支持 J0/J1/J2/J3、数字、以及常见中文描述。
    """
    if pd.isna(v):
        return ""
    s = str(v).strip()
    if s == "":
        return ""
    upp = s.upper()
    if upp.startswith("J") and len(upp) >= 2 and upp[1:].isdigit():
        return "J" + str(int(upp[1:]))
    # 数字或范围
    try:
        iv = int(float(s))
        # 根据数值划分（如果用户直接给年数）
        if iv <= 0:
            return "J0"
        if iv <= 3:
            return "J1"
        if iv <= 5:
            return "J2"
        return "J3"
    except Exception:
        pass
    zh_map = {
        "未转移": "J0",
        "小于等于3年": "J1",
        "≤3年": "J1",
        "3年及以下": "J1",
        "3年以上小于等于5年": "J2",
        "3年以上": "J2",
        "小于等于5年": "J2",
        "5年以上": "J3",
    }
    if s in zh_map:
        return zh_map[s]
    import re
    # 尝试提取数字
    m = re.search(r"\d+", s)
    if m:
        iv = int(m.group())
        if iv <= 0:
            return "J0"
        if iv <= 3:
            return "J1"
        if iv <= 5:
            return "J2"
        return "J3"
    return "J_" + s.replace(" ", "_")


# 自定义连接函数（保留原始实现风格）
def connect_string(x, ms):
    x = list(map(lambda i: sorted(i.split(ms)), x))
    r = []
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            if x[i][:-1] == x[j][:-1] and x[i][-1] != x[j][-1]:
                r.append(x[i][:-1] + sorted([x[j][-1], x[i][-1]]))
    return r


# 寻找关联规则函数（严格保留原始实现和变量名）
def find_rule(d: pd.DataFrame, support: float, confidence: float, ms: str = u"--"):
    result = pd.DataFrame(index=["support", "confidence"])

    # 第一批支持度筛选
    support_series = 1.0 * d.sum() / len(d)

    column = list(support_series[support_series > support].index)
    k = 0

    while len(column) > 1:
        k = k + 1
        print(u"\n正在进行第%s次搜索..." % k)

        column = connect_string(column, ms)
        print(u"数目%s..." % len(column))
        index_lst = [ms.join(i) for i in column]

        # 新的支持度函数
        sf = lambda i: d[i].prod(axis=1, numeric_only=True)
        # 计算连接后的支持度，开始筛选
        d_2 = pd.DataFrame(list(map(sf, column)), index=index_lst).T
        support_series_2 = 1.0 * d_2[index_lst].sum() / len(d)
        column = list(support_series_2[support_series_2 > support].index)

        support_series = pd.concat([support_series, support_series_2])
        column2 = []
        # 遍历所有可能的情况
        for i in column:
            i = i.split(ms)
            for j in range(len(i)):
                column2.append(i[:j] + i[j + 1:] + i[j:j + 1])

        # 置信度序列
        cofidence_series = pd.Series(index=[ms.join(i) for i in column2])

        for i in column2:
            cofidence_series[ms.join(i)] = support_series[ms.join(
                sorted(i))] / support_series[ms.join(i[:-1])]

        # 置信度筛选
        for i in cofidence_series[cofidence_series > confidence].index:
            result[i] = 0.0
            result[i]["confidence"] = cofidence_series[i]
            result[i]["support"] = support_series[ms.join(sorted(i.split(ms)))]

    result = result.T.sort_values(["confidence", "support"], ascending=False)
    print(u"\nresult:")
    print(result)

    return result


# 主流程：把 data/data.xls 中 6 个证型系数和三类变量转为 apriori 所需的 0-1 矩阵并调用 find_rule
def programmer_2():
    # 读取数据
    inputfile = "data/data.xls"
    if not os.path.exists(inputfile):
        raise FileNotFoundError(f"未找到数据文件：{inputfile}")

    df = pd.read_excel(inputfile)

    # typelabel 与原脚本保持一致（列名 -> 字母标签）
    typelabel: Dict[str, str] = {
        u"肝气郁结证型系数": "A",
        u"热毒蕴结证型系数": "B",
        u"冲任失调证型系数": "C",
        u"气血两虚证型系数": "D",
        u"脾胃虚弱证型系数": "E",
        u"肝肾阴虚证型系数": "F",
    }

    # 检查列是否齐全
    required_cols = list(typelabel.keys()) + ["病程阶段", "转移部位", "确诊后几年发现转移"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"输入数据缺少以下必须列，请检查列名：{missing}")

    # 参数（保持与原脚本风格一致，方便你直接修改）
    support = 0.2
    confidence = 0.75
    ms = "---"
    k = 4  # 聚类簇数（分成 4 个等级）

    # 1) 离散化 6 个证型系数（得到每列的等级）
    coeff_level_cols = {}
    for col_name, label in typelabel.items():
        print(f"对列 {col_name} 使用 KMeans({k}) 离散化...")
        levels = discretize_series_kmeans(df[col_name], k=k, random_state=42)  # 返回 1..k 等级
        coeff_level_cols[label] = levels
        # 记录为新的列名 A1/A2.. 等将在事务中使用

    # 2) 构造每条记录的事务列表（字符串项）
    transactions = []
    n = len(df)
    # 构造列字母顺序 A..F
    labels_order = [typelabel[c] for c in typelabel]  # 这个 preserves dict order which in Python 3.7+ is insertion order
    # But to be safe, use the mapping values directly sorted by key order in typelabel iteration:
    labels_order = [v for _, v in typelabel.items()]

    # 构建事务
    for i in range(n):
        items = []
        # 六个证型等级，项目格式如 'A1' 'B3' 等
        for col_name, label in typelabel.items():
            level = coeff_level_cols[label][i]
            items.append(f"{label}{level}")
        # 三个分类字段转换为代码并加入（若解析失败会返回空串并跳过）
        s_item = standardize_stage(df.at[i, "病程阶段"])
        if s_item:
            items.append(s_item)
        r_item = standardize_site(df.at[i, "转移部位"])
        if r_item:
            items.append(r_item)
        j_item = standardize_years(df.at[i, "确诊后几年发现转移"])
        if j_item:
            items.append(j_item)

        transactions.append(items)

    # 3) 将事务转为 0-1 矩阵，方式与原始 programmer_2 的 ct lambda 保持类似
    # 原版：ct = lambda x: pd.Series(1, index=x[pd.notnull(x)])
    # 这里 transactions 已经是 list of lists，各项均为字符串
    print(u"\n转换原始数据至0-1矩阵...")
    start = time.perf_counter()
    # 把每个事务转换为 pd.Series(1, index=items)
    b = list(map(lambda x: pd.Series(1, index=[it for it in x if it is not None and it != ""]), transactions))
    data_01 = pd.DataFrame(b).fillna(0).astype(int)
    end = time.perf_counter()
    print(u"\n转换完毕，用时：%0.2f s" % (end - start))

    # 4) 调用原始 find_rule （保持参数命名和调用方式）
    print(u"\n开始搜索关联规则...")
    start = time.perf_counter()
    result = find_rule(data_01, support, confidence, ms)
    end = time.perf_counter()
    print(u"\n搜索完成，用时%0.2f s" % (end - start))

    # 可选：将结果保存为 Excel（与之前 programmer_1 的保存风格保持一致）
    outdir = "tmp"
    if not os.path.exists(outdir):
        os.makedirs(outdir, exist_ok=True)
    outfile = os.path.join(outdir, f"apriori_rules_s{support}_c{confidence}.xlsx")
    # result 是已经排好序的 DataFrame，直接写出
    try:
        result.to_excel(outfile)
        print(f"\n已把规则结果写入：{outfile}")
    except Exception as e:
        print(f"\n保存结果时发生错误：{e} （你可以安装 openpyxl 或 xlwt，根据文件后缀选择）")

    return result


if __name__ == "__main__":
    # 按你原来脚本风格，运行 programmer_2 找关联规则
    programmer_2()