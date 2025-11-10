#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov  2 18:38:32 2017

@author: lu
"""

import os
import time
import pandas as pd

# 避免 sklearn 在 Windows + MKL 下的内存泄漏警告（在导入 sklearn 之前设置）
os.environ["OMP_NUM_THREADS"] = "4"

from sklearn.cluster import KMeans

"""
programmer_1-->进行聚类离散化
programmer_2-->None
find_rule-->定义关联规则
connect_string-->字符串连接
"""


def programmer_1():
    datafile = "data/data.xls"
    # 改为 xlsx，避免 pandas 找不到 xls 写入 engine 的问题
    processedfile = "tmp/data_processed.xlsx"
    typelabel = {
        u"肝气郁结证型系数": "A",
        u"热毒蕴结证型系数": "B",
        u"冲任失调证型系数": "C",
        u"气血两虚证型系数": "D",
        u"脾胃虚弱证型系数": "E",
        u"肝肾阴虚证型系数": "F",
    }
    k = 4

    data = pd.read_excel(datafile)
    result = pd.DataFrame()

    for key, item in typelabel.items():
        print(u"正在进行\"%s\"的聚类..." % key)
        # 进行聚类离散化
        # sklearn 新版已移除 n_jobs，使用 n_init / random_state 控制
        kmodel = KMeans(n_clusters=k, n_init=10, random_state=42)
        kmodel.fit(data[[key]].values)

        # 聚类中心
        r1 = pd.DataFrame(kmodel.cluster_centers_, columns=[item])
        # 分类统计
        r2 = pd.Series(kmodel.labels_).value_counts()
        r2 = pd.DataFrame(r2, columns=[item + "n"])
        # 合并为一个DataFrame
        r = pd.concat([r1, r2], axis=1).sort_values(item)
        r.index = list(range(1, k + 1))
        # 使用 rolling().mean()
        r[item] = r[item].rolling(window=2).mean()
        # 将NaN值转为0.0（第一个位置）
        r.iloc[0, r.columns.get_loc(item)] = 0.0
        result = pd.concat([result, r.T])

    # 以ABCDEF排序
    result = result.sort_index()

    # 确保输出目录存在
    out_dir = os.path.dirname(processedfile)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    # 写出为 xlsx；如需强制指定 engine，可使用 engine='openpyxl'
    result.to_excel(processedfile)


# 自定义连接函数
def connect_string(x, ms):
    x = list(map(lambda i: sorted(i.split(ms)), x))
    r = []
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            if x[i][:-1] == x[j][:-1] and x[i][-1] != x[j][-1]:
                r.append(x[i][:-1] + sorted([x[j][-1], x[i][-1]]))
    return r


# 寻找关联规则函数
def find_rule(d, support, confidence, ms=u"--"):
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


def programmer_2():
    inputfile = "data/apriori.txt"
    data = pd.read_csv(inputfile, header=None, dtype=object)

    # 计时
    start = time.perf_counter()
    print(u"\n转换原始数据至0-1矩阵...")
    # 0-1矩阵的转换
    ct = lambda x: pd.Series(1, index=x[pd.notnull(x)])
    b = list(map(ct, data.values))
    data = pd.DataFrame(b).fillna(0)
    end = time.perf_counter()
    print(u"\n转换完毕，用时：%0.2f s" % (end - start))
    del b

    # 定义支持度，置信度，连接符号
    support = 0.06
    confidence = 0.75
    ms = "---"

    # 计时
    start = time.perf_counter()
    print(u"\n开始搜索关联规则...")
    find_rule(data, support, confidence, ms)
    end = time.perf_counter()
    print(u"\n搜索完成，用时%0.2f s" % (end - start))


if __name__ == "__main__":
    # programmer_1()
    programmer_2()