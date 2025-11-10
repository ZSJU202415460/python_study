"""
import numpy as np

import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

"""
"""
programmer_1-->简单的数据筛选，划分数据
programmer_2-->阈值寻优
programmer_3-->建立训练神经网络，并进行模型的检验
programmer_4-->根据几个特征推算出是否满足某项条件
event_num-->相邻时间的差分，比较是否大于阈值
"""

"""
def programmer_1():
    # 阈值
    threshold = pd.Timedelta("4 min")
    inputfile = "data/water_heater.xlsx"
    outputfile = "tmp/dividsequence.xlsx"

    data = pd.read_excel(inputfile)
    # dataframe处理
    data[u"发生时间"] = pd.to_datetime(data[u"发生时间"], format="%Y%m%d%H%M%S")
    data = data[data[u"水流量"] > 0]  # 流量大于0
    d = data[u"发生时间"].diff() > threshold  # 相邻时间作差分，大于threshold
    data[u"事件编号"] = d.cumsum() + 1  # 通过累积求和的方式为事件编号

    data.to_excel(outputfile)


# 相邻时间作差分，比较是否大于阈值


def programmer_2():
    inputfile = "data/water_heater.xlsx"
    # 使用之后四个点的平均斜率
    n = 4

    # 专家阈值
    threshold = pd.Timedelta(minutes=5)
    data = pd.read_excel(inputfile)
    data[u"发生时间"] = pd.to_datetime(data[u"发生时间"], format="%Y%m%d%H%M%S")
    data = data[data[u"水流量"] > 0]

    # 定义阈值列
    dt = [pd.Timedelta(minutes=i) for i in np.arange(1, 9, 0.25)]
    h = pd.DataFrame(dt, columns=[u"阈值"])

    def event_num(ts):
        d = data[u"发生时间"].diff() > ts
        # 返回事件数
        return d.sum() + 1

    # 计算每个阈值对应的事件数
    h[u"事件数"] = h[u"阈值"].apply(event_num)
    # 计算每两个相邻点对应的斜率
    h[u"斜率"] = h[u"事件数"].diff() / 0.25
    # 采用后n个的斜率绝对值平均作为斜率指标
    h[u"斜率指标"] = pd.Series.rolling(h[u"斜率"].abs(), n).mean()
    ts = h[u"阈值"][h[u"斜率指标"].idxmin() - n]

    if ts > threshold:
        ts = pd.Timedelta(minutes=4)

    print(ts)


def programmer_3():
    import os
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Activation

    inputfile1 = "data/train_neural_network_data.xlsx"
    inputfile2 = "data/test_neural_network_data.xlsx"
    testoutputfile = "tmp/test_output_data.xlsx"

    # 读取训练集和测试集，并且划分样本特征和标签
    data_train = pd.read_excel(inputfile1)
    data_test = pd.read_excel(inputfile2)
    y_train = pd.to_numeric(data_train.iloc[:, 4], errors="coerce").to_numpy(dtype="float32")
    x_train = data_train.iloc[:, 5:17].to_numpy(dtype="float32")
    y_test = pd.to_numeric(data_test.iloc[:, 4], errors="coerce").to_numpy(dtype="float32")
    x_test = data_test.iloc[:, 5:17].to_numpy(dtype="float32")

    # 基本检查
    if np.isnan(y_train).any():
        raise ValueError("y_train 含 NaN，请先将标签清理/映射为 0/1。")
    n_features = x_train.shape[1]

    # 建立神经网络模型（使用 Input 去掉 input_shape 警告；保留 Activation 层风格）
    model = Sequential()
    model.add(tf.keras.Input(shape=(n_features,)))
    model.add(Dense(17))
    model.add(Activation("relu"))
    model.add(Dense(10))
    model.add(Activation("relu"))
    model.add(Dense(1))
    model.add(Activation("sigmoid"))

    # 编译模型
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])

    # 训练模型（nb_epoch->epochs）
    model.fit(x_train, y_train, epochs=100, batch_size=1, verbose=1)

    # 保存模型权重（Keras 3 要求 .weights.h5 后缀）
    os.makedirs("tmp", exist_ok=True)
    model.save_weights("tmp/net.weights.h5")

    # 进行预测（predict_classes 已移除，用阈值 0.5）
    y_prob = model.predict(x_test)
    y_pred = (y_prob >= 0.5).astype("int32")

    r = pd.DataFrame(y_pred, columns=[u"预测结果"])
    pd.concat([data_test.iloc[:, :5], r], axis=1).to_excel(testoutputfile, index=False)
    print(f"预测结果写入：{testoutputfile}")

    # 可选调试输出
    print("x_train.shape:", x_train.shape, "x_test.shape:", x_test.shape)
    print("y_train unique:", np.unique(y_train))

    return y_test
def programmer_4():
    import os
    from pathlib import Path
    import pandas as pd
    import numpy as np

    threshold = pd.Timedelta("4 min")
    inputfile = "data/water_heater.xlsx"
    outputfile = "tmp/attribute_extract.xlsx"

    # 确保输出目录存在
    Path(outputfile).parent.mkdir(parents=True, exist_ok=True)

    # 读取数据（如需可指定 engine="openpyxl"）
    data = pd.read_excel(inputfile)

    # 解析时间：先尝试你给定的格式，不行则回退为宽松解析
    try:
        data["发生时间"] = pd.to_datetime(data["发生时间"], format="%Y%m%d%H%M%S")
    except Exception:
        data["发生时间"] = pd.to_datetime(data["发生时间"], errors="coerce")
    if data["发生时间"].isna().any():
        raise ValueError("发生时间列存在无法解析的值，请检查原始数据或提供样例行。")

    # 只保留水流量 > 0，且先排序再差分更稳妥
    if "水流量" not in data.columns:
        raise KeyError("缺少列：水流量")
    if "开关机状态" not in data.columns:
        raise KeyError("缺少列：开关机状态")

    data = data[data["水流量"] > 0].sort_values("发生时间")

    # 划分事件编号
    d = data["发生时间"].diff() > threshold
    data["事件编号"] = d.cumsum().astype(int) + 1

    # 分组计算特征（用列表收集，替代 DataFrame.append）
    results = []
    dt = pd.Timedelta(seconds=2)

    for eid, g in data.groupby("事件编号", sort=True):
        g = g.sort_values("发生时间")

        # 用水事件时长（M）：tend - tstart + 2s
        tstart = g["发生时间"].min()
        tend = g["发生时间"].max()
        event_minutes = (dt + tend - tstart).total_seconds() / 60.0

        # 总用水量（L）
        total_liters = float(g["水流量"].sum())

        # 总用水时长（Min）：沿用你的首末半间隔修正
        tdiff = g["发生时间"].diff()
        if len(g) == 1:
            total_minutes = dt.total_seconds() / 60.0
        else:
            total_minutes = (
                tdiff.sum() - tdiff.iloc[1] / 2 - tdiff.iloc[-1] / 2
            ).total_seconds() / 60.0

        # 平均水流量（L/min），防零除
        avg_flow = total_liters / total_minutes if total_minutes > 0 else 0.0

        # 开关机切换次数：相邻状态变化次数（更直观稳健）
        onoff = g["开关机状态"].astype(str)
        switches = int(max((onoff != onoff.shift()).sum() - 1, 0))

        results.append({
            "事件编号": int(eid),
            "用水事件时长（M）": event_minutes,
            "开关机切换次数": switches,
            "总用水量（L）": total_liters,
            "总用水时长（Min）": total_minutes,
            "平均水流量（L/min）": avg_flow,
        })

    result = pd.DataFrame(results, columns=[
        "事件编号", "用水事件时长（M）", "开关机切换次数",
        "总用水量（L）", "总用水时长（Min）", "平均水流量（L/min）"
    ])

    result.to_excel(outputfile, index=False)
    print(f"写入完成：{outputfile}，事件数：{len(result)}")
if __name__ == "__main__":
    programmer_1()
    programmer_2()
    programmer_3()
    programmer_4()
"""
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
import joblib  # 直接导入 joblib，而不是从 sklearn.externals

# 读取数据
Xtrain = pd.read_excel('../tmp/sj_final.xlsx')
ytrain = pd.read_excel('../data/water_heater_log.xlsx')
test = pd.read_excel('../data/test_data.xlsx')
# 训练集测试集区分
x_train, x_test, y_train, y_test = Xtrain.iloc[:, 5:], test.iloc[:, 4:-1], \
    ytrain.iloc[:, -1], test.iloc[:, -1]

# 标准化
stdScaler = StandardScaler().fit(x_train)
x_stdtrain = stdScaler.transform(x_train)
x_stdtest = stdScaler.transform(x_test)


def programmer_4():
    """
    第四部分：神经网络模型训练
    构建并训练家用热水器用户行为识别模型
    """
    print("=== 第四部分：神经网络模型训练 ===")

    # 建立模型
    print("正在构建神经网络模型...")
    bpnn = MLPClassifier(
        hidden_layer_sizes=(17, 10),
        max_iter=200,
        solver='lbfgs',
        random_state=50
    )

    # 训练模型
    print("开始训练模型...")
    bpnn.fit(x_stdtrain, y_train)

    # 保存模型
    joblib.dump(bpnn, 'water_heater_nnet.m')

    # 输出模型信息
    print('模型训练完成！')
    print('构建的模型为：\n', bpnn)
    print(f'训练准确率: {bpnn.score(x_stdtrain, y_train):.4f}')
    print(f'测试准确率: {bpnn.score(x_stdtest, y_test):.4f}')

    return bpnn


# 执行第四部分
if __name__ == "__main__":
    model = programmer_4()
