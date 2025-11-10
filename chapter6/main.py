#-*- coding: utf-8 -*-
# pylint: disable=E1101
from random import shuffle

import matplotlib.pyplot as plt
import pandas as pd
from tensorflow.keras.layers import Activation, Dense # from keras.layers.core import Activation, Dense
from tensorflow.keras.models import Sequential # from keras.models import Sequential
from scipy.interpolate import lagrange
import joblib  # 替代原来的 from sklearn.externals import joblib
from sklearn.metrics import confusion_matrix, roc_curve
from sklearn.tree import DecisionTreeClassifier
"""
cm_plot-->自定义混淆矩阵可视化
programmer_1-->使用拉格朗日插值法进行插值
programmer_2-->构建CART决策树模型，进行预测给出训练结果，并且绘制ROC曲线
programmer_3-->使用神经网络模型，进行预测给出训练结果，并且绘制ROC曲线
"""

def cm_plot(y, yp):
    cm = confusion_matrix(y, yp)

    plt.matshow(cm, cmap=plt.cm.Greens)
    plt.colorbar()

    for x in range(len(cm)):
        for y in range(len(cm)):
            plt.annotate(
                cm[x, y],
                xy=(x, y),
                horizontalalignment='center',
                verticalalignment='center')

    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    return plt


def programmer_1():
    inputfile = 'data/missing_data.xls'
    outputfile = 'tmp/missing_data_processed.xls'

    # 尝试不同的引擎读取Excel文件
    try:
        data = pd.read_excel(inputfile, header=None, engine='xlrd')
    except:
        try:
            data = pd.read_excel(inputfile, header=None, engine='openpyxl')
        except Exception as e:
            print(f"读取Excel文件失败: {e}")
            return

    # 自定义列向量插值函数
    def ployinterp_column(s, n, k=5):
        left = max(0, n - k)
        right = min(len(s) - 1, n + k)
        y = s[[x for x in range(left, right + 1) if x != n]]
        y = y[y.notnull()]
        if len(y) == 0:
            return 0
        return lagrange(y.index, list(y))(n)

    # 插值处理
    for i in data.columns:
        for j in range(len(data)):
            if data[i].isnull().iloc[j]:
                data.loc[j, i] = ployinterp_column(data[i], j)

    # 确保输出目录存在
    import os
    if not os.path.exists('tmp'):
        os.makedirs('tmp')

    # 尝试不同的保存方式
    try:
        # 尝试使用xlwt引擎
        data.to_excel(outputfile, header=None, index=False, engine='xlwt')
        print(f"数据已成功保存为 {outputfile}")
    except Exception as e:
        print(f"使用xlwt保存失败: {e}")
        try:
            # 尝试使用openpyxl保存为xlsx格式
            xlsx_output = outputfile.replace('.xls', '.xlsx')
            data.to_excel(xlsx_output, header=None, index=False, engine='openpyxl')
            print(f"数据已保存为 {xlsx_output}")
        except Exception as e2:
            print(f"使用openpyxl保存失败: {e2}")
            try:
                # 最后尝试保存为CSV格式
                csv_output = outputfile.replace('.xls', '.csv')
                data.to_csv(csv_output, header=None, index=False)
                print(f"数据已保存为 {csv_output}")
            except Exception as e3:
                print(f"所有保存方式都失败: {e3}")


def programmer_2():
    datafile = 'data/model.xls'
    data = pd.read_excel(datafile)
    data = data.values # 替代data = data.as_matrix()
    shuffle(data)  # 随机打乱数据

    # 设置训练数据比8:2
    p = 0.8
    train = data[:int(len(data) * p), :]
    test = data[int(len(data) * p):, :]

    # 构建CART决策树模型
    treefile = 'tmp/tree.pkl'
    tree = DecisionTreeClassifier()
    tree.fit(train[:, :3], train[:, 3])

    joblib.dump(tree, treefile)

    cm_plot(train[:, 3], tree.predict(train[:, :3])).show()  # 显示混淆矩阵可视化结果
    # 注意到Scikit-Learn使用predict方法直接给出预测结果。

    fpr, tpr, thresholds = roc_curve(
        test[:, 3], tree.predict_proba(test[:, :3])[:, 1], pos_label=1)
    plt.plot(fpr, tpr, linewidth=2, label='ROC of CART', color='green')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    # 设定边界范围
    plt.ylim(0, 1.05)
    plt.xlim(0, 1.05)
    plt.legend(loc=4)
    plt.show()
    print(thresholds)


def programmer_3():
    datafile = 'data/model.xls'
    data = pd.read_excel(datafile)
    data = data.values # 替代 data.as_matrix()
    shuffle(data)

    p = 0.8
    train = data[:int(len(data) * p), :]
    test = data[int(len(data) * p):, :]

    # 构建LM神经网络模型
    netfile = 'tmp/net.weights.h5'

    net = Sequential()  # 建立神经网络
    #    net.add(Dense(input_dim = 3, units = 10))
    # 添加输入层（3节点）到隐藏层（10节点）的连接
    net.add(Dense(10, input_dim=3))  # 第一层用 input_dim # 替代net.add(Dense(10, input_shape=(3, )))
    net.add(Activation('relu'))  # 隐藏层使用relu激活函数
    #    net.add(Dense(input_dim = 10, units = 1))
    #添加隐藏层（10节点）到输出层（1节点）的连接
    net.add(Dense(1))  # 后续层不需要指定输入维度 替代 net.add(Dense(1, input_shape=(10, )))
    net.add(Activation('sigmoid'))  # 输出层使用sigmoid激活函数
    net.compile(
        loss='binary_crossentropy',
        optimizer='adam')

    net.fit(train[:, :3], train[:, 3], epochs=100, batch_size=1)
    net.save_weights(netfile)

    predict_result = (net.predict(train[:, :3]) > 0.5).astype("int32").reshape(len(train))
    # 替代predict_result = net.predict_classes(train[:, :3]).reshape(len(train))  # 预测结果变形
    '''这里要提醒的是，keras用predict给出预测概率，predict_classes才是给出预测类别，而且两者的预测结果都是n x 1维数组，而不是通常的 1 x n'''

    cm_plot(train[:, 3], predict_result).show()

    predict_result = net.predict(test[:, :3]).reshape(len(test))
    fpr, tpr, thresholds = roc_curve(test[:, 3], predict_result, pos_label=1)
    plt.plot(fpr, tpr, linewidth=2, label='ROC of LM')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.ylim(0, 1.05)
    plt.xlim(0, 1.05)
    plt.legend(loc=4)
    plt.show()
    print(thresholds)


""" 源代码通过注释来逐个运行程序
if __name__ == "__main__":
    # programmer_1() # 取消注释以运行插值程序
    # programmer_2() # 取消注释以运行决策树程序
    programmer_3() # 取消注释以运行神经网络程序
    pass
"""

"""# 修改后通过通过添加用户交互菜单选择运行程序
if __name__ == "__main__":
    print("请选择要运行的程序：")
    print("1 - 拉格朗日插值（programmer_1）")
    print("2 - CART决策树（programmer_2）")
    print("3 - 神经网络（programmer_3）")

    choice = input("请输入选择 (1/2/3): ")

    if choice == '1':
        programmer_1()
    elif choice == '2':
        programmer_2()
    elif choice == '3':
        programmer_3()
    else:
        print("无效选择")
"""# 进一步修改为循环菜单，允许多次选择运行不同程序，直到用户选择退出
if __name__ == "__main__":
    while True:
        print("\n" + "=" * 50)
        print("请选择要运行的程序：")
        print("1 - 拉格朗日插值（programmer_1）")
        print("2 - CART决策树（programmer_2）")
        print("3 - 神经网络（programmer_3）")
        print("0 - 退出程序")
        print("=" * 50)

        choice = input("请输入选择 (0/1/2/3): ")

        if choice == '0':
            print("程序已退出，感谢使用！")
            break  # 退出循环，结束程序
        elif choice == '1':
            print("正在运行拉格朗日插值程序...")
            programmer_1()
            print("拉格朗日插值程序运行完成！")
        elif choice == '2':
            print("正在运行CART决策树程序...")
            programmer_2()
            print("CART决策树程序运行完成！")
        elif choice == '3':
            print("正在运行神经网络程序...")
            programmer_3()
            print("神经网络程序运行完成！")
        else:
            print("无效选择，请重新输入！")

