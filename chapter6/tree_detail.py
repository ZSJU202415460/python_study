# Description: 该脚本用于加载并查看由 programmer_2() 函数生成并保存的决策树模型文件 tree.pkl 的详细信息
"""
# tree_detail.py
tree.pkl 是 programmer_2() 函数执行后生成的模型保存文件，核心作用是将训练好的决策树模型 “序列化” 存储到磁盘，方便后续直接加载使用（无需重新训练），关键信息如下：
文件格式：.pkl 是 Python 的 pickle 模块生成的二进制文件格式，可用于保存 Python 对象（如模型、字典、数组等）；
存储内容：这里存储的是训练完成的决策树模型（可能是 scikit-learn 中的 DecisionTreeClassifier 或 DecisionTreeRegressor 对象），包含模型的所有参数（如决策节点、特征阈值、分类规则、特征重要性等）；
核心用途：后续若需要用该决策树做预测或分析，直接加载 tree.pkl 即可，避免重复运行数据预处理和模型训练步骤，节省时间。
"""


# 1. 导入所需库（确保已安装 scikit-learn）
import joblib
from sklearn.tree import DecisionTreeClassifier  # 或 DecisionTreeRegressor，根据模型类型选择

# 2. 加载 tree.pkl 模型文件（替换为你的文件实际路径）
# 示例路径：D:\download\pythonproject\chapter6\tree.pkl
model = joblib.load("D:/download/pythonproject/chapter6/tmp/tree.pkl")

# 3. 验证加载结果（查看模型基本信息）
print("模型类型：", type(model))  # 输出模型类别（如 DecisionTreeClassifier）
print("模型核心参数：", model.get_params())  # 查看模型训练时的参数（如树深度、分裂准则等）
print("特征重要性：", model.feature_importances_)  # 查看特征重要性（与之前输出的数组对应）