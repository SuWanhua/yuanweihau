from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # 修改部分：导入3D绘图工具

# 加载Iris数据集
iris = load_iris()
X = iris.data[:, 1:4]  # 修改部分：选择三个特征进行3D可视化
y = iris.target

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 训练逻辑回归模型
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# 创建3D网格
xx, yy, zz = np.meshgrid(np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 50),
                         np.linspace(X[:, 1].min() - 1, X[:, 1].max() + 1, 50),
                         np.linspace(X[:, 2].min() - 1, X[:, 2].max() + 1, 50))  # 修改部分：创建3D网格

# 预测3D网格上的概率
grid_points = np.c_[xx.ravel(), yy.ravel(), zz.ravel()]
probs = model.predict_proba(grid_points)
probs = probs.reshape(xx.shape[0], xx.shape[1], xx.shape[2], 3)  # 修改部分：调整概率形状

# 创建3D图形
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')  # 修改部分：创建3D子图

# 选择一个类别进行可视化（例如类别0）
class_prob = probs[:, :, :, 0]  # 类别0的概率
cmap = plt.cm.viridis  # 使用默认颜色映射

# 绘制3D概率图
surf = ax.plot_surface(xx[0, :, :], yy[:, 0, :], class_prob[:, :, 0], cmap=cmap, alpha=0.7)  # 修改部分：绘制3D表面图

# 绘制数据点
scatter = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y, cmap=plt.cm.viridis, edgecolor='k', s=50)  # 修改部分：绘制3D散点图

# 添加颜色条
fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)  # 修改部分：添加颜色条

# 设置标题和标签
ax.set_title('3D Probability Map for Class 0')
ax.set_xlabel('Sepal Width')
ax.set_ylabel('Petal Length')
ax.set_zlabel('Petal Width')  # 修改部分：设置Z轴标签

plt.show()