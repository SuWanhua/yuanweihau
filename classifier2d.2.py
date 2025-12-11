import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# 加载Iris数据集
iris = load_iris()
X = iris.data[:, 1:4]  # 选择三个特征（sepal width, petal length, petal width）
y = iris.target
y = (y != 0).astype(int)  # 将数据集简化为两分类问题（Setosa vs Others）

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 训练逻辑回归模型
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# 创建3D网格
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
z_min, z_max = X[:, 2].min() - 1, X[:, 2].max() + 1

xx, yy = np.meshgrid(np.linspace(x_min, x_max, 50), np.linspace(y_min, y_max, 50))
zz = np.linspace(z_min, z_max, 50)

# 创建3D图
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# 绘制数据点
scatter = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y, cmap='viridis', edgecolor='k')

# 绘制决策边界
for z in zz:
    zz_grid = np.full_like(xx, z)  # 为每个z值创建一个平面网格
    grid_points = np.c_[xx.ravel(), yy.ravel(), zz_grid.ravel()]
    decision_boundary = model.predict(grid_points).reshape(xx.shape)
    
    # 绘制决策边界
    ax.contour(xx, yy, decision_boundary, offset=z, colors='pink', linestyles='dashed')

# 设置标签和标题
ax.set_xlabel('X1')
ax.set_ylabel('X2')
ax.set_zlabel('X3')
ax.set_title('3D Decision Boundary')

# 添加图例
legend1 = ax.legend(*scatter.legend_elements(), title="Classes")
ax.add_artist(legend1)

plt.show()