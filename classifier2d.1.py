from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, KBinsDiscretizer
from sklearn.pipeline import make_pipeline
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# 加载Iris数据集
iris = load_iris()
X = iris.data[:, 2:]  # 选择后两个特征进行可视化
y = iris.target

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 定义多个分类器
classifiers = {
    "Logistic Regression (RBF)": make_pipeline(StandardScaler(), SVC(probability=True)),
    "Gradient Boosting": GradientBoostingClassifier(),
    "Logistic Regression (Binned)": make_pipeline(KBinsDiscretizer(n_bins=10), LogisticRegression(max_iter=200)),
    "Logistic Regression (Spline)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=200))
}

# 可视化决策边界
xx, yy = np.meshgrid(np.arange(X[:, 0].min() - 1, X[:, 0].max() + 1, 0.1),
                     np.arange(X[:, 1].min() - 1, X[:, 1].max() + 1, 0.1))

# 设置每个类别的固定颜色
class_colors = ['yellow', 'green', 'blue']  # 自定义颜色：黄、绿、蓝

# 创建图形，画决策边界图 + 概率图
fig, axs = plt.subplots(len(classifiers), 5, figsize=(20, 15))  # 调整为更紧凑的布局

for idx, (name, clf) in enumerate(classifiers.items()):
    clf.fit(X_train, y_train)  # 训练分类器
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    # **1. 整体决策边界图**
    axs[idx, 0].imshow(Z, extent=(xx.min(), xx.max(), yy.min(), yy.max()), origin='lower',
                       cmap=plt.cm.colors.ListedColormap(class_colors), alpha=0.6)
    axs[idx, 0].scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', marker='o', s=50, cmap=mcolors.ListedColormap(class_colors))
    axs[idx, 0].set_title('Overall Decision Boundaries', fontsize=10)
    axs[idx, 0].set_xlabel('Petal Length', fontsize=8)
    axs[idx, 0].set_ylabel('Petal Width', fontsize=8)

    # **2, 3, 4. 每一类的概率图**
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(np.c_[xx.ravel(), yy.ravel()])
        probs = probs.reshape(xx.shape[0], xx.shape[1], 3)  # reshape to (height, width, classes)
        for i, class_prob in enumerate(probs.transpose(2, 0, 1)):
            ax = axs[idx, i + 1]
            cmap = mcolors.LinearSegmentedColormap.from_list(
                f'class_{i}_colormap', ['white', class_colors[i]], N=256)
            contour = ax.contourf(xx, yy, class_prob, alpha=0.7, cmap=cmap)
            fig.colorbar(contour, ax=ax)
            ax.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', marker='o', s=50, cmap=mcolors.ListedColormap(class_colors), alpha=1)
            ax.set_title(f'Class {i}', fontsize=10)
          

        # **5. 最大类别概率图**
        max_prob = np.max(probs, axis=2)  # 计算每个位置的最大类别概率
        ax = axs[idx, 4]
        cmap = plt.cm.viridis  # 使用默认颜色映射
        contour = ax.contourf(xx, yy, max_prob, alpha=0.7, cmap=cmap)
        fig.colorbar(contour, ax=ax)
        ax.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', marker='o', s=50, cmap=mcolors.ListedColormap(class_colors), alpha=1)
        ax.set_title('Max Class ', fontsize=10)
       
    else:
        for i in range(1, 5):
            axs[idx, i].set_title('Probability not supported', fontsize=10)
            axs[idx, i].set_xlabel('Petal Length', fontsize=8)
            axs[idx, i].set_ylabel('Petal Width', fontsize=8)

    # 添加分类器名称到侧边
    axs[idx, 0].text(-0.35, 0.5, name, fontsize=8, ha='center', va='center', rotation=90, transform=axs[idx, 0].transAxes)

# 调整布局
plt.tight_layout(pad=2.0)  # 增加pad参数以提供更多空间
plt.show()