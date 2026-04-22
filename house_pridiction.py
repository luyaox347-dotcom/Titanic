#!/usr/bin/env python
# coding: utf-8

# In[1]:


import seaborn as sns
import matplotlib.pyplot as plt

iris = sns.load_dataset("iris")

sns.boxplot(
    data=iris,
    x="species",
    y="petal_length"
)

plt.title("Box Plot of Petal Length by Species")
plt.show()


# In[2]:


import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing

def load_data():
    """加载加州房价数据集，只取前4个特征，保持与原作业类似"""
    housing = fetch_california_housing()
    X = housing.data[:, :4]   # 只取前4个特征
    y = housing.target
    return X, y

def add_bias(X):
    """增加偏置列"""
    ones = np.ones((X.shape[0], 1))
    return np.hstack([ones, X])

def normalize(X):
    """Z-score归一化，返回归一化后的X以及均值和标准差（可选）"""
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std[std == 0] = 1
    X_norm = (X - mean) / std
    return X_norm, mean, std

def least_squares(X, y):
    """
    最小二乘法求解
    β = (XᵀX)⁻¹ Xᵀ y
    """
    # 使用正规方程，np.linalg.pinv 处理可能不可逆的情况
    beta = np.linalg.pinv(X.T @ X) @ X.T @ y
    return beta

def plot_prediction(y_true, y_pred):
    """绘制真实值与预测值的散点图，并添加对角线"""
    plt.figure()
    plt.scatter(y_true, y_pred, alpha=0.6, s=10)
    plt.xlabel("True Price (in $100,000)")
    plt.ylabel("Predicted Price (in $100,000)")
    plt.title("Least Squares Prediction")

    # 对角线
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label="Perfect Fit")
    plt.legend()
    plt.show()

def main():
    # 加载数据
    X, y = load_data()
    print(f"原始数据形状: X={X.shape}, y={y.shape}")

    # 归一化
    X_norm, _, _ = normalize(X)

    # 添加偏置列
    X = add_bias(X_norm)
    print(f"添加偏置后 X 形状: {X.shape}")

    # 最小二乘求解
    beta = least_squares(X, y)
    print("最小二乘参数 β：", beta)

    # 预测
    y_pred = X @ beta

    # 计算误差指标
    mse = np.mean((y - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y - y_pred))
    print(f"MSE: {mse:.6f}, RMSE: {rmse:.6f}, MAE: {mae:.6f}")

    # 绘图
    plot_prediction(y, y_pred)

if __name__ == "__main__":
    main()


# In[3]:


import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing

def load_data():
    """加载加州房价数据集，只取前4个特征"""
    housing = fetch_california_housing()
    X = housing.data[:, :4]
    y = housing.target
    return X, y

def add_bias(X):
    ones = np.ones((X.shape[0], 1))
    return np.hstack([ones, X])

def normalize(X):
    """Z-score归一化"""
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std[std == 0] = 1
    X_norm = (X - mean) / std
    return X_norm, mean, std

def compute_loss(X, y, beta):
    """均方误差"""
    pred = X @ beta
    return np.mean((pred - y) ** 2)

def plot_loss(loss_dict):
    """
    loss_dict = {
        "BGD": [...],
        "SGD": [...],
        "Mini-batch": [...]
    }
    """
    plt.figure(figsize=(8, 5))
    for name, losses in loss_dict.items():
        plt.plot(losses, label=name)
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.title("Loss Curve Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def plot_prediction(y_true, y_pred, title):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.6, s=10)
    plt.xlabel("True Price (in $100,000)")
    plt.ylabel("Predicted Price (in $100,000)")
    plt.title(title)

    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label="Perfect Fit")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

# =========================
# 1️⃣ 批量梯度下降 (BGD)
# =========================
def batch_gradient_descent(X, y, lr=1e-2, epochs=200):
    """学习率调大，因为归一化后特征尺度相近"""
    beta = np.zeros(X.shape[1])
    loss_history = []
    n = X.shape[0]

    for epoch in range(epochs):
        grad = (2 / n) * X.T @ (X @ beta - y)
        beta = beta - lr * grad

        loss = compute_loss(X, y, beta)
        loss_history.append(loss)

    return beta, loss_history

# =========================
# 2️⃣ 随机梯度下降 (SGD)
# =========================
def stochastic_gradient_descent(X, y, lr=1e-2, epochs=50):
    beta = np.zeros(X.shape[1])
    n = X.shape[0]
    loss_history = []

    for epoch in range(epochs):
        # 每个 epoch 随机打乱顺序，使收敛更稳定
        indices = np.random.permutation(n)
        X_shuffled = X[indices]
        y_shuffled = y[indices]

        for i in range(n):
            xi = X_shuffled[i]
            yi = y_shuffled[i]
            grad = 2 * xi * (xi @ beta - yi)
            beta = beta - lr * grad

        loss_history.append(compute_loss(X, y, beta))

    return beta, loss_history

# =========================
# 3️⃣ 小批量梯度下降 (Mini-batch GD)
# =========================
def mini_batch_gradient_descent(X, y, lr=1e-2, epochs=100, batch_size=32):
    beta = np.zeros(X.shape[1])
    n = X.shape[0]
    loss_history = []

    for epoch in range(epochs):
        indices = np.random.permutation(n)
        X_shuffled = X[indices]
        y_shuffled = y[indices]

        for i in range(0, n, batch_size):
            X_batch = X_shuffled[i:i+batch_size]
            y_batch = y_shuffled[i:i+batch_size]
            m = X_batch.shape[0]
            grad = (2 / m) * X_batch.T @ (X_batch @ beta - y_batch)
            beta = beta - lr * grad

        loss_history.append(compute_loss(X, y, beta))

    return beta, loss_history

def compute_metrics(y_true, y_pred):
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    return mse, rmse, mae

def main():
    # 加载数据
    X, y = load_data()
    print(f"原始数据形状: X={X.shape}, y={y.shape}")

    # 归一化
    X_norm, _, _ = normalize(X)

    # 添加偏置列
    X = add_bias(X_norm)
    print(f"添加偏置后 X 形状: {X.shape}")

    loss_dict = {}

    print("\n=== 批量梯度下降 (BGD) ===")
    beta_bgd, loss_bgd = batch_gradient_descent(X, y)
    loss_dict["BGD"] = loss_bgd
    print(f"BGD 最终 loss: {loss_bgd[-1]:.6f}")

    print("\n=== 随机梯度下降 (SGD) ===")
    beta_sgd, loss_sgd = stochastic_gradient_descent(X, y)
    loss_dict["SGD"] = loss_sgd
    print(f"SGD 最终 loss: {loss_sgd[-1]:.6f}")

    print("\n=== 小批量梯度下降 (Mini-batch) ===")
    beta_mgd, loss_mgd = mini_batch_gradient_descent(X, y)
    loss_dict["Mini-batch"] = loss_mgd
    print(f"Mini-batch 最终 loss: {loss_mgd[-1]:.6f}")

    # 绘制损失曲线对比
    plot_loss(loss_dict)

    # 绘制预测结果对比
    plot_prediction(y, X @ beta_bgd, "BGD Prediction")
    plot_prediction(y, X @ beta_sgd, "SGD Prediction")
    plot_prediction(y, X @ beta_mgd, "Mini-batch Prediction")

    # 计算并打印误差指标
    print("\n===== 误差指标对比 =====")
    for name, beta in [("BGD", beta_bgd), ("SGD", beta_sgd), ("Mini-batch", beta_mgd)]:
        y_pred = X @ beta
        mse, rmse, mae = compute_metrics(y, y_pred)
        print(f"{name:10s}: MSE={mse:.6f}, RMSE={rmse:.6f}, MAE={mae:.6f}")

if __name__ == "__main__":
    main()
    


# In[ ]:




