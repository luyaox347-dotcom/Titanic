

# 📌 README.md

```markdown
# 🧠 Machine Learning Project (ANN / SVM)

本项目为课程作业，实现了基于多种机器学习与深度学习方法的多个任务，包括：

- Titanic 生存预测（二分类）
- 房价预测（回归）
- CIFAR-10 图像分类（多分类）

项目采用统一工程结构，支持不同算法在同一框架下复用数据处理流程。

---

## 📂 项目结构

```

ML_Project/
│
├── data/
│   ├── titanic/
│   │   ├── titanic_train.csv
│   │   └── titanic_test.csv
│   ├── house/
│   │   └── house_data.csv
│   ├── mnist/
│   └── cifar10/
│
├── src/
│   ├── data_preprocess.py
│   ├── KNN.py
│   ├── logistic_regression.py
│   ├── linear_regression.py
│   ├── SVM.py
│   ├── ANN_train.py
│   └── ANN_test.py
│
├── models/
│   ├── *.pkl / *.pth
│
├── results/
│   ├── loss_curve.png
│   ├── accuracy_curve.png
│   └── logs/
│
├── main.py
├── requirements.txt
└── README.md

````

---

## 🚀 功能说明

### 1️⃣ Titanic 生存预测（ANN）

- 输入：结构化乘客数据
- 输出：是否生存（0/1）
- 模型：多层感知机（ANN）
- 特点：
  - 训练与测试分离（train.py / test.py）
  - 模型持久化（.pth）
  - 输出 Accuracy & Loss 曲线

---

### 2️⃣ 房价预测（ANN 回归）

- 输入：房屋特征数据
- 输出：房价（连续值）
- 模型：ANN 回归模型
- 指标：
  - MSE Loss
  - Loss 曲线

---

### 3️⃣ CIFAR-10 图像分类（ANN）

- 输入：图像数据
- 输出：10 类分类结果
- 模型：全连接神经网络
- 输出：
  - 分类准确率
  - Loss 曲线

---

### 4️⃣ SVM / KNN / Logistic 等传统方法

- 支持多算法统一调用
- 可复用于不同数据集（如 MNIST / CIFAR10）

---

## ⚙️ 环境配置

建议使用 Conda：

```bash
conda create -n ml python=3.11
conda activate ml
pip install -r requirements.txt
````

或直接：

```bash
pip install numpy pandas matplotlib scikit-learn torch torchvision
```

---

## ▶️ 使用方法

### 🔹 训练模型（以 Titanic 为例）

```bash
python src/ANN_train.py
```

训练完成后模型将保存至：

```
models/titanic_ann.pth
```

---

### 🔹 测试模型

```bash
python src/ANN_test.py
```

输出：

* Accuracy
* Loss 曲线（保存在 results/）

---

### 🔹 统一入口（推荐）

```bash
python main.py --algo ann --data titanic --mode train
python main.py --algo ann --data titanic --mode test
```

---

## 📊 实验结果

| 任务      | 模型  | 指标             |
| ------- | --- | -------------- |
| Titanic | ANN | Accuracy ≈ XX% |
| House   | ANN | MSE ↓          |
| CIFAR10 | ANN | Accuracy ↑     |

（结果可在 results/ 目录查看）

---

## 📈 可视化

项目输出：

* 📉 Loss 曲线
* 📈 Accuracy 曲线

示例：

```
results/loss_curve.png
results/accuracy_curve.png
```

---

## 💡 项目特点

* ✅ 训练 / 测试完全分离
* ✅ 模块化设计（易扩展）
* ✅ 多算法统一框架
* ✅ 支持多数据集复用
* ✅ 结果可视化

---

## 📎 依赖

* Python 3.11
* PyTorch
* NumPy
* Pandas
* Matplotlib
* Scikit-learn

---

## 👤 作者

* Name: xxx
* Course: Machine Learning
* Date: 2026

---

## ⭐ 补充说明

本项目为课程实践项目，重点在于：

* 理解机器学习与神经网络流程
* 掌握工程化项目结构
* 实现模型训练、保存与加载
* 可视化训练过程

