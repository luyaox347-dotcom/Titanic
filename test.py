#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import joblib
from sklearn.metrics import accuracy_score

# 读取测试数据
test_path = "/Users/luyaoxiao/Desktop/logistics_regression_homework/titanic_test.csv"
df = pd.read_csv(test_path)

# 数据清洗
df = df.loc[:, ~df.columns.str.contains('zero')]
df = df.fillna(df.mean(numeric_only=True))

# 特征
features = ['Age', 'Fare', 'Pclass', 'sibsp', 'Parch']
X = df[features]
y = df['2urvived']

# 加载模型
model = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")

# 标准化（用训练时的 scaler）
X_scaled = scaler.transform(X)

# 预测
y_pred = model.predict(X_scaled)

# 计算准确率
acc = accuracy_score(y, y_pred)
print("测试集准确率:", acc)


# In[ ]:




