#!/usr/bin/env python
# coding: utf-8

# In[3]:


import pandas as pd
import joblib
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

# 读取数据
train_path = "/Users/luyaoxiao/Desktop/logistics_regression_homework/titanic_train.csv"
df = pd.read_csv(train_path)

# 数据清洗
df = df.loc[:, ~df.columns.str.contains('zero')]
df = df.fillna(df.mean(numeric_only=True))

# 选择特征
features = ['Age', 'Fare', 'Pclass', 'sibsp', 'Parch']
X = df[features]
y = df['2urvived']

# 标准化（SVM 必须做）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 训练 SVM
model = SVC(kernel='rbf')
model.fit(X_scaled, y)

# 保存模型和 scaler
joblib.dump(model, "svm_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("训练完成，模型已保存")


# In[ ]:




