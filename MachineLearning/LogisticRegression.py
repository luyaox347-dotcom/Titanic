#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd

# 把你复制的 train 文件路径粘贴到引号里面 ↓↓↓
train_path = "/Users/luyaoxiao/Desktop/logistics_regression_homework/titanic_train.csv"

# 把你复制的 test 文件路径粘贴到引号里面 ↓↓↓
test_path = "/Users/luyaoxiao/Desktop/logistics_regression_homework/titanic_test.csv"


train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print(train_df.head())
print(test_df.head())


# In[3]:


# 删除所有 zero 列
train_df = train_df.loc[:, ~train_df.columns.str.contains('zero')]
test_df = test_df.loc[:, ~test_df.columns.str.contains('zero')]

# one-hot 编码 Sex 和 Embarked
train_df = pd.get_dummies(train_df, columns=['Sex', 'Embarked'])
test_df = pd.get_dummies(test_df, columns=['Sex', 'Embarked'])

# 缺失值填充
train_df = train_df.fillna(train_df.mean(numeric_only=True))
test_df = test_df.fillna(test_df.mean(numeric_only=True))


# In[4]:


# 最后一列是标签 survived
X_train = train_df.iloc[:, :-1]
y_train = train_df.iloc[:, -1]

X_test = test_df.iloc[:, :-1]
y_test = test_df.iloc[:, -1]


# In[5]:


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# In[6]:


from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print("测试集准确率:", acc)


# In[ ]:




