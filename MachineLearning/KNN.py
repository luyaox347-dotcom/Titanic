#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd

# 粘贴你的路径
train_path = "/Users/luyaoxiao/Desktop/logistics_regression_homework/titanic_train.csv"
test_path = "/Users/luyaoxiao/Desktop/logistics_regression_homework/titanic_test.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print(train_df.head())


# In[2]:


# 删除 zero 列
train_df = train_df.loc[:, ~train_df.columns.str.contains('zero')]
test_df = test_df.loc[:, ~test_df.columns.str.contains('zero')]

# one-hot
train_df = pd.get_dummies(train_df, columns=['Sex', 'Embarked'])
test_df = pd.get_dummies(test_df, columns=['Sex', 'Embarked'])

# 填补缺失值
train_df = train_df.fillna(train_df.mean(numeric_only=True))
test_df = test_df.fillna(test_df.mean(numeric_only=True))


# In[3]:


X_train = train_df.drop(columns=['2urvived']).values
y_train = train_df['2urvived'].values

X_test = test_df.drop(columns=['2urvived']).values
y_test = test_df['2urvived'].values


# In[4]:


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# In[5]:


import numpy as np

def knn_predict(X_train, y_train, X_test, k):
    dists = np.sqrt(
        np.sum((X_test[:, np.newaxis] - X_train)**2, axis=2)
    )
    
    nearest = np.argsort(dists, axis=1)[:, :k]
    nearest_labels = y_train[nearest]
    
    y_pred = np.round(np.mean(nearest_labels, axis=1)).astype(int)
    
    return y_pred


# In[6]:


accuracies = []

for k in range(3, 11):
    y_pred = knn_predict(X_train, y_train, X_test, k)
    acc = np.mean(y_pred == y_test)
    accuracies.append(acc)
    print(f"k={k}, accuracy={acc:.4f}")


# In[7]:


best_k = np.argmax(accuracies) + 3
print("最佳 k =", best_k)
print("最高准确率 =", max(accuracies))


# In[8]:


import matplotlib.pyplot as plt

plt.plot(range(3,11), accuracies, marker='o')
plt.xlabel("k")
plt.ylabel("Accuracy")
plt.title("KNN Accuracy vs k")
plt.show()


# In[ ]:




