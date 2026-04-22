#!/usr/bin/env python
# coding: utf-8

# In[2]:


import os
import numpy as np
from PIL import Image

# 修改为你的路径
train_dir = "/Users/luyaoxiao/Desktop/cifar10_images/train"
test_dir = "/Users/luyaoxiao/Desktop/cifar10_images/test"

classes = sorted(os.listdir(train_dir))
class_to_idx = {cls: i for i, cls in enumerate(classes)}

print(class_to_idx)


# In[5]:


def load_cifar_from_folder(folder):
    X = []
    y = []
    
    for cls in sorted(os.listdir(folder)):
        cls_path = os.path.join(folder, cls)
        
        # 只处理文件夹
        if not os.path.isdir(cls_path):
            continue
        
        label = class_to_idx[cls]
        
        for img_name in os.listdir(cls_path):
            img_path = os.path.join(cls_path, img_name)
            
            if not img_path.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            
            img = Image.open(img_path).convert("RGB")
            img = img.resize((32,32))
            img = np.array(img)
            
            X.append(img)
            y.append(label)
    
    return np.array(X), np.array(y)


# In[6]:


print(os.listdir(test_dir))


# In[7]:


X_train, y_train = load_cifar_from_folder(train_dir)
X_test, y_test = load_cifar_from_folder(test_dir)

print("训练集:", X_train.shape)
print("测试集:", X_test.shape)


# In[8]:


X_train_flat = X_train.reshape(len(X_train), -1)
X_test_flat = X_test.reshape(len(X_test), -1)

print(X_train_flat.shape)


# In[9]:


from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_flat, y_train)

acc_raw = knn.score(X_test_flat, y_test)
print("Raw pixel KNN accuracy:", acc_raw)


# In[10]:


from skimage.feature import hog
from skimage.color import rgb2gray

def extract_hog_features(X):
    features = []
    
    for img in X:
        gray = rgb2gray(img)
        
        feat = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8,8),
            cells_per_block=(2,2),
            block_norm='L2'
        )
        
        features.append(feat)
    
    return np.array(features)


# In[11]:


X_train_hog = extract_hog_features(X_train)
X_test_hog = extract_hog_features(X_test)

print(X_train_hog.shape)


# In[12]:


from sklearn.decomposition import PCA

pca = PCA(n_components=100)   # 可调 50 / 100 / 200

X_train_hog_pca = pca.fit_transform(X_train_hog)
X_test_hog_pca = pca.transform(X_test_hog)


# In[13]:


knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_hog_pca, y_train)

acc_hog = knn.score(X_test_hog_pca, y_test)
print("HOG + KNN accuracy:", acc_hog)


# In[14]:


print("============结果对比============")
print("Raw pixel accuracy :", acc_raw)
print("HOG + PCA accuracy:", acc_hog)


# In[ ]:




