#!/usr/bin/env python
# coding: utf-8

# In[1]:


import argparse
import subprocess
import sys
import os


def run_house_prediction():
    # TODO: 填写 house_pridiction.py 路径
    path = r"/Users/luyaoxiao/Desktop/MachineLearning/house_pridiction.py"
    subprocess.run([sys.executable, path])


def run_knn():
    # TODO: 填写 KNN.py 路径
    path = r"/Users/luyaoxiao/Desktop/MachineLearning/KNN.py"
    subprocess.run([sys.executable, path])


def run_logistic_regression():
    # TODO: 填写 LogisticRegression.py 路径
    path = r"/Users/luyaoxiao/Desktop/MachineLearning/LogisticRegression.py"
    subprocess.run([sys.executable, path])


def run_logistic_cifar10():
    # TODO: 填写 cifar10.py 路径
    path = r"/Users/luyaoxiao/Desktop/MachineLearning/cifar10.py"
    subprocess.run([sys.executable, path])


def run_svm():
    # TODO: 填写 train-svm.py 和 test-svm.py 路径
    train_path = r"/Users/luyaoxiao/Desktop/MachineLearning/train.py"
    test_path = r"/Users/luyaoxiao/Desktop/MachineLearning/test.py"

    print("Training SVM...")
    subprocess.run([sys.executable, train_path])

    print("Testing SVM...")
    subprocess.run([sys.executable, test_path])


def main(args):

    # a. 线性回归房价预测
    if args.model == "linear":
        run_house_prediction()

    # b. KNN
    elif args.model == "knn":
        run_knn()

    # c. 逻辑回归
    elif args.model == "logistic":
        run_logistic_regression()

    # 逻辑回归 CIFAR10 二分类
    elif args.model == "logistic_cifar10":
        run_logistic_cifar10()

    # d. SVM
    elif args.model == "svm":
        run_svm()

    else:
        print("Unsupported model")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="linear | knn | logistic | logistic_cifar10 | svm"
    )

    args = parser.parse_args()

    main(args)


# In[ ]:




