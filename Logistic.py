# -*- coding: utf-8 -*-


import numpy as np
import pandas as pd

# sigmoid
def sigmoid(z):
    return 1/(1+np.exp(-z))

# 手写逻辑回归类
class MyLogistic:
    def __init__(self,lr=0.0001,epoch=10000):
        self.lr = lr
        self.epoch = epoch
        self.w = None
        self.b = None
    def fit(self,X,y):
        n_sample,n_feat = X.shape
        self.w = np.zeros(n_feat)
        self.b = 0
        # 梯度下降迭代
        for _ in range(self.epoch):
            z = X @ self.w + self.b
            pred = sigmoid(z)
            dw = (1/n_sample)*X.T @ (pred-y)
            db = (1/n_sample)*np.sum(pred-y)
            self.w -= self.lr*dw
            self.b -= self.lr*db
    def predict(self,X):
        p = sigmoid(X@self.w+self.b)
        return (p>0.5).astype(int)

# 加载生物数据
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"
df = pd.read_csv(url,header=None)
X = df.iloc[:,2:].values
y = df[1].map({"M":1,"B":0}).values

from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# 运行手写底层模型
my_model = MyLogistic(lr=1e-4,epoch=15000)
my_model.fit(X_train,y_train)
pred = my_model.predict(X_test)
acc = np.sum(pred==y_test)/len(y_test)
print("手写底层代码准确率：",acc)