# -*- coding: utf-8 -*-

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 读取UCI生物乳腺癌数据
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"
df = pd.read_csv(url,header=None)
X = df.iloc[:,2:]
y = df[1].map({"M":1,"B":0}) # M恶性=1，B良性=0

# 划分训练测试集
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
# 调包逻辑回归
model = LogisticRegression(max_iter=5000)
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
print("调包模型准确率：",accuracy_score(y_test,y_pred))