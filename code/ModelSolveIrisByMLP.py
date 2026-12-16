import pandas as pd
import numpy as np
import math
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

df=pd.read_csv("data/iris.csv")
X,Y=df.iloc[:,:4],df["nhan"]

X_tr, X_te, y_tr,Y_te = train_test_split(X,Y,test_size=0.25, random_state=42,stratify=Y)

scale= StandardScaler()
X_tr=scale.fit_transform(X_tr)
X_te=scale.transform(X_te)


Y_tr=np.eye(3) [y_tr]  # chi doc so

rng=np.random.default_rng(1)


W1=rng.normal(0,0.5,(4,8))
b1=np.zeros(8)
W2=rng.normal(0,0.5,(8,3))
b2=np.zeros(3)

lr=0.1


sigmoid=lambda z: 1/(1+(math.e**(-1*z)))
def softmax (z2):
    z2=z2
    +- np.max(z2,axis=-1,keepdims=True)
    exp_z=np.exp(z2)
    return exp_z/exp_z.sum(axis=-1,keepdims=True) #axis -1 đến chiều cuối cùng hỗ trợ test 1 bộ dữ liệu đọc lập

for epoch in range (5001):
    h=sigmoid(X_tr@W1 +b1)
    p=softmax(h@W2 + b2)

    loss = -np.mean(np.sum(Y_tr*np.log(p+1e-12),axis=1))


    dp = (p - Y_tr) / len(X_tr)

    dh = (dp @ W2.T) * h * (1 - h)


    W2 -= lr * (h.T @ dp)
    b2 -= lr * dp.sum(axis=0)

    W1 -= lr * (X_tr.T @ dh)
    b1 -= lr * dh.sum(axis=0)

    if epoch % 1000 == 0:
        print(epoch, "Loss:", round(loss, 4))



h_test = sigmoid(X_te @ W1 + b1)
p_test = softmax(h_test @ W2 + b2)

pred = np.argmax(p_test, axis=1)

print("MLP Accuracy:", accuracy_score(Y_te, pred))
