import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

df=pd.read_csv("data/iris.csv")
X,y=df.iloc[:,:4],df["nhan"]




X_tr, X_te, y_tr, y_te = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


scaler = StandardScaler()

X_tr = scaler.fit_transform(X_tr)
X_te = scaler.transform(X_te)


def knn_predict(x, k=5):

    d = np.sqrt(((X_tr - x) ** 2).sum(axis=1))

    idx = np.argsort(d)[:k]

    labels = y_tr.iloc[idx]

    prediction = np.bincount(labels).argmax()

    return prediction


pred_knn = np.array([
    knn_predict(x, k=5)
    for x in X_te
])


accuracy_knn = (pred_knn == y_te).mean()

print("KNN Accuracy:", round(accuracy_knn, 3))
print(knn_predict(np.array([5.1,3.5,1.4,0.2])))