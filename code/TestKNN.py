import numpy as np
from ModelSolveIrisKNN import knn_predict

# Một số bộ để test
# 5.8,2.7,5.1,1.9,2,virginica
# 6.8,3.2,5.9,2.3,2,virginica

labels=["Setosa","Versicolor","Virginica"]
T=np.array(input("Nhap vao bo du lieu").split(","),float)
print(labels[knn_predict(T)])
