import numpy as np
from ModelSolveIrisByMLP import W2,W1,b1,b2,sigmoid,softmax

# một số bộ để test
# 5.8,2.7,5.1,1.9,2,virginica




labels=["Setosa","Versicolor","Virginica"]
T=np.array(input("Nhập vào bộ dữ liệu").split(","),float)
h=sigmoid(T@W1+b1)
p=softmax(h@W2+b2)

print(labels[(np.argmax(p))])
