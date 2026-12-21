# The Anatomy of Machine Learning  /  Regularization

# 38A   Watch two coefficients share the load
import numpy as np
from sklearn.linear_model import Ridge
X = np.array([[1,1],[2,2.01],[3,3],[4,4.01]])
y = [2,4.1,6,8.1]
def weights(alpha):
    return Ridge(alpha=alpha).fit(X,y).coef_
print(weights(0).round(2))
print(weights(0.1).round(2))

# 38X   Turn up the penalty
for v in [0,0.001,0.1,10,100]:
    value = np.linalg.norm(weights(v))
    print(v, round(float(value), 4))
