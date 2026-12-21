# The Anatomy of Machine Learning  /  Scaling and normalization

# 18A   Change units before measuring
import numpy as np
from sklearn.preprocessing import StandardScaler
X = np.array([[11,1100],[20,1001]], dtype=float)
q = np.array([[10,1000]])
scaler = StandardScaler().fit(X)
gap = scaler.transform(X) - scaler.transform(q)
print(scaler.mean_, scaler.scale_)
print(np.linalg.norm(gap, axis=1).round(2))

# 18X   A unit conversion contest
for v in [1,0.1,0.01,0.001]:
    value = np.linalg.norm((X[0]-q[0])*[1,v])
    print(v, round(float(value), 4))
