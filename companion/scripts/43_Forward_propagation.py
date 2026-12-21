# The Anatomy of Machine Learning  /  Forward propagation

# 43A   Trace one row
import numpy as np
from scipy.special import expit
W = np.array([[1.,-1.],[1.,1.]])
V = np.array([0.5,2.])
def run(x):
    h = np.maximum(0, x @ W)
    return h, h @ V
h,z = run(np.array([2.,1.]))
print(h, z, round(expit(z),3))

# 43X   Wake the second unit
for v in [0,1,2,3,4]:
    value = run(np.array([2.,v]))[1]
    print(v, round(float(value), 4))
