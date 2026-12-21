# The Anatomy of Machine Learning  /  A neural network in NumPy

# 45A   Initialize and run the network
import numpy as np
from scipy.special import expit
X = np.array([[0,0],[0,1],[1,0],[1,1]],float)
y = np.array([[0],[1],[1],[0]])
rng = np.random.default_rng(4)
W = rng.normal(0,.5,(2,4))
V = rng.normal(0,.5,(4,1))
b, c = np.zeros(4), np.zeros(1)
def forward(X):
    h = np.tanh(X @ W + b)
    return h, expit(h @ V + c)
print(forward(X)[1].ravel().round(3))

# 45B   Train all seventeen parameters
for epoch in range(2000):
    h, p = forward(X)
    out = (p-y)/len(y)
    back = (out @ V.T)*(1-h*h)
    V -= 0.4 * h.T @ out
    c -= 0.4 * out.sum(axis=0)
    W -= 0.4 * X.T @ back
    b -= 0.4 * back.sum(axis=0)
probs = forward(X)[1].ravel()
print(probs.round(3))
print((probs >= .5).astype(int))

# 45X   Between the corners
for v in [0,.25,.5,.75,1]:
    value = forward(np.array([[0,v]]))[1].item()
    print(v, round(float(value), 4))
