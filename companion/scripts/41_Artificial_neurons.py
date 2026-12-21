# The Anatomy of Machine Learning  /  Artificial neurons

# 41A   Make a threshold unit
import numpy as np
X = np.array([[0,0],[1,0],[0,1],[1,1]])
w = np.array([1.,1.])
def fire(b):
    return (X @ w + b > 0).astype(int)
print(fire(-0.5))
print(fire(-1.5))

# 41X   Can a bias solve XOR?
for v in [-2,-1.5,-0.5,0,0.5]:
    value = (fire(v)!=[0,1,1,0]).sum()
    print(v, round(float(value), 4))
