# The Anatomy of Machine Learning  /  Weights, biases and activations

# 42A   Compare the same five inputs
import numpy as np
from scipy.special import expit
z = np.array([-6.,-1.,0.,1.,6.])
print(np.maximum(0,z))
print(expit(z).round(3))
print(np.tanh(z).round(3))

# 42X   Measure saturation
for v in [-8,-2,0,2,8]:
    value = expit(v)*(1-expit(v))
    print(v, round(float(value), 4))
