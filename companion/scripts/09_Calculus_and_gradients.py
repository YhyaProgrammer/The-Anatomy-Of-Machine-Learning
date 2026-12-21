# The Anatomy of Machine Learning  /  Calculus and gradients

# 9A   Two points give an average slope
import numpy as np
def cost(w):
    return (w - 3) ** 2 + 1
print(cost(1), cost(2), cost(3), cost(4))
print((cost(2) - cost(1)) / (2 - 1))

# 9B   Shrink the measurement
w = 1.0
for h in [1, 0.1, 0.01, 0.001]:
    change = cost(w + h) - cost(w)
    print(h, round(change / h, 4))

# 9C   Read the slope anywhere
def slope(w):
    return 2 * (w - 3)
for w in [1, 3, 5]:
    print(w, cost(w), slope(w))

# 9D   Two controls, one mistake
def loss(w, b):
    return (2 * w + b - 8) ** 2
h = 0.001
dw = (loss(2 + h, 1) - loss(2 - h, 1)) / (2 * h)
db = (loss(2, 1 + h) - loss(2, 1 - h)) / (2 * h)
print(loss(2, 1), round(dw, 2), round(db, 2))

# 9E   Follow a change through the model
x, y = 2, 8
w, b = 2.0, 1.0
pred = w * x + b
upstream = 2 * (pred - y)
grad = np.array([upstream * x, upstream])
print(pred, upstream, grad)
print(np.allclose(grad, [dw, db]))

# 9F   Move both controls together
step = 0.05
new_w, new_b = np.array([w, b]) - step * grad
print(round(new_w, 2), round(new_b, 2))
print(round(loss(new_w, new_b), 2))
print(round(loss(w, b), 2))
