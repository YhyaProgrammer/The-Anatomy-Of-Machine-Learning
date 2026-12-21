# The Anatomy of Machine Learning  /  Loss and gradient descent

# 10A   Loss and gradient descent
import numpy as np
actual = np.array([0, 0, 0, 0, 10])
for guess in [0, 2, 5]:
    error = guess - actual
    print(guess, abs(error).mean(), (error ** 2).mean())

# 10B   A loss for probability estimates
p = np.array([0.9, 0.6, 0.1])
print((-np.log(p)).round(3))
print((-np.log(1 - p)).round(3))

# 10C   Turn receipts into a model
x = np.array([1., 2., 3., 4., 5.])
y = np.array([5., 5., 8., 9., 13.])
center = x.mean()
X = np.column_stack([x - center, np.ones(len(x))])
theta = np.array([0., 0.])
print(X)
print(X @ theta)

# 10D   Give each weight its own signal
def mse(X, y, theta):
    error = X @ theta - y
    return (error ** 2).mean()
def gradient(X, y, theta):
    error = X @ theta - y
    return 2 * X.T @ error / len(y)
print(mse(X, y, theta), gradient(X, y, theta))

# 10E   Twenty passes through five receipts
rate = 0.20
theta = np.zeros(2)
for epoch in range(1, 21):
    theta -= rate * gradient(X, y, theta)
    if epoch in [1, 2, 5, 10, 20]:
        print(epoch, theta.round(4), round(mse(X, y, theta), 5))

# 10F   Fast, stuck or running away?
for rate in [0.2, 0.5, 0.6]:
    trial = np.zeros(2)
    for epoch in range(10):
        trial -= rate * gradient(X, y, trial)
    print(rate, trial.round(2), round(mse(X, y, trial), 2))

# 10G   When the last batch is shorter
start = np.zeros(2)
left = gradient(X[:2], y[:2], start)
right = gradient(X[2:], y[2:], start)
combined = (2 * left + 3 * right) / 5
print(left, right.round(2))
print(combined)
print(np.allclose(combined, gradient(X, y, start)))

# 10H   Check the loop against a solver
exact = np.linalg.lstsq(X, y, rcond=None)[0]
w, c = theta
b = c - w * center
future = np.array([6, 7, 8])
truth = np.array([15, 16, 17])
pred = w * future + b
print(exact.round(3), round(b, 3))
print(pred.round(2), round(abs(pred - truth).mean(), 3))
