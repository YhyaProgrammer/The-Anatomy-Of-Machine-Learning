# The Anatomy of Machine Learning  /  How a machine learns

# 2A   A score that cannot cancel
import numpy as np
x = np.array([1, 2, 3, 4, 5])
y = np.array([5, 5, 8, 9, 13])
r = y - (2 * x + 2)
print(r)
print(r.mean(), abs(r).mean(), (r ** 2).mean())

# 2B   Three lines enter the contest
for w in [1, 2, 3]:
    b = y.mean() - w * x.mean()
    gap = y - (w * x + b)
    print(w, b, (gap ** 2).mean())

# 2C   Rebuild fit with NumPy
dx = x - x.mean()
dy = y - y.mean()
print(dx * dy)
w = (dx * dy).sum() / (dx ** 2).sum()
b = y.mean() - w * x.mean()
print(w, b)

# 2D   Choose the step size
w = 0.0
gradient = 2 * (dx * (w * dx - dy)).mean()
print(gradient)
w = w - 0.1 * gradient
print(w, round(((w * dx - dy) ** 2).mean(), 2))

# 2E   Make it overshoot
for rate in [0.1, 0.5, 0.6]:
    w = 0.0
    path = []
    for step in range(4):
        g = 2 * (dx * (w * dx - dy)).mean()
        w -= rate * g
        path.append(round(float(w), 3))
    print(rate, path)

# 2F   The thirteen-minute typo
bad = y.copy()
bad[-1] = 31
slope = (dx * (bad - bad.mean())).sum() / (dx ** 2).sum()
print(slope)
print(round(bad.mean() + slope * (6 - x.mean()), 1))
