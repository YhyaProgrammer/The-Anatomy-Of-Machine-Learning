# The Anatomy of Machine Learning  /  Probability

# 7A   Build a probability from counts
import numpy as np
counts = np.array([[16, 4], [24, 156]])
print(counts.sum())
print(counts.sum(axis=1), counts.sum(axis=0))
print(counts[0, 0] / counts.sum())

# 7B   Which group did you start with?
hit = counts[0, 0]
recall = hit / counts[0].sum()
precision = hit / counts[:, 0].sum()
print(recall, precision)

# 7C   Overlap and independence
fault = 20 / 200
flag = 40 / 200
both = 16 / 200
print(round(fault + flag - both, 3))
print(round(fault * flag, 3), both)

# 7D   Move to a cleaner factory
base = 0.01
sensitivity = 16 / 20
false_alarm = 24 / 180
yes = sensitivity * base
no = false_alarm * (1 - base)
print(round(yes, 3), round(no, 3))
print(f"{yes / (yes + no):.2%}")

# 7E   At least one is easier backward
p = 0.10
print(round((1 - p) ** 3, 3))
print(round(1 - (1 - p) ** 3, 3))
print(round(3 * p * (1 - p) ** 2, 3))

# 7F   Simulate a long shift
rng = np.random.default_rng(42)
draws = rng.random((10000, 3))
faults = draws < 0.10
at_least_one = faults.any(axis=1)
print(faults.shape, at_least_one.shape)
print(at_least_one.mean())
