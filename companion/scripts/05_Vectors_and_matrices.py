# The Anatomy of Machine Learning  /  Vectors and matrices

# 5A   The dot product
import numpy as np
job = np.array([3, 2])
rates = np.array([2, 5])
parts = job * rates
print(parts)
print(parts.sum(), job @ rates)

# 5B   Three customers at once
jobs = np.array([[3, 2], [1, 0], [4, 1]])
setup = 2
print(jobs.shape, rates.shape)
print(jobs @ rates + setup)

# 5C   One job, two predictions
prices = np.array([[2, 10], [5, 3]])
result = jobs @ prices
print(result.shape)
print(result)

# 5D   Turn the table around
print(jobs.T)
print(jobs.T @ np.ones(3, dtype=int))
print(jobs.sum(axis=0))

# 5E   How far apart are two orders?
delta = np.array([6, 6]) - job
print(delta)
print(delta @ delta)
print(np.linalg.norm(delta))

# 5F   A mistake that passes every shape check
shift = np.array([1, -1])
print(job @ rates)
print((job + shift) @ rates)
print(shift @ rates)
print(job[::-1] @ rates)
