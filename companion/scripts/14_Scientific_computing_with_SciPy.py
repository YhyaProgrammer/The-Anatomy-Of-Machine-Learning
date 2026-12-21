# The Anatomy of Machine Learning  /  Scientific computing with SciPy

# 14A   Compute the distance table
from scipy.spatial.distance import cdist
import numpy as np
query = [[3, 2]]
archive = [[1, 2], [4, 3], [3, 5]]
d = cdist(query, archive)
print(d.shape, d.round(3))
print("ABC"[d[0].argmin()])

# 14X   Choose the ruler
for v in ["euclidean","cityblock","chebyshev"]:
    value = cdist(query, archive, metric=v)[0,1]
    print(v, round(float(value), 4))
