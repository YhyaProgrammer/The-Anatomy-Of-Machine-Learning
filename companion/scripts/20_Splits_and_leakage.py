# The Anatomy of Machine Learning  /  Splits and leakage

# 20A   Prove there is no overlap
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
writers = np.repeat(np.arange(6), 3)
split = GroupShuffleSplit(n_splits=1, test_size=2, random_state=4)
train, test = next(split.split(writers, groups=writers))
print(len(train), len(test))
print(np.intersect1d(writers[train], writers[test]).tolist())

# 20X   Audit the boundary
for v in [3,4,5,6,7]:
    value = np.intersect1d(writers[:v], writers[v:]).size
    print(v, round(float(value), 4))
