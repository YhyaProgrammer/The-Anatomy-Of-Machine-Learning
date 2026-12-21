# The Anatomy of Machine Learning  /  NumPy and vectorization

# 11A   Select only the late orders
import numpy as np
ids = np.array(list("ABCD"))
need = np.array([8, 11, 5, 14])
left = np.array([10, 9, 5, 11])
slack = left - need
late = slack < 0
print(slack, late)
print(ids[late].tolist())
print(np.maximum(-slack, 0).sum())

# 11X   The driver comes early
for v in [0,1,2,3]:
    value = (slack < v).sum()
    print(v, round(float(value), 4))
