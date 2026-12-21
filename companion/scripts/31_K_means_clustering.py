# The Anatomy of Machine Learning  /  K-means clustering

# 31A   Inspect the objective
from sklearn.cluster import KMeans
X = [[2],[3],[4],[12],[13],[14]]
def fit(k):
    return KMeans(k, n_init=10, random_state=3).fit(X)
m = fit(2)
print(sorted(m.cluster_centers_.ravel().tolist()))
print(m.inertia_)

# 31X   Buy another stop
for v in [1,2,3,4,6]:
    value = fit(v).inertia_
    print(v, round(float(value), 4))
