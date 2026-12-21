# The Anatomy of Machine Learning  /  DBSCAN

# 33A   Identify the core points
from sklearn.cluster import DBSCAN
X = [[0],[0.2],[0.4],[2],[2.2],[2.4],[5]]
def scan(radius):
    return DBSCAN(eps=radius,min_samples=3).fit(X)
m = scan(0.25)
print(m.labels_.tolist())
print(m.core_sample_indices_.tolist())

# 33X   Stretch the neighborhood
for v in [0.1,0.25,0.5,3]:
    value = (scan(v).labels_==-1).sum()
    print(v, round(float(value), 4))
