# The Anatomy of Machine Learning  /  Hierarchical clustering

# 32A   Read the merge ledger
from scipy.cluster.hierarchy import linkage, fcluster
X = [[0],[1],[5],[7]]
tree = linkage(X, method="single")
print(tree)
groups = fcluster(tree, t=3, criterion="distance")
print(groups.tolist())

# 32X   Move the cut
for v in [0.5,1.5,3,4.5]:
    value = len(set(fcluster(tree,v,criterion="distance")))
    print(v, round(float(value), 4))
