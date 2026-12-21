# The Anatomy of Machine Learning  /  Principal component analysis

# 34A   Compress and reconstruct
import numpy as np
from sklearn.decomposition import PCA
X = np.array([[1,1],[2,2],[3,4],[4,4],[5,5]])
m = PCA(n_components=1).fit(X)
z = m.transform(X)
back = m.inverse_transform(z)
print(z.shape, m.explained_variance_ratio_.round(3))
print(back[2].round(2))

# 34X   Measure lost information
for v in [1,2]:
    pca = PCA(v)
    reduced = pca.fit_transform(X)
    value = ((pca.inverse_transform(reduced)-X)**2).mean()
    print(v, round(float(value), 4))
