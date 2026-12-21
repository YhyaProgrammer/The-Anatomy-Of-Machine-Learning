# The Anatomy of Machine Learning  /  Mixtures and anomaly detection

# 35A   Score the empty middle
from sklearn.mixture import GaussianMixture
X = [[1],[2],[3],[7],[8],[9]]
m = GaussianMixture(2, n_init=5, random_state=2).fit(X)
q = [[2],[5],[8],[16]]
print(m.score_samples(q).round(2))
print(m.predict_proba(q).max(axis=1).round(2))

# 35X   A confident anomaly
for v in [2,5,8,12,16]:
    value = m.score_samples([[v]])[0]
    print(v, round(float(value), 4))
