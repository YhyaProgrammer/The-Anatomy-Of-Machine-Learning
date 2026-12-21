# The Anatomy of Machine Learning  /  Underfitting and overfitting

# 37A   Grow a tree one level at a time
import numpy as np
from sklearn.tree import DecisionTreeRegressor
rng = np.random.default_rng(7)
X = np.linspace(0,6,120)[:,None]
y = np.sin(X[:,0]) + rng.normal(0,.3,120)
def errors(depth):
    m = DecisionTreeRegressor(max_depth=depth, random_state=2)
    m.fit(X[::2],y[::2])
    gap = (m.predict(X)-y)**2
    return gap[::2].mean(),gap[1::2].mean()
print(np.round([errors(d) for d in [1,3,12]],3))

# 37X   Select the depth
for v in [1,2,3,5,8,12]:
    value = errors(v)[1]
    print(v, round(float(value), 4))
