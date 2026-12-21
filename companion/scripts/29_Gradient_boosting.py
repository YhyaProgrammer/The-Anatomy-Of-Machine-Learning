# The Anatomy of Machine Learning  /  Gradient boosting

# 29A   Read the forecast after every tree
from sklearn.ensemble import GradientBoostingRegressor
X = [[1],[2],[3],[4]]
y = [2,4,12,14]
m = GradientBoostingRegressor(n_estimators=5, max_depth=1,
                              learning_rate=0.5, random_state=1)
m.fit(X,y)
stages = list(m.staged_predict(X))
print(stages[0])
print(stages[-1].round(3))

# 29X   Track the residuals
for v in [1,2,3,4,5]:
    value = ((stages[v-1]-y)**2).mean()
    print(v, round(float(value), 4))
