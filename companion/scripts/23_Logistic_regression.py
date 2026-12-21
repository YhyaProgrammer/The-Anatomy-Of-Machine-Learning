# The Anatomy of Machine Learning  /  Logistic regression

# 23A   Keep the positive column straight
from sklearn.linear_model import LogisticRegression
x = [[1],[2],[3],[4],[5],[6]]
y = [0,0,0,1,1,1]
m = LogisticRegression().fit(x,y)
test = [[2],[3],[4],[5]]
p = m.predict_proba(test)[:,1]
print(m.classes_, p.round(3))
print((p >= 0.7).astype(int))

# 23X   Change the rule
for v in [0.1,0.35,0.5,0.7,0.95]:
    value = (p>=v).sum()
    print(v, round(float(value), 4))
