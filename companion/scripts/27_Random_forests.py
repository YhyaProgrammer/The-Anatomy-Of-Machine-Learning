# The Anatomy of Machine Learning  /  Random forests

# 27A   Inspect disagreement near a boundary
from sklearn.ensemble import RandomForestClassifier
X = [[i] for i in range(10)]
y = [0,0,0,0,1,0,1,1,1,1]
m = RandomForestClassifier(n_estimators=40, random_state=4)
m.fit(X,y)
votes = [t.predict_proba([[4]])[0,1] for t in m.estimators_]
print([float(p) for p in votes[:5]])
print(round(sum(votes)/len(votes),3), m.predict_proba([[4]]))

# 27X   How stable is a small panel?
for v in [1,5,10,20,40]:
    value = sum(votes[:v])/v
    print(v, round(float(value), 4))
