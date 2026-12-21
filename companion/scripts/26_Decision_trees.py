# The Anatomy of Machine Learning  /  Decision trees

# 26A   Trace the first decision
from sklearn.tree import DecisionTreeClassifier
X = [[1],[2],[3],[4],[5],[6]]
m = DecisionTreeClassifier(max_depth=1, random_state=7)
m.fit(X,[0,0,0,1,1,1])
print(m.tree_.threshold[0])
print(m.tree_.impurity)
print(m.predict([[3.5],[3.6]]))

# 26X   A jump at the boundary
for v in [2,3.4,3.5,3.6,5]:
    value = m.predict_proba([[v]])[0,1]
    print(v, round(float(value), 4))
