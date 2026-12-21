# The Anatomy of Machine Learning  /  Support vector machines

# 28A   Measure a signed score
from sklearn.svm import SVC
m = SVC(kernel="linear", C=10).fit([[1],[2],[5],[6]],[0,0,1,1])
print(m.support_vectors_.ravel())
print(m.decision_function([[2],[3.5],[5]]).round(2))
print(m.predict([[3],[4]]))

# 28X   Walk through the margin
for v in [1,2,3.5,5,6]:
    value = m.decision_function([[v]])[0]
    print(v, round(float(value), 4))
