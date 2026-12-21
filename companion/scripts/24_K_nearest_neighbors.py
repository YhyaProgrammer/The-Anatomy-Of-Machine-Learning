# The Anatomy of Machine Learning  /  K-nearest neighbors

# 24A   Inspect the voters
from sklearn.neighbors import KNeighborsClassifier
X = [[0],[2],[4.2],[5],[8]]
y = [0,0,1,0,1]
m = KNeighborsClassifier(n_neighbors=3).fit(X,y)
d, i = m.kneighbors([[4]])
print(d.round(2), i)
print([y[j] for j in i[0]])
print(m.predict([[4]]))

# 24X   Increase the neighborhood
for v in [1,3,5]:
    value = KNeighborsClassifier(v).fit(X,y).predict_proba([[4]])[0,1]
    print(v, round(float(value), 4))
