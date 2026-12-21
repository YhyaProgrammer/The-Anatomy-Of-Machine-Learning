# The Anatomy of Machine Learning  /  Pipelines and interpretation

# 40A   Shuffle one measurement
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
X,y = load_iris(return_X_y=True)
a,b,c,d = train_test_split(X,y,stratify=y,random_state=9)
m = make_pipeline(StandardScaler(),LogisticRegression())
m.fit(a,c)
imp = permutation_importance(m,b,d,n_repeats=8,random_state=1)
print(round(m.score(b,d),3),imp.importances_mean.round(3))

# 40X   Which evidence is stable?
for v in [0,1,2,3]:
    value = imp.importances_std[v]
    print(v, round(float(value), 4))
