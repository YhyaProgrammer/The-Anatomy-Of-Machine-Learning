# The Anatomy of Machine Learning  /  Validation and hyperparameters

# 39A   Search a small grid
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
X,y = load_iris(return_X_y=True)
search = GridSearchCV(KNeighborsClassifier(),
    {"n_neighbors":[1,3,5,9]}, cv=5, scoring="accuracy")
search.fit(X,y)
scores = search.cv_results_["mean_test_score"]
print(scores.round(3), search.best_params_)

# 39X   Look beyond the winner
for v in [1,3,5,9]:
    value = search.cv_results_["std_test_score"][[1,3,5,9].index(v)]
    print(v, round(float(value), 4))
