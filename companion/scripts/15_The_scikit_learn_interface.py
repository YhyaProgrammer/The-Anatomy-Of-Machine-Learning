# The Anatomy of Machine Learning  /  The scikit-learn interface

# 15A   Fit once and transform twice
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
X, y = [[2], [4]], [5, 9]
center = StandardScaler(with_std=False)
train = center.fit_transform(X)
model = LinearRegression().fit(train, y)
new = center.transform([[6]])
print(center.mean_, train.ravel())
print(new, model.predict(new).round(2))

# 15X   Carry the mean forward
for v in [1,3,5,7]:
    value = model.predict(center.transform([[v]]))[0]
    print(v, round(float(value), 4))
