# The Anatomy of Machine Learning  /  Multiple and polynomial regression

# 22A   Make the feature expansion visible
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
x = [[1],[2],[3],[4]]
poly = PolynomialFeatures(2, include_bias=False)
X = poly.fit_transform(x)
m = LinearRegression().fit(X, [4,8,14,22])
print(X[:2])
print(m.coef_.round(4), m.predict(poly.transform([[5]])).round(2))

# 22X   Follow the bend
for v in [3,4,5,6,7]:
    value = m.predict(poly.transform([[v]]))[0]
    print(v, round(float(value), 4))
