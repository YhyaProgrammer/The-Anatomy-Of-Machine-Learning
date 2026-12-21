# The Anatomy of Machine Learning  /  Linear regression

# 21A   Read the fitted quantities
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error as rmse
x = np.arange(1,6)[:,None]
y = np.array([5,5,8,9,13])
m = LinearRegression().fit(x, y)
p = m.predict(x)
print(m.coef_.round(3), round(m.intercept_,3))
print(round(rmse(y,p),4))

# 21X   Change the unit
for v in [1,2,5,10]:
    value = LinearRegression().fit(x/v,y).coef_[0]
    print(v, round(float(value), 4))
