# The Anatomy of Machine Learning  /  What is machine learning?

# 1A   An average worth beating
import numpy as np
sheets = np.array([1, 2, 3, 4, 5])
minutes = np.array([5, 5, 8, 9, 13])
print(sheets.size, minutes.sum())
print(minutes.mean())

# 1B   Measure a mistake in minutes
baseline = minutes.mean()
new_jobs = np.array([6, 7, 8])
actual = np.array([15, 16, 17])
misses = actual - baseline
print(misses)
print(abs(misses).mean())

# 1C   Let the order size matter
from sklearn.linear_model import LinearRegression
X = sheets.reshape(-1, 1)
model = LinearRegression()
model.fit(X, minutes)
print(X.shape)
print(model.coef_.round(2), round(model.intercept_, 2))

# 1D   Can you trust the line?
future = new_jobs.reshape(-1, 1)
forecast = model.predict(future)
errors = actual - forecast
print(forecast.round(1))
print(errors.round(1))
print(f"{abs(errors).mean():.2f} minutes")

# 1E   The queue nobody timed
queue = 6
busy = actual + queue
late = busy - forecast
print(busy)
print(late.round(1))
print(round(abs(late).mean(), 2))
