# The Anatomy of Machine Learning  /  XGBoost, LightGBM and CatBoost

# 30A   Run three CPU estimators
import numpy as np
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
X = np.arange(60).reshape(-1,1)
y = X[:,0] % 9
models = [XGBRegressor(n_estimators=8,n_jobs=1),
          LGBMRegressor(n_estimators=8,verbosity=-1,n_jobs=1),
          CatBoostRegressor(iterations=8,verbose=False,
              thread_count=1,allow_writing_files=False)]
for model in models:
    model.fit(X[:48],y[:48])
    pred = model.predict(X[48:])
    print(type(model).__name__, round(abs(pred-y[48:]).mean(),3))

# 30X   A useful feature beats a contest
for v in [5,7,9,12]:
    trial = XGBRegressor(n_estimators=8,n_jobs=1)
    trial.fit(X[:48]%v,y[:48])
    value = abs(trial.predict(X[48:]%v)-y[48:]).mean()
    print(v, round(float(value), 4))
