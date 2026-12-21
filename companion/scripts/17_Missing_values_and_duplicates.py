# The Anatomy of Machine Learning  /  Missing values and duplicates

# 17A   Preserve evidence of missingness
import pandas as pd
from sklearn.impute import SimpleImputer
df = pd.DataFrame({"id":list("ABBC"),"n":[2,None,None,6]})
clean = df.drop_duplicates("id")
fill = SimpleImputer(strategy="median", add_indicator=True)
values = fill.fit_transform(clean[["n"]])
print(clean.id.tolist())
print(values)

# 17X   Change the observed maximum
for v in [4,6,10,30]:
    value = SimpleImputer(strategy="median").fit([[2],[v]]).statistics_[0]
    print(v, round(float(value), 4))
