# The Anatomy of Machine Learning  /  Pandas and datasets

# 12A   Reconcile two registers
import pandas as pd
orders = pd.DataFrame(dict(id=list("ABC"), sheets=[2,3,5]))
timers = pd.DataFrame(dict(id=list("CAD"), mins=[11,6,13]))
log = orders.merge(timers, on="id", how="left",
                   validate="one_to_one")
print(log.to_string(index=False))
print(log.loc[log.mins.isna(), "id"].tolist())

# 12X   Change the join
for v in ["inner","left","outer"]:
    value = len(orders.merge(timers, on="id", how=v))
    print(v, round(float(value), 4))
