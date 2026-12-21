# The Anatomy of Machine Learning  /  Explore before fitting

# 16A   Compare like with like
import pandas as pd
jobs = pd.DataFrame({"shift": list("AAA BBB".replace(" ", "")),
                     "size": [1,2,3,3,4,5],
                     "mins": [4,6,8,8,10,12]})
print(jobs.groupby("shift")["mins"].mean().to_dict())
same = jobs[jobs["size"] == 3]
print(same["mins"].tolist())

# 16X   The mixture changes
for v in [1,2,3,4,5]:
    value = (jobs["size"]==v).sum()
    print(v, round(float(value), 4))
