# The Anatomy of Machine Learning  /  Choose the right metric

# 36A   Rebuild the table from scores
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score
y = np.array([1]*4 + [0]*96)
p = np.array([.9,.8,.7,.2] + [.6]*6 + [.1]*90)
print(confusion_matrix(y, p>=.5, labels=[1,0]))
print(round(roc_auc_score(y,p),3))

# 36X   Price the decisions
for v in [0.15,0.5,0.65,0.85]:
    value = 10*((p<v)&(y==1)).sum()+((p>=v)&(y==0)).sum()
    print(v, round(float(value), 4))
