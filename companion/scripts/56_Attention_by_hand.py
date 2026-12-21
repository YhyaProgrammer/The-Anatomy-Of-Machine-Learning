# The Anatomy of Machine Learning  /  Attention by hand

# 56A   Make the future invisible
import torch
q = torch.tensor([[1.,0.],[0.,1.],[1.,1.]])
k = q.clone()
values = torch.tensor([[2.],[6.],[10.]])
scores = q @ k.T / 2**.5
future = torch.ones(3,3,dtype=torch.bool).triu(1)
weights = scores.masked_fill(future,-torch.inf).softmax(-1)
print(weights.round(decimals=3))
print((weights @ values).flatten().round(decimals=2))

# 56X   Sharpen the vote
for v in [.1,.25,.5,1,2,5]:
    value = (scores[-1]/v).softmax(0)[-1]
    print(v, round(float(value), 4))
