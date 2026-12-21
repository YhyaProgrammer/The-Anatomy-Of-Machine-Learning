# The Anatomy of Machine Learning  /  Pruning and recovery

# 65A   Read a mask and repair the surviving weights
import torch
from torch import nn
from torch.nn.utils import prune
m = nn.Linear(4,1,bias=False)
with torch.no_grad():
    m.weight.copy_(torch.tensor([[2.,1.,.2,.1]]))
x = torch.tensor([[1.,0.,1.,0.],[0.,1.,0.,1.]])
goal = m(x).detach()
prune.l1_unstructured(m,"weight",amount=.5)
print(m.weight_mask.tolist())
print(m(x).flatten().tolist())
opt = torch.optim.SGD(m.parameters(),lr=.5)
for _ in range(20):
    opt.zero_grad()
    ((m(x)-goal)**2).mean().backward()
    opt.step()
prune.remove(m,"weight")
print(torch.allclose(m(x),goal))

# 65X   Break the duplication
for v in [0.,.5,1.,1.5,2.]:
    value = abs(m(torch.tensor([[1.,0.,v,0.]])).item()-(2+.2*v))
    print(v, round(float(value), 4))
