# The Anatomy of Machine Learning  /  Full fine-tuning

# 61A   Fork a checkpoint and adapt it
import copy, torch
from torch import nn
x = torch.tensor([[1.],[2.],[3.],[4.]])
old = nn.Linear(1,1)
with torch.no_grad():
    old.weight.fill_(2.)
    old.bias.fill_(3.)
def adapt(steps):
    m = copy.deepcopy(old)
    opt = torch.optim.SGD(m.parameters(),lr=.04)
    for _ in range(steps):
        opt.zero_grad()
        ((m(x)-(2*x+2))**2).mean().backward()
        opt.step()
    return m
query = torch.tensor([[5.]])
for m in (old,adapt(200)):
    print(round(m(query).item(),3))

# 61X   Track forgetting
for v in [0,1,5,50,200]:
    value = abs(adapt(v)(query).item()-13)
    print(v, round(float(value), 4))
