# The Anatomy of Machine Learning  /  Knowledge distillation

# 67A   Compare hard labels with a teacher
import torch
from torch import nn
import torch.nn.functional as F
x = torch.tensor([[-2.],[-1.],[1.],[2.]])
y = torch.tensor([0,0,1,1])
teacher = torch.cat([-x,x],1)
def train(a):
    torch.manual_seed(9)
    m = nn.Linear(1,2)
    opt = torch.optim.SGD(m.parameters(),lr=.2)
    T = 2.
    soft = (teacher/T).softmax(1)
    for _ in range(80):
        s = m(x)
        kl = F.kl_div((s/T).log_softmax(1),soft,
                      reduction="batchmean")
        cost = (1-a)*F.cross_entropy(s,y) + a*T*T*kl
        opt.zero_grad()
        cost.backward()
        opt.step()
    return m
print(train(.7)(x).argmax(1).tolist())

# 67X   Look near the boundary
for v in [0,.25,.5,.75,1]:
    value = train(v)(torch.tensor([[.5]])).softmax(1)[0,1].item()
    print(v, round(float(value), 4))
