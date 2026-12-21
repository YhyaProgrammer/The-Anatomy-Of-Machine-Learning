# The Anatomy of Machine Learning  /  Training on ordinary hardware

# 51A   Measure actual tensor storage
import torch
from torch import nn
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
m = nn.Linear(64,10).to(device)
x = torch.zeros(8,64,device=device)
def size(t):
    return t.numel()*t.element_size()
print(device, m(x).shape)
print(sum(size(p) for p in m.parameters()))

# 51X   Budget a larger input
for v in [1,8,32,128]:
    value = size(torch.zeros(v,64))
    print(v, round(float(value), 4))
