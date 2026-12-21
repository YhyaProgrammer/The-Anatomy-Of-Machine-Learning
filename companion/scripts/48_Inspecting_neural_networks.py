# The Anatomy of Machine Learning  /  Inspecting neural networks

# 48A   Attach and remove a hook
import torch
from torch import nn
torch.manual_seed(3)
net = nn.Sequential(nn.Linear(2,4), nn.ReLU(), nn.Linear(4,1))
seen = []
def capture(module, inputs, output):
    seen.append(output.detach().clone())
hook = net[1].register_forward_hook(capture)
x = torch.tensor([[1.,2.],[3.,4.]])
result = net(x)
hook.remove()
print(seen[0].shape, result.shape)
print(sum(p.numel() for p in net.parameters()))

# 48X   Inspect one unit at a time
for v in [0,1,2,3]:
    value = (seen[0][:,v]==0).sum()
    print(v, round(float(value), 4))
