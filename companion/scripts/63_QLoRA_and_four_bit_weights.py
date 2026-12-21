# The Anatomy of Machine Learning  /  QLoRA and four-bit weights

# 63A   Pack a block and measure the damage
import torch
import bitsandbytes.functional as F
torch.manual_seed(11)
w = torch.randn(8,8)
packed,state = F.quantize_4bit(
    w,blocksize=64,quant_type="nf4")
frozen = F.dequantize_4bit(packed,quant_state=state)
print(w.numel()*w.element_size())
print(packed.numel()*packed.element_size())
print(round((w-frozen).abs().mean().item(),4))

# 63B   Train a branch beside the frozen copy
from torch import nn
a = nn.Linear(8,2,bias=False)
b = nn.Linear(2,8,bias=False)
nn.init.zeros_(b.weight)
opt = torch.optim.Adam([a.weight,b.weight],lr=.03)
x = torch.eye(8)
goal = x @ w.T + .2
for step in range(150):
    prediction = x @ frozen.T + b(a(x))
    cost = (prediction-goal).square().mean()
    opt.zero_grad()
    cost.backward()
    opt.step()
    if step in (0,149):
        print(step,round(cost.item(),6))

# 63X   How much can a rank-two branch repair?
for v in [0,.5,1,1.5,2]:
    value = (x@frozen.T+v*b(a(x))-goal).square().mean().item()
    print(v, round(float(value), 4))
