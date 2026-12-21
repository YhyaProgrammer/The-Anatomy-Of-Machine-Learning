# The Anatomy of Machine Learning  /  Designing an architecture

# 50A   Test the shape before training
import torch
from torch import nn
def build(h):
    return nn.Sequential(nn.Linear(64,h),nn.ReLU(),nn.Linear(h,10))
def count(h):
    return sum(p.numel() for p in build(h).parameters())
model = build(24)
batch = torch.zeros(3,64)
print(model(batch).shape, count(24))

# 50X   Price a wider layer
for v in [4,8,16,24,64]:
    value = count(v)
    print(v, round(float(value), 4))
