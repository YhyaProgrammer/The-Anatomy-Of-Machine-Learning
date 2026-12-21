# The Anatomy of Machine Learning  /  Low-rank adapters

# 62A   Attach a real adapter to a local layer
import torch
from torch import nn
from peft import LoraConfig, get_peft_model
torch.manual_seed(2)
base = nn.Sequential(nn.Linear(8,8,bias=False))
base[0].weight.data.copy_(torch.eye(8))
cfg = LoraConfig(r=1,lora_alpha=1,target_modules=["0"])
m = get_peft_model(base,cfg)
x = torch.eye(8)
target = x + .25
params = [p for p in m.parameters() if p.requires_grad]
opt = torch.optim.Adam(params,lr=.05)
print(sum(p.numel() for p in params))
print(torch.allclose(m(x),x))

# 62B   Train, save and merge
for _ in range(120):
    opt.zero_grad()
    err = ((m(x)-target)**2).mean()
    err.backward()
    opt.step()
m.eval()
before = m(x).detach()
print(round((before-target).abs().max().item(),4))
m.save_pretrained("workshop_adapter")
merged = m.merge_and_unload()
print(torch.allclose(merged(x),before,atol=1e-5))

# 62X   When is low rank expensive?
for v in [1,2,4,6,8]:
    value = 16*v
    print(v, round(float(value), 4))
