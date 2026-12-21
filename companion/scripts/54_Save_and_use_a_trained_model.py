# The Anatomy of Machine Learning  /  Save and use a trained model

# 54A   Train and reload a tiny predictor
import torch
from torch import nn
from safetensors.torch import save_file, load_file
m = nn.Linear(1,1)
x = torch.arange(1.,6.)[:,None]
torch.nn.init.zeros_(m.weight)
torch.nn.init.zeros_(m.bias)
opt = torch.optim.SGD(m.parameters(),lr=.04)
for _ in range(600):
    opt.zero_grad()
    ((m(x)-(2*x+2))**2).mean().backward()
    opt.step()
save_file(m.state_dict(),"shop.safetensors")
restored = nn.Linear(1,1)
restored.load_state_dict(load_file("shop.safetensors"))
restored.eval()
with torch.inference_mode():
    print(round(restored(torch.tensor([[6.]])).item(),2))

# 54X   A regression test for the saved file
for v in [1.,3.,5.,7.]:
    value = restored(torch.tensor([[v]])).item()
    print(v, round(float(value), 4))
