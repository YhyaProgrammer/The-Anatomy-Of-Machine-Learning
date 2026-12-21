# The Anatomy of Machine Learning  /  Diagnostics and checkpoints

# 53A   Pause a momentum update
import torch, io
p = torch.nn.Parameter(torch.tensor(0.))
opt = torch.optim.SGD([p],lr=.1,momentum=.9)
def step():
    opt.zero_grad()
    (p-2).square().backward()
    opt.step()
step()
buf = io.BytesIO()
torch.save((p.detach(),opt.state_dict()),buf)
step()
print(round(p.item(),3))
buf.seek(0)
old,state = torch.load(buf,weights_only=True)
with torch.no_grad():
    p.copy_(old)
opt.load_state_dict(state)
step()
print(round(p.item(),3))

# 53X   Forgetting the motion
for v in [0,0.5,0.9]:
    value = 0.4-0.1*(-3.2-4*v)
    print(v, round(float(value), 4))
