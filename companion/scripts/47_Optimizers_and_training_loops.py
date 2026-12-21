# The Anatomy of Machine Learning  /  Optimizers and training loops

# 47A   Learn a one-feature rate
import torch
x = torch.tensor([[1.],[2.],[3.]])
y = 2*x
def train(rate):
    m = torch.nn.Linear(1,1,bias=False)
    torch.nn.init.zeros_(m.weight)
    opt = torch.optim.SGD(m.parameters(),lr=rate)
    for _ in range(12):
        opt.zero_grad(set_to_none=True)
        loss = ((m(x)-y)**2).mean()
        loss.backward()
        opt.step()
    return m.weight.item()
print(round(train(.05),4))

# 47X   Keep the loop, vary the rate
for v in [.001,.01,.05,.1,.23]:
    value = train(v)
    print(v, round(float(value), 4))
