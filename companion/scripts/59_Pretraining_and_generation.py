# The Anatomy of Machine Learning  /  Pretraining and generation

# 59A   Turn a log into training pairs
import torch
from torch import nn
torch.set_num_threads(1)
torch.manual_seed(9)
rows = (torch.arange(9)[None,:] + torch.arange(4)[:,None])%4
x,y = rows[:3,:-1],rows[:3,1:]
emb = nn.Embedding(4,8)
gru = nn.GRU(8,12,batch_first=True)
head = nn.Linear(12,4)
def predict(ids):
    states,_ = gru(emb(ids))
    return head(states)
params = [p for layer in (emb,gru,head)
          for p in layer.parameters()]
opt = torch.optim.Adam(params,lr=.03)
print(x[0].tolist(), y[0].tolist())

# 59B   Fit and generate without seeing the next answer
for step in range(60):
    opt.zero_grad()
    logits = predict(x)
    loss = nn.functional.cross_entropy(logits.flatten(0,1),
                                       y.flatten())
    loss.backward()
    opt.step()
with torch.no_grad():
    test = predict(rows[3:,:-1])[0]
    cost = nn.functional.cross_entropy(test,rows[3,1:])
    print(round(cost.exp().item(),3))
    prompt = torch.tensor([[3]])
    for _ in range(8):
        nxt = predict(prompt)[:,-1].argmax(-1,keepdim=True)
        prompt = torch.cat([prompt,nxt],dim=1)
    print(prompt.tolist())

# 59X   From greedy to uncertain
for v in [.5,1,2,5,10]:
    value = (test[0]/v).softmax(0).max()
    print(v, round(float(value), 4))
