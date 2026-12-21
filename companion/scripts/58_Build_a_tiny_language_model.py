# The Anatomy of Machine Learning  /  Build a tiny language model

# 58A   Assemble the network
import torch
from torch import nn
torch.manual_seed(12)
class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(4,16)
        self.pos = nn.Embedding(8,16)
        self.block = nn.TransformerEncoderLayer(
            16,2,32,dropout=0.,batch_first=True)
        self.head = nn.Linear(16,4)
    def forward(self,ids):
        t = ids.size(1)
        x = self.token(ids) + self.pos(torch.arange(t))
        mask = torch.ones(t,t,dtype=torch.bool).triu(1)
        return self.head(self.block(x,src_mask=mask))
model = Tiny()
print(sum(p.numel() for p in model.parameters()))

# 58B   Check the target alignment
names = ["pack","scan","seal","ship"]
sequence = torch.tensor([[0,1,2,3]])
context = sequence[:,:-1]
targets = sequence[:,1:]
logits = model(context)
loss = nn.functional.cross_entropy(
    logits.reshape(-1,4),targets.reshape(-1))
print(context.tolist(),targets.tolist())
print(logits.shape,round(loss.item(),3))
print(names[logits[0,-1].argmax().item()])

# 58C   Train the decoder and continue a prompt
torch.set_num_threads(1)
log = (torch.arange(9)[None,:]+torch.arange(3)[:,None])%4
opt = torch.optim.AdamW(model.parameters(),lr=.02)
for step in range(70):
    opt.zero_grad()
    yhat = model(log[:,:-1])
    loss = nn.functional.cross_entropy(
        yhat.reshape(-1,4),log[:,1:].reshape(-1))
    loss.backward()
    opt.step()
print(round(loss.item(),4))
model.eval()
with torch.no_grad():
    prompt = torch.tensor([[3]])
    for _ in range(6):
        pick = model(prompt)[:,-1].argmax(1,keepdim=True)
        prompt = torch.cat((prompt,pick),dim=1)
    print([names[i] for i in prompt[0].tolist()])

# 58X   Compare with uniform guesses
for v in [2,4,8,16,32]:
    value = torch.log(torch.tensor(float(v)))
    print(v, round(float(value), 4))
