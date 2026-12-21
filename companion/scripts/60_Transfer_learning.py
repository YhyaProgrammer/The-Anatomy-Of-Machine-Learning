# The Anatomy of Machine Learning  /  Transfer learning

# 60A   Learn a source task on handwritten digits
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
torch.manual_seed(7)
a,b = load_digits(return_X_y=True)
u,v,r,s = train_test_split(a,b,stratify=b,random_state=7)
x,t = [torch.tensor(d/16,dtype=torch.float32) for d in (u,v)]
y,z = torch.tensor(r).long(),torch.tensor(s).long()
body = nn.Sequential(nn.Linear(64,32),nn.ReLU())
source = nn.Sequential(body,nn.Linear(32,10))
loss = nn.CrossEntropyLoss()
def fit(m,x,y,n):
    opt = torch.optim.Adam(m.parameters(),lr=.03)
    for _ in range(n):
        opt.zero_grad()
        loss(m(x),y).backward()
        opt.step()
fit(source,x,y,50)
print(round((source(t).argmax(1)==z).float().mean().item(),3))

# 60B   Replace only the last layer
body.requires_grad_(False)
body.eval()
features = body(x[:120])
print(features.shape,features.requires_grad)
def transfer(extractor,n):
    torch.manual_seed(4)
    h = nn.Linear(32,2)
    fit(h,extractor(x[:n]).detach(),y[:n]%2,80)
    pred = h(extractor(t)).argmax(1)
    return (pred==z%2).float().mean().item()
control = nn.Sequential(nn.Linear(64,32),nn.ReLU())
print(round(transfer(control,120),3))
print(round(transfer(body,120),3))

# 60X   How many labels buy an improvement?
for v in [20,40,80,120,240]:
    value = transfer(body,v)
    print(v, round(float(value), 4))
