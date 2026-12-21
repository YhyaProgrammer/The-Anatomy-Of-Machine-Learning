# The Anatomy of Machine Learning  /  Convolutional neural networks

# 52A   Slide a hand-built filter
import torch
from torch.nn.functional import conv2d
image = torch.tensor([[0.,0.,1.,1.]]*3)[None,None]
edge = torch.tensor([[-1.,1.],[-1.,1.]])[None,None]
out = conv2d(image, edge)
print(out.shape)
print(out[0,0].tolist())

# 52B   Learn filters from labeled images
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
torch.manual_seed(5)
torch.set_num_threads(1)
pixels,labels = load_digits(return_X_y=True)
X = torch.tensor(pixels/16,dtype=torch.float32).view(-1,1,8,8)
Y = torch.tensor(labels,dtype=torch.long)
a,b,c,d = train_test_split(X,Y,stratify=Y,random_state=5)
net = nn.Sequential(nn.Conv2d(1,8,3,padding=1),nn.ReLU(),
                    nn.MaxPool2d(2),nn.Flatten(),
                    nn.Linear(8*4*4,10))
print(net[:3](a[:2]).shape)
print(net(a[:2]).shape)

# 52C   Watch a classifier improve
opt = torch.optim.Adam(net.parameters(),lr=.02)
for epoch in range(8):
    net.train()
    for start in range(0,len(a),64):
        rows = slice(start,start+64)
        opt.zero_grad()
        loss = nn.functional.cross_entropy(net(a[rows]),c[rows])
        loss.backward()
        opt.step()
    if epoch in (0,3,7):
        net.eval()
        with torch.no_grad():
            guesses = net(b).argmax(1)
            score = (guesses==d).float().mean()
            print(epoch+1,round(score.item(),3))
errors = (guesses!=d).nonzero().flatten()
print(len(errors))

# 52X   Turn up the contrast
for v in [0,0.5,1,2]:
    value = conv2d(image*v,edge).max()
    print(v, round(float(value), 4))
