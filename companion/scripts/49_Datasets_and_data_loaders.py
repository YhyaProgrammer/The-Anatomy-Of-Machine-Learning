# The Anatomy of Machine Learning  /  Datasets and data loaders

# 49A   Preserve a pairing you can test
import torch
from torch.utils.data import TensorDataset, DataLoader
x = torch.arange(10).float()[:,None]
data = TensorDataset(x, 3*x+1)
g = torch.Generator().manual_seed(8)
loader = DataLoader(data,batch_size=4,shuffle=True,generator=g)
for a,b in loader:
    print(len(a), torch.equal(b,3*a+1))

# 49X   How many optimizer steps?
for v in [1,2,3,4,8,10]:
    value = len(DataLoader(data,batch_size=v))
    print(v, round(float(value), 4))
