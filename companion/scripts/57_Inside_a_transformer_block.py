# The Anatomy of Machine Learning  /  Inside a transformer block

# 57A   Test causality instead of assuming it
import torch
from torch import nn
torch.manual_seed(3)
block = nn.TransformerEncoderLayer(
    8,2,16,dropout=0.,batch_first=True,norm_first=True)
x = torch.randn(1,4,8)
mask = torch.ones(4,4,dtype=torch.bool).triu(1)
y = block(x,src_mask=mask)
x[:,3,0] += 50
other = block(x,src_mask=mask)
print(y.shape)
print(torch.allclose(y[:,:3],other[:,:3]))
print(torch.allclose(y[:,3],other[:,3]))

# 57X   What does a longer prompt cost?
for v in [8,16,32,64,128]:
    value = 2*v*v
    print(v, round(float(value), 4))
