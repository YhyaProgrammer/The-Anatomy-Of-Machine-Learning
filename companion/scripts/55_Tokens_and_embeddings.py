# The Anatomy of Machine Learning  /  Tokens and embeddings

# 55A   Find a row and give it a position
import torch
from torch import nn
torch.manual_seed(7)
vocab = {"<unk>":0, "pack":1, "then":2, "ship":3}
ids = torch.tensor([vocab.get(w,0) for w in
                    "pack then ship pack".split()])
words = nn.Embedding(len(vocab),4)
places = nn.Embedding(8,4)
x = words(ids)
z = x + places(torch.arange(len(ids)))
print(ids.tolist(), z.shape)
print(torch.equal(x[0],x[3]), torch.equal(z[0],z[3]))

# 55X   Budget the embedding table
for v in [8,16,32,64]:
    value = 4000*v
    print(v, round(float(value), 4))
