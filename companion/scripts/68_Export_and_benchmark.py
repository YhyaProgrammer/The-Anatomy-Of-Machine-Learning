# The Anatomy of Machine Learning  /  Export and benchmark

# 68A   Export a fixed-shape model
import torch, numpy as np
from torch import nn
import onnxruntime as ort
m = nn.Linear(2,1).eval()
with torch.no_grad():
    m.weight.copy_(torch.tensor([[2.,3.]]))
    m.bias.fill_(1.)
x = torch.tensor([[4.,2.]])
torch.onnx.export(m,(x,),"shop.onnx",dynamo=True,
                  input_names=["order"],verbose=False)
session = ort.InferenceSession(
    "shop.onnx",providers=["CPUExecutionProvider"])
def run(x):
    return session.run(None,{"order":x.numpy()})[0]
for row in (x,x*0,x*2):
    np.testing.assert_allclose(run(row),m(row).detach().numpy())
print(run(x).tolist())

# 68B   Warm up and time repeated calls
from time import perf_counter
for _ in range(10):
    run(x)
samples = []
for _ in range(100):
    start = perf_counter()
    result = run(x)
    samples.append((perf_counter()-start)*1000)
median,p95 = np.percentile(samples,[50,95])
print(len(samples),0 <= float(median) <= float(p95))
print(float(result[0,0]))

# 68X   What did we deploy?
for v in [0.,1.,2.,4.,8.]:
    value = run(torch.tensor([[v,2.]]))[0,0]
    print(v, round(float(value), 4))
