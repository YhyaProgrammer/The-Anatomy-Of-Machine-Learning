# The Anatomy of Machine Learning  /  Quantization

# 66A   Build a symmetric quantizer
import torch
w = torch.tensor([-.14,.02,.11,.24,3.])
def quantize(w,bits):
    high = 2**(bits-1)-1
    scale = w.abs().max().clamp_min(1e-8)/high
    codes = (w/scale).round().clamp(-high,high)
    return codes.to(torch.int8),scale
for bits in [8,4]:
    q,s = quantize(w,bits)
    restored = q.float()*s
    print(bits,q.tolist())
    print([round(float(a),3) for a in restored])

# 66X   Measure the average error
for v in [2,3,4,5,6,7,8]:
    value = (w-quantize(w,v)[0]*quantize(w,v)[1]).abs().mean()
    print(v, round(float(value), 4))
