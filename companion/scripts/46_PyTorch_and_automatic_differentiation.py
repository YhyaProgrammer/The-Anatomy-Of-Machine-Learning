# The Anatomy of Machine Learning  /  PyTorch and automatic differentiation

# 46A   Read the gradient buffer
import torch
w = torch.tensor(3., requires_grad=True)
def cost():
    return (2*w-8).square()
cost().backward()
print(w.grad.item())
cost().backward()
print(w.grad.item())
w.grad = None
cost().backward()
print(w.grad.item())

# 46X   Change the point of evaluation
for v in [1.,2.,3.,4.,5.]:
    value = torch.func.grad(lambda t:(2*t-8)**2)(torch.tensor(v))
    print(v, round(float(value), 4))
