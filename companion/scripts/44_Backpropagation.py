# The Anatomy of Machine Learning  /  Backpropagation

# 44A   Compare analytic and numerical gradients
x, a, b, target = 2., 3., 1., 8.
def loss(a,b):
    return (b*a*x-target)**2
h = a*x
g = 2*(b*h-target)
da, db = g*b*x, g*h
eps = 0.0001
check = (loss(a+eps,b)-loss(a-eps,b))/(2*eps)
print(da, db, round(check,5))

# 44X   A correct gradient can still overshoot
for v in [0,0.001,0.01,0.05,0.1]:
    value = loss(a-v*da,b-v*db)
    print(v, round(float(value), 4))
