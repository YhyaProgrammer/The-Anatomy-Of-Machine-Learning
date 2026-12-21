# The Anatomy of Machine Learning  /  The camera repair lab

# WA   Make three separate piles
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
X, y = load_digits(return_X_y=True)
X = X / 16.0
pool, test, labels, truth = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=21)
train, val, target, check = train_test_split(
    pool, labels, test_size=0.2, stratify=labels, random_state=21)
print(len(train), len(val), len(test))

# WB   Train a small neural network
from sklearn.neural_network import MLPClassifier
net = MLPClassifier(hidden_layer_sizes=(24,), random_state=5,
                    batch_size=64, learning_rate_init=0.005)
for epoch in range(20):
    net.partial_fit(train, target, classes=np.arange(10))
    if epoch in [0, 4, 19]:
        print(epoch + 1, round(net.loss_, 3),
              round(net.score(val, check), 3))

# WC   Look inside a prediction
W, V = net.coefs_
c, d = net.intercepts_
print(W.shape, V.shape, c.shape, d.shape)
print(W.size + V.size + c.size + d.size)
hidden = np.maximum(0, val[:1] @ W + c)
scores = hidden @ V + d
print(scores.argmax(), net.predict(val[:1])[0], check[0])

# WD   Test the second scanner
def move(rows):
    grid = rows.reshape(-1, 8, 8)
    out = np.zeros_like(grid)
    out[:, :, 1:] = grid[:, :, :-1]
    return out.reshape(-1, 64)
print(round(net.score(move(val), check), 3))

# WE   Fine-tune on both scanners
from copy import deepcopy
adapted = deepcopy(net)
mix = np.vstack([train, move(train)])
answers = np.tile(target, 2)
for epoch in range(5):
    adapted.partial_fit(mix, answers)
print(round(adapted.score(val, check), 3))
print(round(adapted.score(move(val), check), 3))

# WF   Prune a copy of the model
def trim(source, fraction):
    trial = deepcopy(source)
    for matrix in trial.coefs_:
        order = np.argsort(abs(matrix), axis=None)
        count = int(matrix.size * fraction)
        matrix.flat[order[:count]] = 0
    return trial
for f in [0, 0.25, 0.5, 0.9]:
    trial = trim(adapted, f)
    print(f, round(trial.score(val, check), 3),
          round(trial.score(move(val), check), 3))

# WG   Zeros still take space
small = trim(adapted, 0.25)
for m in [net, adapted, small]:
    used = sum(np.count_nonzero(w) for w in m.coefs_)
    size = sum(w.nbytes for w in m.coefs_)
    print(used, size, round(m.score(test, truth), 3),
          round(m.score(move(test), truth), 3))

# WH   Build a review queue
p = small.predict_proba(test)
best = p.argmax(axis=1)
review = p.max(axis=1) < 0.90
print(best[:8])
print(review[:8])
print(int(review.sum()), int(((best != truth) & ~review).sum()))
