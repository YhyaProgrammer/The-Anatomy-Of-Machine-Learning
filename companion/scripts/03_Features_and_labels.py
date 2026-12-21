# The Anatomy of Machine Learning  /  Features and labels

# 3A   A picture becomes a row
import numpy as np
from sklearn.datasets import load_digits
digits = load_digits()
X, y = digits.data, digits.target
print(digits.images.shape, X.shape, y.shape)
print(y[:10])
print(X[0, :8].astype(int))

# 3B   Seal the answer envelopes
from sklearn.model_selection import train_test_split
A, B, a, b = train_test_split(
    X, y, test_size=0.2, random_state=7, stratify=y
)
print(A.shape, B.shape)
print(np.bincount(b))

# 3C   Ask the nearest three
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(A, a)
guess = knn.predict(B)
print(guess[:10])
print(b[:10])
print(int((guess == b).sum()), len(b))

# 3D   Inspect a wrong answer
wrong = np.flatnonzero(guess != b)
i = wrong[0]
dist, ids = knn.kneighbors(B[i:i+1])
print(i, b[i], guess[i])
print(a[ids[0]])
print(dist[0].round(1))

# 3E   An impressive fraud
from sklearn.tree import DecisionTreeClassifier
leaky = DecisionTreeClassifier(random_state=7)
leaky.fit(a[:, None], a)
print(leaky.score(b[:, None], b))
print(round(leaky.score(np.zeros_like(b[:, None]), b), 3))

# 3F   Move the camera by one cell
grid = B.reshape(-1, 8, 8)
moved = np.zeros_like(grid)
moved[:, :, 1:] = grid[:, :, :-1]
shifted = moved.reshape(-1, 64)
print(round(knn.score(B, b), 3))
print(round(knn.score(shifted, b), 3))
