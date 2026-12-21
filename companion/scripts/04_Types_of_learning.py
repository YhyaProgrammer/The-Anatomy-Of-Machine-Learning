# The Anatomy of Machine Learning  /  Types of learning

# 4A   One column, two tasks
import numpy as np
time = np.array([5, 5, 8, 9, 13])
urgent = time > 8
print(urgent)
print(int(urgent.sum()))

# 4B   Sort without an answer key
from sklearn.cluster import KMeans
jobs = np.array([[2], [3], [4], [12], [13], [14]])
km = KMeans(n_clusters=2, n_init=10, random_state=7)
km.fit(jobs)
centers = km.cluster_centers_.ravel()
print(np.sort(centers))
print(centers[km.labels_])

# 4C   Hide the next item
from collections import Counter
stream = "ABABACAB"
pairs = list(zip(stream, stream[1:]))
after_a = Counter(v for u, v in pairs if u == "A")
print(pairs[:3])
print(after_a.most_common())

# 4D   When feedback is a reward
value = 0.0
for reward in [4, 0, 4]:
    surprise = reward - value
    value += 0.5 * surprise
    print(reward, value)

# 4E   Why try the other machine?
scores = [1.0, 0.0]
fixed_rewards = [1, 4]
for turn in range(4):
    choice = 1 if turn == 2 else int(np.argmax(scores))
    scores[choice] += 0.5 * (fixed_rewards[choice] - scores[choice])
    print(turn, choice, scores)
