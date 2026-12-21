# The Anatomy of Machine Learning  /  Statistics and distributions

# 8A   Three answers to “typical”
import numpy as np
times = np.array([4, 5, 5, 6, 6, 6, 7, 9, 24])
print(times.sum(), times.mean(), np.median(times))
print(np.bincount(times).argmax())

# 8B   How much do waits vary?
gaps = times - times.mean()
print(gaps)
print((gaps ** 2).sum(), times.var())
print(round(times.std(), 3), round(times.std(ddof=1), 3))

# 8C   A suspicious receipt
q1, middle, q3 = np.quantile(times, [0.25, 0.5, 0.75])
width = q3 - q1
limit = q3 + 1.5 * width
print(q1, middle, q3, limit)
print(times[times > limit])

# 8D   Where did the sixes go?
edges = [0, 5, 10, 15, 20, 25]
freq, bins = np.histogram(times, bins=edges)
print(freq)
print(np.round(freq / freq.sum(), 3))

# 8E   Averages have a distribution too
rng = np.random.default_rng(8)
for n in [4, 36]:
    groups = rng.choice(times, size=(6000, n), replace=True)
    averages = groups.mean(axis=1)
    print(n, round(averages.mean(), 2), round(averages.std(), 2))

# 8F   Do larger orders take longer?
sheets = np.array([1, 2, 3, 4, 5])
clock = np.array([5, 5, 8, 9, 13])
a = sheets - sheets.mean()
b = clock - clock.mean()
r = (a @ b) / np.sqrt((a @ a) * (b @ b))
print(a @ b, round(r, 3))
print(round(np.corrcoef(sheets, clock)[0, 1], 3))
