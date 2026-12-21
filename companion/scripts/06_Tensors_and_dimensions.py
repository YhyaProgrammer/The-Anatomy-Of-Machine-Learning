# The Anatomy of Machine Learning  /  Tensors and dimensions

# 6A   Locate one square
import numpy as np
badges = np.array([[[0, 1, 2], [3, 4, 5]],
                   [[5, 4, 3], [2, 1, 0]]])
print(badges.shape, badges.ndim, badges.size)
print(badges[1, 0, 2])

# 6B   Keep a batch of one
print(badges[0].shape, badges[:1].shape)
print(badges[:, :, 1])
print(badges[:, 0, :])

# 6C   Pack a picture into a row
flat = badges.reshape(2, -1)
restored = flat.reshape(2, 2, 3)
print(flat)
print(np.array_equal(restored, badges))

# 6D   Move an axis without scrambling ink
ink = np.stack([badges, 5 - badges], axis=-1)
channels_first = ink.transpose(0, 3, 1, 2)
print(ink.shape, channels_first.shape)
print(ink[0, 1, 2, :])
print(channels_first[0, :, 1, 2])

# 6E   Which average did you ask for?
print(badges.mean(axis=0))
print(badges.mean(axis=(1, 2)))
print(badges.mean(axis=2))

# 6F   A bug with the right shape
table = np.array([[1, 4], [5, 10]])
means = table.mean(axis=1)
wrong = table - means
right = table - means[:, None]
print(means)
print(wrong.mean(axis=1))
print(right.mean(axis=1))
