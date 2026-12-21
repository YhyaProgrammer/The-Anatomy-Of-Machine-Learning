# The Anatomy of Machine Learning  /  Matplotlib and Seaborn

# 13A   Draw a residual plot
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
size = np.arange(1, 8)
error = np.array([2, 0, -1, -2, -1, 1, 4])
fig, ax = plt.subplots(figsize=(6, 3))
sns.scatterplot(x=size, y=error, ax=ax)
ax.axhline(0, color="gray")
ax.set(xlabel="Sheets", ylabel="Actual minus predicted (min)")
fig.savefig("residuals.png", bbox_inches="tight")
plt.close(fig)
print("residuals.png", len(error))

# 13X   What a mean can hide
for v in [0,0.5,1,2]:
    value = (error-v).mean()
    print(v, round(float(value), 4))
