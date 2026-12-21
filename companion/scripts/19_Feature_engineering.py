# The Anatomy of Machine Learning  /  Feature engineering

# 19A   Handle a new category
from sklearn.preprocessing import OneHotEncoder
paper = [["plain"], ["matte"], ["gloss"]]
enc = OneHotEncoder(handle_unknown="ignore",
                    sparse_output=False).fit(paper)
print(enc.get_feature_names_out(["paper"]).tolist())
print(enc.transform([["matte"], ["linen"]]))

# 19X   A vocabulary audit
for v in ["matte","linen","plain","Gloss"]:
    value = enc.transform([[v]]).sum()
    print(v, round(float(value), 4))
