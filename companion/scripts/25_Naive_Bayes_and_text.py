# The Anatomy of Machine Learning  /  Naive Bayes and text

# 25A   Learn a vocabulary and a classifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
notes = ["paper stuck","roller stuck","order paper","order ink"]
vec = CountVectorizer()
X = vec.fit_transform(notes)
m = MultinomialNB(alpha=1).fit(X,[1,1,0,0])
print(vec.get_feature_names_out().tolist())
print(m.predict(vec.transform(["paper stuck","order ink"])))

# 25X   Repeat the evidence
for v in [0,1,2,3]:
    value = m.predict_proba(vec.transform(["paper "+"stuck "*v]))[0,1]
    print(v, round(float(value), 4))
