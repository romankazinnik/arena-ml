"""Reference for a text task: word and character counts with one logistic regression. Made by the system in round 0; also the starting point for the rung 'counts'."""
import argparse
from pathlib import Path

import joblib
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import common

p = argparse.ArgumentParser()
p.add_argument("--train", required=True)
p.add_argument("--model-dir", required=True)
a = p.parse_args()

df = common.read(a.train)
names, y = common.labels(df)
words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, max_features=100000, sublinear_tf=True)
X = hstack([words.fit_transform(df[common.TEXT]), chars.fit_transform(df[common.TEXT])]).tocsr()
model = LogisticRegression(C=10.0, max_iter=2000)
model.fit(X, y)
Path(a.model_dir).mkdir(parents=True, exist_ok=True)
joblib.dump({"words": words, "chars": chars, "model": model, "names": names}, Path(a.model_dir) / "model.joblib")
print(f"trained on {len(df)} rows, {X.shape[1]} word and character counts, {len(names)} classes")
