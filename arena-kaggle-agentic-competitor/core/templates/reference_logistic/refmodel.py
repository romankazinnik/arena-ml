"""The reference model's classes, in a module of their own so that a saved model can be loaded by predict.py."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class Prepare:
    """Numbers: clipped to the training 1st-99th percentile, missing -> median
    plus a 0/1 'was missing' column. Codes: one 0/1 column per frequent level."""

    def fit(self, X, y=None):
        self.spec = {}
        for c in X.columns:
            v = X[c].to_numpy()
            levels = None
            if (v[~np.isnan(v)] == np.round(v[~np.isnan(v)])).all() and len(np.unique(v[~np.isnan(v)])) <= 40:
                vals, counts = np.unique(v[~np.isnan(v)], return_counts=True)
                levels = [float(x) for x, n in zip(vals, counts) if n >= 50][:40]
            lo, med, hi = (np.nanpercentile(v, q) if not np.isnan(v).all() else 0.0 for q in (1, 50, 99))
            self.spec[c] = {"levels": levels, "lo": lo, "med": med, "hi": hi}
        return self

    def transform(self, X):
        cols = []
        for c, s in self.spec.items():
            v = X[c].to_numpy()
            if s["levels"] is not None:
                cols += [(v == lv).astype(float) for lv in s["levels"]]
            else:
                cols += [np.clip(np.where(np.isnan(v), s["med"], v), s["lo"], s["hi"]), np.isnan(v).astype(float)]
        return np.column_stack(cols) if cols else np.zeros((len(X), 1))


class Model:
    def __init__(self):
        self.prepare = Prepare()
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))

    def fit(self, X, y):
        self.clf.fit(self.prepare.fit(X).transform(X), y)
        return self

    def predict_proba(self, X):
        return self.clf.predict_proba(self.prepare.transform(X))
