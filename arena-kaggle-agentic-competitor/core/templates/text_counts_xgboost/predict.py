import argparse
from pathlib import Path

import joblib
from scipy.sparse import hstack

import common

p = argparse.ArgumentParser()
p.add_argument("--model-dir", required=True)
p.add_argument("--input", required=True)
p.add_argument("--output", required=True)
a = p.parse_args()

saved = joblib.load(Path(a.model_dir) / "model.joblib")
df = common.read(a.input)
X = hstack([saved["words"].transform(df[common.TEXT]), saved["chars"].transform(df[common.TEXT])]).tocsr()
common.write(a.output, df[common.ID], saved["model"].predict_proba(X), saved["names"])
