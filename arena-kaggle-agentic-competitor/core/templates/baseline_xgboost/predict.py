import argparse
from pathlib import Path

import joblib

import common

p = argparse.ArgumentParser()
p.add_argument("--model-dir", required=True)
p.add_argument("--input", required=True)
p.add_argument("--output", required=True)
a = p.parse_args()

saved = joblib.load(Path(a.model_dir) / "model.joblib")
df = common.read(a.input)
proba = saved["model"].predict_proba(common.transform(df, saved["plan"]))
common.write(a.output, df[common.ID], proba, saved.get("names"))
