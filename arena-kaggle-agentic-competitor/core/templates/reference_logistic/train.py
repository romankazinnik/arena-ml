"""Reference model: one logistic regression. Trained once, never submitted."""
import argparse
from pathlib import Path

import joblib

import common
from refmodel import Model

p = argparse.ArgumentParser()
p.add_argument("--train", required=True)
p.add_argument("--model-dir", required=True)
a = p.parse_args()
df = common.read(a.train)
plan = common.fit_plan(df)
names = common.classes(df)
model = Model().fit(common.transform(df, plan), common.labels(df, names))
Path(a.model_dir).mkdir(parents=True, exist_ok=True)
joblib.dump({"plan": plan, "model": model, "names": names}, Path(a.model_dir) / "model.joblib")
print(f"trained on {len(df)} rows, {len(plan)} inputs")
