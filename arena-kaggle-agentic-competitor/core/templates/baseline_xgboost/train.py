"""Default XGBoost: no tuning, no feature work. The number to beat."""
import argparse
from pathlib import Path

import joblib
from xgboost import XGBClassifier

import common

p = argparse.ArgumentParser()
p.add_argument("--train", required=True)
p.add_argument("--model-dir", required=True)
a = p.parse_args()

df = common.read(a.train)
plan = common.fit_plan(df)
model = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                      tree_method="hist", n_jobs=common.CORES, random_state=0, verbosity=0)
names = common.classes(df)
model.fit(common.transform(df, plan), common.labels(df, names))
Path(a.model_dir).mkdir(parents=True, exist_ok=True)
joblib.dump({"plan": plan, "model": model, "names": names}, Path(a.model_dir) / "model.joblib")
print(f"trained on {len(df)} rows, {len(plan)} inputs")
