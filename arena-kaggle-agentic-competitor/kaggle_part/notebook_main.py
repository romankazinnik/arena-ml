# Inference notebook written by arena-kit. It trains nothing: it loads the model that was trained on the
# operator's machine, first reproduces a few stored predictions, then predicts the competition's test file.
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

# Leave empty to find the base model by its folder name. Set it to the folder that holds the base model's
# config.json when the model is attached under another name (the notebook prints the folders it can see).
BASE_MODEL_DIR = ""
# Filled in when the kit uploads this notebook by itself: the model whose bundle must be used. Empty = the bundle found.
EXPECT_MODEL = ""

INPUT = Path(os.environ.get("ARENA_NB_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("ARENA_NB_WORKING", "/kaggle/working"))


def stop(what, fix):
    raise SystemExit(f"FAIL  {what}\n      Fix: {fix}")


def find(name):
    """Every file called `name` under the input folder (links to folders are followed), shortest path first."""
    hits = [Path(d) / name for d, _, files in os.walk(INPUT, followlinks=True) if name in files]
    return sorted(hits, key=lambda p: (len(p.parts), str(p)))


def version(name):
    try:
        from importlib import metadata
        return metadata.version(name)
    except Exception:
        return "not installed"


# 1. The bundle (code, trained model, stored predictions) that was uploaded as a dataset.
marks = find("ARENA_BUNDLE")
if not marks:
    stop(f"no arena bundle found under {INPUT}",
         "in the notebook's right-hand panel choose Add Input and attach the dataset you uploaded from the bundle folder")
if EXPECT_MODEL:                                           # several bundles may be attached: take this model's
    marks = [m for m in marks if json.loads((m.parent / "bundle.json").read_text()).get("submission") == EXPECT_MODEL]
    if not marks:
        stop(f"no attached bundle holds the model {EXPECT_MODEL}", "attach the dataset that was uploaded for this model")
bundle = marks[0].parent
cfg = json.loads((bundle / "bundle.json").read_text())
print(f"PASS  bundle found: {bundle} (model {cfg['submission']}, kit {cfg['kit_version']})")
for lib, built in cfg["versions"].items():
    here = ".".join(str(v) for v in sys.version_info[:3]) if lib == "python" else version(lib)
    print(f"      {lib}: trained with {built}, this notebook has {here}")

# 2. The competition's test file.
found = [p for p in find(cfg["test_file"]) if bundle not in p.parents]
found.sort(key=lambda p: (cfg["slug"] not in str(p), len(p.parts)))
if not found:
    stop(f"no file called {cfg['test_file']} under {INPUT}", "choose Add Input and attach the competition's data")
test_file = found[0]
print(f"PASS  test file: {test_file}")

# 3. The base model, when the trained model is a set of adapters on top of one.
env = dict(os.environ, **cfg["env"], HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
           PYTHONDONTWRITEBYTECODE="1", TQDM_DISABLE="1")
tmp = WORK / "_arena_tmp"
shutil.rmtree(tmp, ignore_errors=True)
tmp.mkdir(parents=True)
if cfg.get("needs_base_model"):
    name = cfg["base_model"]
    configs = [p.parent for p in find("config.json") if bundle not in p.parents]
    def plain(text):                                       # Kaggle renames folders: Qwen3-0.6B-Base -> qwen3-0-6b-base
        return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")

    hits = [Path(BASE_MODEL_DIR)] if BASE_MODEL_DIR else (
        [d for d in configs if d.name == name]
        or [d for d in configs if any(plain(part).endswith(plain(name)) for part in d.relative_to(INPUT).parts)])
    if not hits or not (hits[0] / "config.json").exists():
        seen = sorted(str(d) for d in configs)
        stop(f"the base model '{name}' was not found under {INPUT}",
             "attach the base model with Add Input. If it is attached under another folder name, set BASE_MODEL_DIR "
             f"at the top of this notebook to its folder. Folders with a config.json that this notebook can see: {seen or 'none'}")
    (tmp / "models").mkdir()
    os.symlink(hits[0], tmp / "models" / name, target_is_directory=True)
    env["ARENA_MODELS_DIR"] = str(tmp / "models")
    print(f"PASS  base model: {hits[0]}")


def part(name):
    """A folder of the bundle. An upload from the command line can leave it as <name>.zip: it is unpacked then."""
    if (bundle / name).is_dir():
        return bundle / name
    if not (bundle / f"{name}.zip").exists():
        stop(f"the bundle {bundle} has no folder '{name}'", "upload the whole bundle folder again")
    with zipfile.ZipFile(bundle / f"{name}.zip") as z:
        z.extractall(tmp / "unzipped" / name)
    inner = tmp / "unzipped" / name
    return inner / name if (inner / name).is_dir() and len(list(inner.iterdir())) == 1 else inner


shutil.copytree(part("code"), tmp / "code")               # the input folder cannot be written to
model_dir = part("model")


def predict(inp, out):
    r = subprocess.run([sys.executable, "predict.py", "--model-dir", str(model_dir), "--input", str(inp),
                        "--output", str(out)], cwd=tmp / "code", env=env, capture_output=True, text=True)
    if r.returncode != 0 or not Path(out).exists():
        stop("predict.py failed:\n" + "\n".join((r.stdout + r.stderr).strip().splitlines()[-25:]),
             "read the lines above. A missing library means the notebook's image lacks something the model needs; "
             "a GPU error means the accelerator is off (Settings, Accelerator, GPU)")
    return pd.read_csv(out, dtype=str, keep_default_na=False, na_filter=False)


# 4. Self-check: the stored predictions of a few rows must come out again before anything is submitted.
idc, classes = cfg["id_column"], cfg.get("classes")
cols = classes if classes else [cfg["score_column"]]        # probabilities: one column per class
again = predict(bundle / "check_input.csv", tmp / "check.csv").set_index(idc)[cols]
want = pd.read_csv(bundle / "check_expected.csv", dtype=str, keep_default_na=False, na_filter=False).set_index(idc)[cols]
if cfg["value"] == "label":
    same = float((again.reindex(want.index)[cols[0]] == want[cols[0]]).mean())
    text = f"{int(round(same * len(want)))} of {len(want)} stored predictions reproduced"
    good = same >= cfg["min_agreement"]
else:
    worst = float((again.reindex(want.index).astype(float) - want.astype(float)).abs().to_numpy().max())
    text = f"largest difference from the stored predictions {worst:.2g} over {len(want)} rows"
    good = worst <= cfg["tolerance"]
if not good:
    stop(f"self-check: {text}; the bundle asks for {cfg['min_agreement']:.0%} agreement" if cfg["value"] == "label"
         else f"self-check: {text}; the bundle allows {cfg['tolerance']}",
         "the model does not behave here as it did on the training machine: compare the library versions printed above, "
         "and check that the attached base model is the same model the adapters were trained on")
print(f"PASS  self-check: {text}")

# 5. Predict the test file and write the submission in the competition's format, in the test file's row order.
if cfg.get("adapter"):                                    # the competition's own script shapes the raw file first
    import importlib.util
    spec = importlib.util.spec_from_file_location("arena_adapter", bundle / "adapter.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kind = test_file.suffix.lower()
    raw = pd.read_parquet(test_file) if kind == ".parquet" else pd.read_csv(test_file, sep="\t" if kind == ".tsv" else ",",
                                                                             low_memory=False)
    shaped = module.adapt(raw.copy())
    if len(shaped) != len(raw):
        stop(f"the adapter returned {len(shaped)} rows for the {len(raw)} rows of the test file", "send this line to the orchestrator chat")
    test_file = tmp / "test_adapted.csv"
    shaped.to_csv(test_file, index=False)
    print(f"PASS  adapter: {len(shaped)} test rows shaped, columns {list(shaped.columns)}")
pred = predict(test_file, tmp / "pred.csv")
ids = pd.read_csv(test_file, usecols=[idc], dtype=str, keep_default_na=False, na_filter=False)[idc]
if len(pred) != len(ids) or set(pred[idc]) != set(ids):
    stop(f"the predictions cover {len(pred)} rows and the test file has {len(ids)}", "send this line to the orchestrator chat")
pred = pred.set_index(idc).loc[ids].reset_index()
if cfg["value"] != "label":
    pred[cols] = pred[cols].astype(float)
if cfg.get("top_k"):                                      # the k most probable classes in one cell, best first
    best = (-pred[cols].to_numpy()).argsort(axis=1, kind="stable")[:, :cfg["top_k"]]
    pred = pd.DataFrame({idc: pred[idc], "top": [" ".join(cols[i] for i in row) for row in best]})
else:
    pred = pred[[idc] + cols]
pred.columns = cfg["output_columns"]
out = WORK / cfg["output_file"]
if out.suffix == ".parquet":
    pred.to_parquet(out, index=False)
else:
    pred.to_csv(out, index=False)
shutil.rmtree(tmp, ignore_errors=True)
print(f"PASS  wrote {out}: {len(pred)} rows, columns {list(pred.columns)}")
