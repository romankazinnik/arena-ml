"""Predicts with the adapters and the head saved by train.py. The base model is read from the models folder."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import common
import llm
import tools

BATCH = 16

p = argparse.ArgumentParser()
p.add_argument("--model-dir", required=True)
p.add_argument("--input", required=True)
p.add_argument("--output", required=True)
a = p.parse_args()

saved = Path(a.model_dir)
meta = json.loads((saved / "meta.json").read_text())
name, folder = common.base_model()
if name != meta["base_model"]:
    raise SystemExit(f"the adapters were trained on {meta['base_model']} but SUBMISSION.md names {name}")
dev = tools.device()
amp = tools.half_precision(dev)
tok = tools.saved_tokenizer(saved)
model = llm.body(folder, dev)
adapters = llm.add_adapters(model, meta["lora_r"], meta["lora_alpha"], 0.0, dev)
weights = torch.load(saved / "adapters.pt", map_location="cpu")
llm.load_adapter_weights(adapters, weights["adapters"])
head = torch.nn.Linear(meta["hidden_size"], len(meta["names"])).to(dev)
head.load_state_dict(weights["head"])
model.eval()
df = common.read(a.input)
ids = tools.encode(tok, df[common.TEXT], meta["max_tokens"])
proba = np.zeros((len(df), len(meta["names"])), dtype=np.float32)
try:
    with torch.inference_mode():
        for rows, x, mask in tools.batches(ids, tools.by_length(ids), BATCH, meta["pad"], dev):
            proba[rows] = torch.softmax(head(llm.last_token(model, x, mask, amp)), dim=1).cpu().numpy()
except tools.OutOfMemory:
    tools.out_of_memory(BATCH)
common.write(a.output, df[common.ID], proba, meta["names"])
