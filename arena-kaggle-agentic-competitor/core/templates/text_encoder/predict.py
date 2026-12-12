"""Predicts with the fine-tuned encoder saved by train.py. Needs nothing but the model folder."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification

import common
import tools

BATCH = 32

p = argparse.ArgumentParser()
p.add_argument("--model-dir", required=True)
p.add_argument("--input", required=True)
p.add_argument("--output", required=True)
a = p.parse_args()

saved = Path(a.model_dir)
meta = json.loads((saved / "meta.json").read_text())
dev = tools.device()
amp = tools.half_precision(dev)
tok = tools.saved_tokenizer(saved)
model = AutoModelForSequenceClassification.from_pretrained(saved / "model").float().to(dev).eval()
df = common.read(a.input)
ids = tools.encode(tok, df[common.TEXT], meta["max_tokens"])
proba = np.zeros((len(df), len(meta["names"])), dtype=np.float32)
try:
    with torch.inference_mode():
        for rows, x, mask in tools.batches(ids, tools.by_length(ids), BATCH, meta["pad"], dev):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(input_ids=x, attention_mask=mask).logits
            proba[rows] = torch.softmax(logits.float(), dim=1).cpu().numpy()
except tools.OutOfMemory:
    tools.out_of_memory(BATCH)
common.write(a.output, df[common.ID], proba, meta["names"])
