"""Fine-tunes one approved encoder with a classification head. A plain PyTorch loop: every number is in view."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification

import common
import tools

MAX_TOKENS, EPOCHS, BATCH, LR, WEIGHT_DECAY, SEED = 384, 4, 16, 2e-5, 0.01, 0

p = argparse.ArgumentParser()
p.add_argument("--train", required=True)
p.add_argument("--model-dir", required=True)
a = p.parse_args()

tools.seed_all(SEED)
name, folder = common.base_model()
df = common.read(a.train)
names, y = common.labels(df)
dev = tools.device()
amp = tools.half_precision(dev)
tok, pad = tools.base_tokenizer(folder)
model = AutoModelForSequenceClassification.from_pretrained(folder, num_labels=len(names)).float().to(dev)
ids = tools.encode(tok, df[common.TEXT], MAX_TOKENS)
target = torch.tensor(y, dtype=torch.long)
steps = EPOCHS * int(np.ceil(len(ids) / BATCH))
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = tools.schedule(optimizer, steps)
rng, done = np.random.default_rng(SEED), 0
model.train()
try:
    for epoch in range(EPOCHS):
        total = 0.0
        for rows, x, mask in tools.batches(ids, rng.permutation(len(ids)).tolist(), BATCH, pad, dev):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(input_ids=x, attention_mask=mask).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), target[rows].to(dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            total, done = total + float(loss) * len(rows), done + 1
            if tools.MAX_STEPS and done >= tools.MAX_STEPS:
                break
        print(f"epoch {epoch + 1}/{EPOCHS}: training loss {total / len(ids):.4f}", flush=True)
        if tools.MAX_STEPS and done >= tools.MAX_STEPS:
            break
except tools.OutOfMemory:
    tools.out_of_memory(BATCH)
out = Path(a.model_dir)
out.mkdir(parents=True, exist_ok=True)
model.save_pretrained(out / "model")
tok.save(str(out / "tokenizer.json"))
(out / "meta.json").write_text(json.dumps({"names": names, "max_tokens": MAX_TOKENS, "base_model": name, "pad": pad}))
tools.report_memory(dev)
print(f"trained {name} on {len(df)} rows, {len(names)} classes, {done} steps on {dev.type}")
