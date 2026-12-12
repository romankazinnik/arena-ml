"""Trains LoRA adapters and a classification head on one approved small language model. A plain PyTorch loop."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import common
import llm
import tools

MAX_TOKENS, EPOCHS, BATCH, ACCUMULATE, SEED = 384, 3, 4, 4, 0      # effective batch = BATCH x ACCUMULATE
LR, HEAD_LR, WEIGHT_DECAY = 1e-4, 1e-3, 0.01
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05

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
model = llm.body(folder, dev)
adapters = llm.add_adapters(model, LORA_R, LORA_ALPHA, LORA_DROPOUT, dev)
head = torch.nn.Linear(model.config.hidden_size, len(names)).to(dev)
ids = tools.encode(tok, df[common.TEXT], MAX_TOKENS)
target = torch.tensor(y, dtype=torch.long)
trained = [p for m in adapters.values() for p in (m.a.weight, m.b.weight)]
optimizer = torch.optim.AdamW([{"params": trained, "lr": LR}, {"params": head.parameters(), "lr": HEAD_LR}],
                              weight_decay=WEIGHT_DECAY)
per_epoch = int(np.ceil(len(ids) / BATCH))
scheduler = tools.schedule(optimizer, EPOCHS * int(np.ceil(per_epoch / ACCUMULATE)))
rng, done = np.random.default_rng(SEED), 0
model.train()
try:
    for epoch in range(EPOCHS):
        total = 0.0
        order = rng.permutation(len(ids)).tolist()
        for i, (rows, x, mask) in enumerate(tools.batches(ids, order, BATCH, pad, dev), start=1):
            loss = torch.nn.functional.cross_entropy(head(llm.last_token(model, x, mask, amp)), target[rows].to(dev))
            (loss / ACCUMULATE).backward()
            total += float(loss) * len(rows)
            if i % ACCUMULATE == 0 or i == per_epoch:
                torch.nn.utils.clip_grad_norm_(trained + list(head.parameters()), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                done += 1
                if tools.MAX_STEPS and done >= tools.MAX_STEPS:
                    break
        print(f"epoch {epoch + 1}/{EPOCHS}: training loss {total / len(ids):.4f}", flush=True)
        if tools.MAX_STEPS and done >= tools.MAX_STEPS:
            break
except tools.OutOfMemory:
    tools.out_of_memory(BATCH)
out = Path(a.model_dir)
out.mkdir(parents=True, exist_ok=True)
# Saved: the adapters and the head only (a few MB). The base model stays in the models folder.
torch.save({"adapters": llm.adapter_weights(adapters), "head": {k: v.cpu() for k, v in head.state_dict().items()}},
           out / "adapters.pt")
tok.save(str(out / "tokenizer.json"))
(out / "meta.json").write_text(json.dumps({"names": names, "max_tokens": MAX_TOKENS, "base_model": name,
                                            "hidden_size": int(model.config.hidden_size), "lora_r": LORA_R,
                                            "lora_alpha": LORA_ALPHA, "pad": pad}))
tools.report_memory(dev)
print(f"trained adapters on {name}: {len(df)} rows, {len(names)} classes, {done} steps on {dev.type}")
