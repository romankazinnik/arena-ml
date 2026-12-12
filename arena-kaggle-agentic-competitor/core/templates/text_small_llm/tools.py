"""Plain PyTorch helpers shared by train.py and predict.py: seeds, the device, batches."""
import os
import random
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

MAX_STEPS = int(os.environ.get("ARENA_MAX_STEPS", "0"))      # the doctor sets it for a short trial; 0 = no cap
OutOfMemory = getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def half_precision(dev):
    """bfloat16 on a GPU that supports it (half the memory, same number range as float32); otherwise off.
    ARENA_HALF_PRECISION=0 in the executor's terminal switches it off (the doctor says when that is needed)."""
    return dev.type == "cuda" and torch.cuda.is_bf16_supported() and os.environ.get("ARENA_HALF_PRECISION", "1") != "0"


def base_tokenizer(folder):
    """(the model's tokenizer as a plain tokenizers object, the id used for padding).
    The plain object is used for training and prediction alike and is saved as one file, tokenizer.json,
    which every version of the tokenizers library reads."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(folder)
    plain = getattr(tok, "backend_tokenizer", None)
    if plain is None:
        raise SystemExit(f"the model in {folder} has no fast tokenizer (no tokenizer.json can be made for it)")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if pad is None:
        raise SystemExit(f"the tokenizer in {folder} has neither a padding token nor an end-of-text token")
    return plain, int(pad)


def saved_tokenizer(folder):
    return Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))


def encode(plain, texts, max_tokens):
    """Token ids of every text, cut at max_tokens. No padding yet: each batch is padded to its own longest text."""
    plain.enable_truncation(max_length=max_tokens)
    plain.no_padding()
    return [e.ids for e in plain.encode_batch(list(texts))]


def batches(ids, order, size, pad_id, dev):
    """Yields (row numbers, input_ids, attention_mask) for the rows in `order`, padded on the right."""
    for i in range(0, len(order), size):
        rows = order[i:i + size]
        width = max(len(ids[r]) for r in rows)
        x = torch.full((len(rows), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for j, r in enumerate(rows):
            x[j, :len(ids[r])] = torch.tensor(ids[r], dtype=torch.long)
            mask[j, :len(ids[r])] = 1
        yield rows, x.to(dev), mask.to(dev)


def by_length(ids):
    """Row numbers, longest text first: prediction batches then hold texts of similar length."""
    return sorted(range(len(ids)), key=lambda r: -len(ids[r]))


def schedule(optimizer, steps, warmup_share=0.1):
    """Learning rate: rises over the first steps, then falls in a straight line to zero."""
    warm = max(1, int(steps * warmup_share))
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))


def report_memory(dev):
    if dev.type == "cuda":
        print(f"GPU memory at the peak: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


def out_of_memory(batch):
    raise SystemExit(f"GPU out of memory with BATCH = {batch}. Halve BATCH in train.py and predict.py "
                     "(and double ACCUMULATE where there is one, to keep the same effective batch).")
