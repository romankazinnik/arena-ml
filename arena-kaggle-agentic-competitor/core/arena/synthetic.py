"""A small synthetic competition for the self-test. No real data."""
import numpy as np
import pandas as pd


def make(n_train=6000, n_test=2500, seed=0, text_target=False, with_time=True, positive_rate=0.06):
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    country = rng.choice(["AA", "BB", "CC", "DD"], n, p=[.5, .25, .15, .10])
    device = rng.choice(["mobile", "desktop", "pos"], n, p=[.6, .3, .1])
    amount = np.round(np.exp(rng.normal(3.5, 1.0, n)), 2)
    attempts = rng.poisson(1.2, n) + 1
    account_age = np.where(rng.random(n) < 0.2, np.nan, rng.gamma(2.0, 200.0, n))
    night = (rng.random(n) < 0.2).astype(int)
    merchant = rng.integers(0, 300, n)
    z = (-4.0 + 2.0 * (attempts > 3) + 1.5 * night + 1.2 * (device == "pos") + 0.9 * np.log1p(amount) / 3
         + 1.8 * np.isnan(account_age) + rng.normal(0, 0.3, n))
    p = 1 / (1 + np.exp(-z))
    p *= positive_rate / p.mean()
    y = (rng.random(n) < np.clip(p, 0, 1)).astype(int)
    df = pd.DataFrame({
        "row_id": [f"r{i:06d}" for i in range(n)], "country": country, "device_type": device,
        "amount": amount, "payment_attempts": attempts, "account_age_days": account_age,
        "is_night": night, "merchant_id": [f"m{v:03d}" for v in merchant]})
    if with_time:
        start = pd.Timestamp("2025-01-01", tz="UTC")
        secs = np.sort(rng.integers(0, 60 * 86400, n))
        df["event_time"] = (start + pd.to_timedelta(secs, unit="s")).strftime("%Y-%m-%dT%H:%M:%SZ")
    df["label"] = np.where(y == 1, "fraud", "ok") if text_target else y
    train, test = df.iloc[:n_train].copy(), df.iloc[n_train:].drop(columns=["label"]).copy()
    return train, test, df.iloc[n_train:]["label"].copy()


CLASSES = ["alpha", "beta-2", "NA", "delta.4"]          # 'NA' on purpose: a class name must survive as text


def make_multiclass(n_train=4000, n_test=1500, seed=1):
    """A tabular task with four classes whose names are text. Returns (train, test, test labels)."""
    train, test, _ = make(n_train, n_test, seed, with_time=False)
    both = pd.concat([train.drop(columns=["label"]), test], ignore_index=True)
    rng = np.random.default_rng(seed + 100)
    z = np.column_stack([
        0.8 * (both["device_type"] == "pos") + 0.5 * both["is_night"],
        0.9 * np.log1p(both["amount"]) / 3 - 0.2,
        1.0 * (both["payment_attempts"] > 2),
        0.9 * both["account_age_days"].isna() + 0.3 * (both["country"] == "DD")]) + rng.gumbel(0, 0.7, (len(both), 4))
    both["label"] = np.array(CLASSES)[z.argmax(axis=1)]
    return (both.iloc[:n_train].copy(), both.iloc[n_train:].drop(columns=["label"]).copy(),
            both.iloc[n_train:]["label"].copy())


TEXT_CLASSES = ["writer-a.1", "writer-b", "writer-c.5-mini", "writer-d", "writer-e.2", "writer-f"]


def text_vocabulary():
    common = [f"word{i}" for i in range(150)]
    style = {c: [f"style{k}x{i}" for i in range(8)] for k, c in enumerate(TEXT_CLASSES)}
    return common, style


def make_text(groups=60, test_rows=3, seed=2):
    """A text task: every group (a prompt) has one passage per class; the test file has a few example rows only,
    as in a competition that scores hidden rows. Returns (train, test, test labels)."""
    rng = np.random.default_rng(seed)
    common, style = text_vocabulary()

    def passage(cls, topic):
        n = int(rng.integers(60, 120))
        kinds = rng.choice(3, n, p=[0.6, 0.25, 0.15])
        words = [common[int(rng.integers(len(common)))] if k == 0 else
                 style[cls][int(rng.integers(8))] if k == 1 else topic[int(rng.integers(len(topic)))] for k in kinds]
        return " ".join(words).capitalize() + "."

    rows = []
    for g in range(groups + 1):                          # the last group feeds the test file
        topic = [f"topic{g}x{i}" for i in range(6)]
        for cls in TEXT_CLASSES:
            rows.append({"id": f"{rng.integers(16**8):08x}{len(rows):04x}", "prompt_id": f"p{g:03d}",
                         "text": passage(cls, topic), "model": cls})
    df = pd.DataFrame(rows)
    train = df[df["prompt_id"] != f"p{groups:03d}"].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    last = df[df["prompt_id"] == f"p{groups:03d}"].head(test_rows)
    return train, last[["id", "text"]].reset_index(drop=True), last["model"].reset_index(drop=True)


def tiny_models(folder):
    """Two tiny untrained models with a tokenizer each, for the self-test of the GPU rungs on any machine:
    <folder>/tiny-encoder and <folder>/tiny-llm. Needs torch, transformers and tokenizers; downloads nothing."""
    import os
    from pathlib import Path
    os.environ.setdefault("TQDM_DISABLE", "1")            # no progress bars in the self-test's output
    import torch
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    from transformers import BertConfig, BertModel, LlamaConfig, LlamaModel, PreTrainedTokenizerFast
    torch.manual_seed(0)
    common, style = text_vocabulary()
    words = common + [w for ws in style.values() for w in ws] + [f"topic{g}x{i}" for g in range(80) for i in range(6)]
    folder = Path(folder)

    def tokenizer(special, **names):
        vocab = {w: i for i, w in enumerate(special + words + ["."])}
        tk = Tokenizer(models.WordLevel(vocab, unk_token=special[0]))
        tk.normalizer = normalizers.Lowercase()
        tk.pre_tokenizer = pre_tokenizers.Whitespace()
        if "cls_token" in names:
            tk.post_processor = processors.TemplateProcessing(
                single="[CLS] $A [SEP]", special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])])
        return PreTrainedTokenizerFast(tokenizer_object=tk, unk_token=special[0], **names), len(vocab)

    tok, size = tokenizer(["[UNK]", "[PAD]", "[CLS]", "[SEP]"], pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]")
    BertModel(BertConfig(vocab_size=size, hidden_size=48, num_hidden_layers=2, num_attention_heads=4,
                         intermediate_size=96, max_position_embeddings=512, pad_token_id=1)).save_pretrained(folder / "tiny-encoder")
    tok.save_pretrained(folder / "tiny-encoder")
    tok, size = tokenizer(["<unk>", "<eos>"], eos_token="<eos>")          # no pad token, like many language models
    LlamaModel(LlamaConfig(vocab_size=size, hidden_size=48, intermediate_size=96, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                           bos_token_id=None, eos_token_id=1, pad_token_id=None)).save_pretrained(folder / "tiny-llm")
    tok.save_pretrained(folder / "tiny-llm")
    return folder
