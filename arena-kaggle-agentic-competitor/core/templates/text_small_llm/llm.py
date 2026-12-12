"""The model both scripts build: a frozen small language model with LoRA adapters and a classification head.

LoRA is written out here in a few lines (no extra library): each chosen linear layer W keeps its frozen
weights and gets a small trainable update, W x + (alpha / r) * B(A(x)), with A and B of rank r.
"""
import torch
from transformers import AutoModel

import tools


def body(folder, dev):
    """The language model without its word-prediction layer, frozen, in half precision on a GPU that supports it."""
    model = AutoModel.from_pretrained(folder)
    model.requires_grad_(False)
    return model.to(device=dev, dtype=torch.bfloat16 if tools.half_precision(dev) else torch.float32)


class LoRA(torch.nn.Module):
    """A frozen linear layer plus its trainable low-rank update (kept in float32)."""

    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        self.a = torch.nn.Linear(base.in_features, r, bias=False)
        self.b = torch.nn.Linear(r, base.out_features, bias=False)
        torch.nn.init.kaiming_uniform_(self.a.weight, a=5 ** 0.5)
        torch.nn.init.zeros_(self.b.weight)                  # the update starts at zero: training starts from the base model
        self.scale, self.drop = alpha / r, torch.nn.Dropout(dropout)

    def forward(self, x):
        y = self.base(x)
        return y + (self.b(self.a(self.drop(x).to(self.a.weight.dtype))) * self.scale).to(y.dtype)


def add_adapters(model, r, alpha, dropout, dev):
    """Wraps the attention projection layers of the model. Returns the adapters as {layer name: LoRA}."""
    last = {n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    targets = next((set(w) for w in (("q_proj", "v_proj"), ("query", "value"), ("q_lin", "v_lin")) if set(w) <= last), None)
    if targets is None:
        raise SystemExit(f"no attention projection layers found to attach adapters to; linear layers: {sorted(last)[:20]}")
    adapters = {}
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in targets and isinstance(child, torch.nn.Linear):
                wrapped = LoRA(child, r, alpha, dropout).to(dev)   # moves the new A and B; the frozen layer keeps its precision
                setattr(module, child_name, wrapped)
                adapters[f"{name}.{child_name}"] = wrapped
    return adapters


def adapter_weights(adapters):
    return {f"{name}.{part}": getattr(m, part).weight.detach().cpu() for name, m in adapters.items() for part in ("a", "b")}


def load_adapter_weights(adapters, saved):
    for name, m in adapters.items():
        for part in ("a", "b"):
            getattr(m, part).weight.data.copy_(saved[f"{name}.{part}"])


def last_token(model, x, mask, amp):
    """The model's output at the last real token of every text, as float32."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        hidden = model(input_ids=x, attention_mask=mask).last_hidden_state
    return hidden[torch.arange(len(x), device=x.device), mask.sum(dim=1) - 1].float()
