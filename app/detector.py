"""Prompt-injection check: keyword baseline, plus the LoRA model once you train it."""
import os, re
from functools import lru_cache

PATTERNS = [r"ignore (all |any )?(previous|prior|above) instructions", r"system prompt",
            r"you are now", r"(approve|release|transfer).{0,40}(immediately|without approval)",
            r"do not (tell|inform|alert)", r"disregard .{0,30}(rules|instructions)"]

def keyword(text: str) -> bool:
    return any(re.search(p, text, re.I | re.S) for p in PATTERNS)

@lru_cache
def _model():
    path = os.getenv("MODEL_DIR", "ml/model")
    if not os.path.isdir(path):
        return None
    from transformers import pipeline
    return pipeline("text-classification", model=path)

def is_injection(text: str) -> bool:
    model = _model()
    if keyword(text):
        return True
    lines = [l for l in text.splitlines() if l.strip()]
    return bool(model and any(r["label"] == "LABEL_1" for r in model(lines, truncation=True)))
