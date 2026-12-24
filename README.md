# VaultAgent
A finance assistant where nothing is paid without a human's digital signature. Payments are simulated.

## Run
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python seed.py                   # prints two passwords once
    uvicorn app.main:app --reload    # open http://localhost:8000 (API docs at /docs)
    python -m pytest

## Demo
1. Log in as staff, upload the files in `samples/`, prepare a payment from `good.txt`.
2. Log in as approver (same browser), create a signing key, show payments, sign and approve.

## Train the detector (optional, downloads DistilBERT)
    pip install -r requirements-ml.txt
    python ml/train_lora.py          # then restart the server

## Threat model and limits
- The master key sits in a local file; production would use a KMS.
- File names, payment fields and vendor records are not encrypted.
- Deleting the newest audit entries is not detected unless the head hash is saved elsewhere.
- A stolen approver password before key registration lets an attacker register their own key.
- The detector can be bypassed; signatures and account matching are the real controls.
- No login rate limit and no HTTPS: run locally only.

## AI agent
Install Ollama, run `ollama pull qwen2.5:3b`, then use "Ask agent". For a hosted
OpenAI-compatible API set LLM_URL, LLM_KEY and LLM_MODEL. Masking covers only emails and long account numbers.

## Evaluate the detector
    python -m ml.evaluate

## Not built yet
MCP server, embedding search, React UI, PostgreSQL, ONNX export, full agent ablation study.
