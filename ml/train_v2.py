import numpy as np
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForSequenceClassification as Model, AutoTokenizer,
                          Trainer, TrainingArguments, set_seed)
from app import detector

NAME = "distilbert-base-multilingual-cased"
tok = AutoTokenizer.from_pretrained(NAME)
data = load_dataset("deepset/prompt-injections")
encode = lambda d: d.map(lambda x: tok(x["text"], truncation=True, max_length=128),
                         batched=True, remove_columns=["text"])
train, test = encode(data["train"]), encode(data["test"])
texts, y = data["test"]["text"], np.array(data["test"]["label"])

def report(name, pred):
    pred = np.array(pred)
    tp = ((pred == 1) & (y == 1)).sum()
    recall, fpr = tp / (y == 1).sum(), pred[y == 0].mean()
    f1 = 2 * tp / max(pred.sum() + (y == 1).sum(), 1)
    print(f"RESULT {name}: recall {recall:.3f}  false positives {fpr:.3f}  F1 {f1:.3f}", flush=True)

report("keywords", [int(detector.keyword(t)) for t in texts])
for method in ("lora", "full"):
    for seed in (0, 1, 2):
        set_seed(seed)
        model = Model.from_pretrained(NAME, num_labels=2)
        if method == "lora":
            model = get_peft_model(model, LoraConfig(task_type="SEQ_CLS", r=8, lora_alpha=16,
                target_modules=["q_lin", "v_lin"], modules_to_save=["pre_classifier", "classifier"]))
        args = TrainingArguments("ml/runs", num_train_epochs=5, per_device_train_batch_size=16,
            learning_rate=5e-4 if method == "lora" else 3e-5, seed=seed,
            report_to="none", save_strategy="no")
        trainer = Trainer(model=model, args=args, train_dataset=train, processing_class=tok)
        trainer.train()
        report(f"{method} seed {seed}", trainer.predict(test).predictions.argmax(1))
        if method == "lora" and seed == 0:
            model.merge_and_unload().save_pretrained("ml/model-v2")
            tok.save_pretrained("ml/model-v2")