"""
Task 8: fine-tune an open LLM as an NLI classifier (SNLI) with LoRA.
"""


import argparse
import json
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)
from peft import LoraConfig, TaskType, get_peft_model

LABELS = ["entailment", "neutral", "contradiction"]
L2I = {l: i for i, l in enumerate(LABELS)}


def load_snli(path, limit=None, seed=0, shuffle=False):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["gold_label"] in L2I:                       # drops '-' items
                rows.append((r["sentence1"], r["sentence2"], L2I[r["gold_label"]]))
    if shuffle:
        random.Random(seed).shuffle(rows)
    return rows[:limit] if limit else rows


class NLIData(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def make_collator(tok, max_len):
    def collate(batch):
        texts = [f"Premise: {p}\nHypothesis: {h}" for p, h, _ in batch]
        enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc["labels"] = torch.tensor([y for _, _, y in batch])
        return enc
    return collate


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    return {"accuracy": float((np.argmax(logits, axis=-1) == labels).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--train", default="/data/snli/snli_1.0_train.jsonl")
    ap.add_argument("--dev", default="/data/snli/snli_1.0_dev.jsonl")
    ap.add_argument("--test", default=None, help="optional: also evaluate on this split at the end")
    ap.add_argument("--train_n", type=int, default=50000, help="training subset size (None-like: use 0 for all)")
    ap.add_argument("--eval_n", type=int, default=0, help="limit dev examples during training (0 = all)")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--fp16", action="store_true", help="NOT for Pascal GPUs (very slow fp16)")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (saves memory)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/data/finetune_out")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    train_rows = load_snli(args.train, args.train_n or None, args.seed, shuffle=True)
    dev_rows = load_snli(args.dev, args.eval_n or None)
    print(f"train={len(train_rows)}  dev={len(dev_rows)}  model={args.model}")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"        # sequence-classification heads read the last non-pad token

    dtype = torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=3, id2label=dict(enumerate(LABELS)), label2id=L2I, dtype=dtype)
    model.config.pad_token_id = tok.pad_token_id
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    lora = LoraConfig(task_type=TaskType.SEQ_CLS, r=args.lora_r, lora_alpha=2 * args.lora_r,
                      lora_dropout=0.05, target_modules="all-linear")
    model = get_peft_model(model, lora)          # the new 'score' head is trained automatically
    for p in model.parameters():                 # trainable params must be fp32 for mixed precision
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch * 2,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        fp16=args.fp16, bf16=args.bf16,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        logging_steps=50,
        remove_unused_columns=False,             # our collator needs the raw text
        report_to="none",
        seed=args.seed,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=NLIData(train_rows),
                      eval_dataset=NLIData(dev_rows), data_collator=make_collator(tok, args.max_len),
                      compute_metrics=compute_metrics)
    trainer.train()

    # ---- final evaluation on the FULL dev set (same split as the Bowman reference) ----
    full_dev = load_snli(args.dev)
    pred = trainer.predict(NLIData(full_dev))
    preds = pred.predictions.argmax(-1)
    gold = np.array([y for _, _, y in full_dev])
    acc = float((preds == gold).mean())
    conf = {f"{LABELS[g]}->{LABELS[p]}": int(((gold == g) & (preds == p)).sum())
            for g in range(3) for p in range(3)}
    metrics = dict(model=args.model, train_examples=len(train_rows), epochs=args.epochs,
                   lr=args.lr, lora_r=args.lora_r, dev_n=len(full_dev), dev_accuracy=acc, confusion=conf)
    print(json.dumps(metrics, indent=2))
    print(f"\nDEV ACCURACY: {acc:.4f}")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "finetune_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(args.out, "dev_predictions.jsonl"), "w") as f:   # file order, '-' removed
        for (p, h, g), pr in zip(full_dev, preds):
            f.write(json.dumps(dict(premise=p, hypothesis=h, gold=LABELS[g], pred=LABELS[int(pr)])) + "\n")

    if args.test:
        test_rows = load_snli(args.test)
        tp = trainer.predict(NLIData(test_rows)).predictions.argmax(-1)
        tacc = float((tp == np.array([y for _, _, y in test_rows])).mean())
        print(f"TEST ACCURACY: {tacc:.4f}")
        with open(os.path.join(args.out, "test_metrics.json"), "w") as f:
            json.dump(dict(test_n=len(test_rows), test_accuracy=tacc), f, indent=2)

    trainer.save_model(os.path.join(args.out, "final"))      # LoRA adapter + classification head


if __name__ == "__main__":
    main()
