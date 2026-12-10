#!/usr/bin/env python3
"""
Task 7: evaluate an open LLM on SNLI (NLI) with prompting and compute accuracy.

Usage examples:
  python nli_llm_eval.py --data /path/to/snli_1.0_test.jsonl --train /path/to/snli_1.0_train.jsonl \
      --model microsoft/Phi-3-mini-4k-instruct --shots 0 --limit 500
  python nli_llm_eval.py --data ... --train ... --shots 6          # few-shot
  python nli_llm_eval.py --data ... --train ... --shots 6          # full test set (no --limit)

Use the SAME split (test or dev) that the Bowman/LSTM reference accuracy was computed on.
Gold label '-' (no annotator consensus) is skipped, as in standard SNLI evaluation.
"""
import argparse
import json
import random
import re
import time
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LABELS = ["entailment", "neutral", "contradiction"]

INSTRUCTIONS = (
    "You are an expert at natural language inference. Given a PREMISE and a HYPOTHESIS, "
    "decide the relationship:\n"
    "- entailment: the hypothesis is definitely true given the premise.\n"
    "- contradiction: the hypothesis is definitely false given the premise.\n"
    "- neutral: the hypothesis might be true or false; the premise does not decide it.\n"
    "Reply with EXACTLY ONE WORD: entailment, neutral, or contradiction."
)


def load_jsonl(path, limit=None, seed=0, shuffle=False):
    """Reads SNLI as .jsonl OR as the raw tab-separated .txt (same fields, same row order)."""
    rows = []
    with open(path, encoding="utf-8") as f:
        if path.endswith(".txt"):
            import csv
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                if r["gold_label"] in LABELS:        # drops '-' items
                    rows.append((r["sentence1"], r["sentence2"], r["gold_label"]))
        else:
            for line in f:
                r = json.loads(line)
                if r["gold_label"] in LABELS:        # drops '-' items
                    rows.append((r["sentence1"], r["sentence2"], r["gold_label"]))
    if shuffle:
        random.Random(seed).shuffle(rows)
    return rows[:limit] if limit else rows


def build_fewshot_block(train_rows, shots, seed):
    """Pick a label-balanced, fixed set of demonstrations."""
    if shots == 0:
        return ""
    rng = random.Random(seed)
    by_label = {l: [r for r in train_rows if r[2] == l] for l in LABELS}
    chosen = []
    for i in range(shots):
        chosen.append(rng.choice(by_label[LABELS[i % 3]]))
    rng.shuffle(chosen)
    lines = ["Here are some solved examples:\n"]
    for p, h, g in chosen:
        lines.append(f"PREMISE: {p}\nHYPOTHESIS: {h}\nANSWER: {g}\n")
    return "\n".join(lines) + "\n"


def make_prompt(premise, hypothesis, fewshot_block):
    return (f"{INSTRUCTIONS}\n\n{fewshot_block}Now classify this pair.\n"
            f"PREMISE: {premise}\nHYPOTHESIS: {hypothesis}\nANSWER:")


def parse_answer(text):
    """Custom parser: map free-form model output to a label, or None if unparsable."""
    t = text.lower()
    # earliest mention of a label wins (handles 'Entailment.' / 'The answer is neutral')
    hits = [(t.find(l), l) for l in LABELS if l in t]
    if hits:
        return min(hits)[1]
    # common synonyms
    if re.search(r"\b(entails?|entailed|yes|true)\b", t):
        return "entailment"
    if re.search(r"\b(contradicts?|contradicted|no|false)\b", t):
        return "contradiction"
    if re.search(r"\b(maybe|unknown|undetermined|unclear)\b", t):
        return "neutral"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="SNLI jsonl to evaluate (test or dev)")
    ap.add_argument("--train", help="SNLI train jsonl, needed when --shots > 0")
    ap.add_argument("--model", default="microsoft/Phi-3-mini-4k-instruct")
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="evaluate a random subset of N")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="nli_llm_results")
    args = ap.parse_args()

    data = load_jsonl(args.data, args.limit, args.seed, shuffle=bool(args.limit))
    fewshot = ""
    if args.shots:
        assert args.train, "--train is required for few-shot"
        fewshot = build_fewshot_block(load_jsonl(args.train, 20000, args.seed, True),
                                      args.shots, args.seed)
    print(f"Evaluating {len(data)} examples, {args.shots}-shot, model={args.model}")

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"                        # required for batched generation
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map="auto",
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
    model.eval()

    preds, raws = [], []
    t0 = time.time()
    for i in range(0, len(data), args.batch):
        batch = data[i:i + args.batch]
        texts = [tok.apply_chat_template(
                    [{"role": "user", "content": make_prompt(p, h, fewshot)}],
                    tokenize=False, add_generation_prompt=True) for p, h, _ in batch]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=8, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for seq in out:
            raw = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            raws.append(raw)
            preds.append(parse_answer(raw))
        if (i // args.batch) % 10 == 0:
            print(f"  {min(i + args.batch, len(data))}/{len(data)}  ({time.time() - t0:.0f}s)")

    gold = [g for _, _, g in data]
    n = len(gold)
    correct = sum(p == g for p, g in zip(preds, gold))
    unparsed = sum(p is None for p in preds)
    parsed = n - unparsed
    correct_parsed = correct / parsed if parsed else 0.0
    conf = Counter((g, p if p else "UNPARSED") for g, p in zip(gold, preds))

    metrics = dict(model=args.model, shots=args.shots, n=n,
                   accuracy=correct / n,                       # unparsable counts as wrong
                   accuracy_on_parsed=correct_parsed,
                   unparsed=unparsed,
                   confusion={f"{g}->{p}": c for (g, p), c in sorted(conf.items())},
                   majority_baseline=max(Counter(gold).values()) / n)
    print("\n" + json.dumps(metrics, indent=2))
    print(f"\nACCURACY: {metrics['accuracy']:.4f}  (unparsable answers counted as wrong: {unparsed})")

    with open(f"{args.out}_{args.shots}shot_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(f"{args.out}_{args.shots}shot_predictions.jsonl", "w") as f:
        for (p, h, g), raw, pred in zip(data, raws, preds):
            f.write(json.dumps(dict(premise=p, hypothesis=h, gold=g, raw=raw, pred=pred)) + "\n")


if __name__ == "__main__":
    main()
