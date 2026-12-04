"""P3 stress test: sentence 1 rewritten by a paraphrase model (T5), sentence 2 kept. If the rewrite keeps the meaning
the label cannot change, so a changed prediction is a robustness failure. Each pair is scored by the system of the
fold it was validated in (its adapter, threshold or P2 model), on the original and the rewritten pair.
-> results/p3/paraphrase_table.csv, paraphrase_predictions.csv (per pair), paraphrase_samples.csv (rewrites to
check by hand), paraphrased.json (cache). If paraphrase_check.csv (the hand check: id, meaning_kept Y/B/N) exists,
flips are also counted on the rows whose rewrite kept the meaning -> paraphrase_kept_table.csv.
"""

import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from paws.config import P3Config, p2_variant, variant_parser
from paws.data import SEP, load_pairs, split_pair
from paws.llm import INSTRUCTIONS, LLMClassifier

PARAPHRASER = "humarin/chatgpt_paraphraser_on_T5_base"
# (name of the saved system in results/p3/cv, model, instruction, uses fold adapters)
LLM_SYSTEMS = [("lora", "qwen-0.5b", "default", True), ("0shot+minimal", "qwen-0.5b", "minimal", False),
               ("qwen-1.5b+0shot", "qwen-1.5b", "default", False)]

parser = argparse.ArgumentParser()
parser.add_argument("--size", type=int, default=1000, help="test pairs (sampled from the 20k CV pairs)")
args = parser.parse_args()

cfg = P3Config()
pairs = load_pairs(cfg)
cv = cfg.results_dir / "cv"
fold_of = {i: f["fold"] for f in json.loads((cv / "lora.json").read_text())["folds"] for i in f["validation_ids"]}
ids = sorted(random.Random(0).sample(range(len(pairs)), args.size))
gold = np.array([pairs[i][1] for i in ids])

start, done, total = time.time(), 0, args.size * (1 + 2 * (len(LLM_SYSTEMS) + 1))
next_report = 0.05


def progress(n: int) -> None:
    global done, next_report
    done += n
    if done / total >= next_report:
        elapsed = time.time() - start
        print(f"PROGRESS {100 * done / total:.0f}% elapsed {elapsed / 60:.1f} min, "
              f"ETA {elapsed * (total - done) / done / 60:.1f} min", flush=True)
        next_report += 0.05


cache = cfg.results_dir / "paraphrased.json"
if cache.exists() and json.loads(cache.read_text())["ids"] == ids:
    rewritten = json.loads(cache.read_text())["sentence1"]
    progress(args.size)
else:
    tokenizer = AutoTokenizer.from_pretrained(PARAPHRASER)
    model = AutoModelForSeq2SeqLM.from_pretrained(PARAPHRASER).to(cfg.device).eval()
    rewritten = []
    for b in range(0, len(ids), 32):
        batch = ["paraphrase: " + split_pair(pairs[i][0])[0] for i in ids[b : b + 32]]
        encoded = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to(cfg.device)
        with torch.inference_mode():
            out = model.generate(**encoded, num_beams=4, max_new_tokens=128, repetition_penalty=1.2)
        rewritten += tokenizer.batch_decode(out, skip_special_tokens=True)
        progress(len(batch))
    cache.write_text(json.dumps({"ids": ids, "sentence1": rewritten}))
    del model
    torch.cuda.empty_cache()
originals = [pairs[i][0] for i in ids]
paraphrased = [s + SEP + split_pair(pairs[i][0])[1] for i, s in zip(ids, rewritten)]
unchanged = np.mean(["".join(split_pair(o)[0].split()) == "".join(s.split()) for o, s in zip(originals, rewritten)])  # ignores tokenisation
pd.DataFrame({"id": ids, "label": gold, "sentence1": [split_pair(o)[0] for o in originals], "rewritten": rewritten,
              "sentence2": [split_pair(o)[1] for o in originals]}).sample(50, random_state=0).to_csv(
    cfg.results_dir / "paraphrase_samples.csv", index=False)

by_fold = {fold: [j for j, i in enumerate(ids) if fold_of[i] == fold] for fold in sorted(set(fold_of.values()))}
predictions = {}  # system -> (original, paraphrased) predictions in the order of ids
for name, model_key, instruction, adapters in LLM_SYSTEMS:
    cal = cv / f"{name}+cal.json"
    thresholds = {f["fold"]: f["threshold"] for f in json.loads(cal.read_text())["folds"]} if cal.exists() else {}
    original, changed = np.zeros(len(ids), int), np.zeros(len(ids), int)
    classifier = None
    for fold, rows in by_fold.items():
        if adapters or classifier is None:
            adapter = str(cfg.results_dir / "models" / name / f"fold-{fold}") if adapters else None
            classifier = LLMClassifier(model_key, cfg.device, adapter_path=adapter)
        for texts, target in ((originals, original), (paraphrased, changed)):
            p = np.array(classifier.predict([texts[j] for j in rows], INSTRUCTIONS[instruction], cfg.llm_batch_size)["p_paraphrase"])
            target[rows] = p >= thresholds.get(fold, 0.5)  # 0.5 = argmax over A/B
            progress(len(rows))
    predictions[name + ("+cal" if thresholds else "")] = (original, changed)
    del classifier
    torch.cuda.empty_cache()

# P2 best system, its fold models (as scripts/12_official_validation.py)
from paws.embeddings import PairTokenizer, load_embeddings
from paws.neural import encoder_patch
from paws.tutorial import part2

p2 = p2_variant(variant_parser().parse_args([]))
emb = load_embeddings(p2)
pair_tokenizer = PairTokenizer(p2, emb)
spec = json.loads((p2.results_dir / "cv" / "bilstm+siamese.json").read_text())["spec"]
original, changed = np.zeros(len(ids), int), np.zeros(len(ids), int)
for fold, rows in by_fold.items():
    path = p2.results_dir / "models" / "bilstm+siamese" / f"seed-{cfg.seeds[0]}" / f"fold-{fold}" / "model"
    with encoder_patch(spec["enc_type"], spec["siamese"], pair_tokenizer.sep_id, spec.get("bidirectional", False)):
        model = part2.experiment.load(str(path), emb, device=cfg.device)
    for texts, target in ((originals, original), (paraphrased, changed)):
        logprobs = part2.experiment.predict_logprobs(model, pair_tokenizer, [texts[j] for j in rows], p2.batch_size, device=cfg.device)
        target[rows] = logprobs.argmax(1)
        progress(len(rows))
predictions["p2:bilstm+siamese"] = (original, changed)

table = pd.DataFrame(
    [{"system": name, "accuracy": (o == gold).mean(), "accuracy_paraphrased": (c == gold).mean(),
      "changed_predictions": (o != c).mean(), "changed_on_paraphrase_pairs": (o != c)[gold == 1].mean(),
      "changed_on_different_pairs": (o != c)[gold == 0].mean()} for name, (o, c) in predictions.items()]
)
table.to_csv(cfg.results_dir / "paraphrase_table.csv", index=False)
per_pair = pd.DataFrame({"id": ids, "label": gold})
for name, (o, c) in predictions.items():
    per_pair[f"{name}:original"], per_pair[f"{name}:paraphrased"] = o, c
per_pair.to_csv(cfg.results_dir / "paraphrase_predictions.csv", index=False)
print(f"{len(ids)} pairs, sentence 1 unchanged by the paraphraser: {unchanged:.3f}")
print(table.to_string(index=False))

check = cfg.results_dir / "paraphrase_check.csv"
if check.exists():
    kept = per_pair.merge(pd.read_csv(check)[["id", "meaning_kept"]], on="id")
    kept = kept[kept.meaning_kept == "Y"]
    rows = []
    for name in predictions:
        flipped = kept[f"{name}:original"] != kept[f"{name}:paraphrased"]
        rows.append({"system": name, "changed_predictions": flipped.mean(),
                     "changed_gold0": int(flipped[kept.label == 0].sum()), "changed_gold1": int(flipped[kept.label == 1].sum())})
    print(f"Hand-checked rows with the meaning kept ({len(kept)}: gold 0 {(kept.label == 0).sum()}, gold 1 {(kept.label == 1).sum()}):")
    pd.DataFrame(rows).to_csv(cfg.results_dir / "paraphrase_kept_table.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
