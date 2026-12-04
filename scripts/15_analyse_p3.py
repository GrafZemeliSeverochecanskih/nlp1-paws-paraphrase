"""P3 analysis: results table, box plot, ROPE comparisons (incl. the best P1 and P2 systems on the same folds),
resource use, sentence-swap consistency, both-order scoring, out-of-domain accuracy and selective prediction -> results/p3/.
"""

import json

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from paws.analysis import box_plot, load_scores, oof_predictions, results_table, rope_table
from paws.config import ROOT, P3Config
from paws.data import OOD, load_ood, load_pairs

cfg = P3Config()
scores = load_scores(cfg)
# Seed-0 systems of P1 and P2 run on the same grouped folds (checked below), as references.
for prefix, folder, name in [("p1", "p1_full", "bigram+mlp"), ("p2", "p2", "bilstm+siamese"), ("p2", "p2", "majority")]:
    saved = json.loads((ROOT / "results" / folder / "cv" / f"{name}.json").read_text())
    if name != "majority":
        assert all(saved["config"][key] == json.loads(json.dumps(cfg.to_dict()))[key] for key in ("subsample_size", "k", "seeds"))
    scores["majority" if name == "majority" else f"{prefix}:{name}"] = saved
in_domain = {name: s for name, s in scores.items() if "@" not in name and "+swap" not in name}

# (A, B): does B beat A? Each pair changes one thing.
pairs = [
    ("0shot", "0shot+cal"),  # threshold picked on training pairs instead of argmax A/B
    ("0shot+cal", "0shot+word-order+cal"),  # instruction
    ("0shot+cal", "0shot+minimal+cal"),
    ("0shot+cal", "1shot+cal"),  # number of demonstrations
    ("1shot+cal", "2shot+cal"),
    ("2shot+cal", "4shot+cal"),
    ("2shot+cal", "2shot+grouped+cal"),  # order of demonstrations
    ("2shot+cal", "2shot+ex1+cal"),  # choice of demonstrations
    ("2shot+cal", "2shot+ex2+cal"),
    ("0shot", "0shot+T0.5"),  # sampling vs greedy
    ("0shot", "0shot+T1"),
    ("0shot+T1", "0shot+T1+p0.9"),
    ("2shot", "2shot+T1"),
    ("0shot+cal", "smollm2-360m+0shot+cal"),  # other model family, similar size
    ("2shot+cal", "smollm2-360m+2shot+cal"),
    ("0shot+cal", "qwen-1.5b+0shot+cal"),  # 3x larger, same family
    ("2shot+cal", "qwen-1.5b+2shot+cal"),
    ("2shot+cal", "lora"),  # prompting vs fine-tuning
    ("lora+r2", "lora"),  # LoRA rank 2 -> 8 -> 32
    ("lora", "lora+r32"),
    ("lora", "lora+all-linear"),  # attention only vs all linear layers
    ("lora+n2000", "lora+n5000"),  # training pairs 2,000 -> 5,000 -> 16,000
    ("lora+n5000", "lora"),
    ("p2:bilstm+siamese", "2shot+cal"),  # P2 best vs prompting
    ("p2:bilstm+siamese", "lora"),  # P2 best vs fine-tuned LLM
    ("p1:bigram+mlp", "lora"),
]
pairs = [(a, b) for a, b in pairs if a in scores and b in scores]

table = results_table(in_domain)
rope = rope_table(scores, cfg, pairs)
main = ["majority", "p1:bigram+mlp", "p2:bilstm+siamese", "0shot+cal", "2shot+cal", "qwen-1.5b+2shot+cal", "lora"]
box_plot({name: in_domain[name] for name in main if name in in_domain}, cfg)
table.to_csv(cfg.results_dir / "results_table.csv", index=False)
rope.to_csv(cfg.results_dir / "rope_table.csv", index=False)
print(table.to_string(index=False))
print(rope.to_string(index=False))

# Resources per system: time, peak GPU memory, trainable parameters, and how often free generation would be parseable.
rows = []
for name, s in scores.items():
    folds = s.get("folds", [])
    if not folds or "predict_seconds" not in folds[0]:
        continue
    rows.append(
        {
            "system": name,
            "train_seconds_per_fold": np.mean([f["train_seconds"] for f in folds]),
            "predict_seconds_per_1000": np.mean([1000 * f["predict_seconds"] / len(f["predictions"]) for f in folds]),
            "peak_gpu_gb": max(f["peak_gpu_gb"] for f in folds),
            "trainable_parameters": folds[0].get("trainable_parameters", 0),
            "invalid_rate": np.mean([f["invalid_rate"] for f in folds]),
            "free_greedy_valid_rate": np.mean([f["free_valid_rate"] for f in folds]),
        }
    )
resources = pd.DataFrame(rows)
resources.to_csv(cfg.results_dir / "resources_table.csv", index=False)
print(resources.to_string(index=False))

# Sentence order swapped: the label cannot change, so every changed prediction is an inconsistency.
seed = cfg.seeds[0]
rows = []
for name in scores:
    base = name.replace("+swap", "")
    if not name.endswith("+swap") or base not in scores:
        continue
    for suffix in ["", "+cal"] if f"{name}+cal" in scores else [""]:
        original, swapped = (oof_predictions(scores[n + suffix], seed) for n in (base, name))
        rows.append(
            {
                "system": base + suffix,
                "accuracy": np.mean(scores[base + suffix]["accuracies"]),
                "accuracy_swapped": np.mean(scores[name + suffix]["accuracies"]),
                "changed_predictions": np.mean([original[i] != swapped[i] for i in original]),
            }
        )
swap = pd.DataFrame(rows)
swap.to_csv(cfg.results_dir / "swap_table.csv", index=False)
print(swap.to_string(index=False))

# Both sentence orders (an idea for Q5): mean P(paraphrase) over the original and swapped order, which makes the
# prediction order-independent; when the two orders disagree the system could abstain instead.
gold = np.array([label for _, label in load_pairs(cfg)])
rows = []
for name in ["0shot", "2shot", "lora"]:
    if name not in scores or f"{name}+swap" not in scores:
        continue
    p = [{i: q for f in scores[n]["folds"] for i, q in zip(f["validation_ids"], f["p_paraphrase"])} for n in (name, f"{name}+swap")]
    ids = sorted(p[0])
    first, second = (np.array([p[k][i] for i in ids]) for k in (0, 1))
    g = gold[ids]
    agree = (first >= 0.5) == (second >= 0.5)
    rows.append(
        {
            "system": name,
            "accuracy": np.mean((first >= 0.5) == g),
            "accuracy_swapped": np.mean((second >= 0.5) == g),
            "accuracy_both_orders": np.mean(((first + second) / 2 >= 0.5) == g),
            "agree_coverage": agree.mean(),
            "accuracy_when_agree": np.mean(((first >= 0.5) == g)[agree]),
            "accuracy_when_disagree": np.mean(((first >= 0.5) == g)[~agree]),
        }
    )
both = pd.DataFrame(rows)
both.to_csv(cfg.results_dir / "both_orders_table.csv", index=False)
print(both.to_string(index=False))

# Out-of-domain: each fold's system (its demonstrations, threshold or adapter) evaluated on the whole OOD sample.
rows = []
for ood in OOD:
    gold = [label for _, label in load_ood(cfg, ood)]
    majority = max(np.mean(gold), 1 - np.mean(gold))
    for name, s in scores.items():
        if name.split("+cal")[0].endswith(f"@{ood}"):
            base = name.replace(f"@{ood}", "")
            base = base if base in scores else base.replace("-", ":", 1)  # p2-bilstm+siamese -> p2:bilstm+siamese
            rows.append(
                {
                    "system": base,
                    "ood_set": ood,
                    "accuracy_in_domain": np.mean(scores[base]["accuracies"]) if base in scores else np.nan,
                    "accuracy_ood": np.mean(s["accuracies"]),
                    "accuracy_ood_std": np.std(s["accuracies"], ddof=1),
                    "f1_ood": np.mean(s["f1"]),
                    "majority_ood": majority,
                }
            )
ood_table = pd.DataFrame(rows)
ood_table.to_csv(cfg.results_dir / "ood_table.csv", index=False)
print(ood_table.to_string(index=False))

# Selective prediction: answer only the pairs the model is most confident about; accuracy vs coverage.
gold = np.array([label for _, label in load_pairs(cfg)])
coverages = np.linspace(0.1, 1.0, 10)
fig, ax = plt.subplots(figsize=(5, 3.5))
rows = []
for name in ["2shot+cal", "qwen-1.5b+2shot+cal", "lora"]:
    if name not in scores:
        continue
    ids, correct, confidence = [], [], []
    for fold in scores[name]["folds"]:
        threshold = fold.get("threshold", 0.5)
        p = np.array(fold["p_paraphrase"])
        ids += fold["validation_ids"]
        correct += list(np.array(fold["predictions"]) == gold[fold["validation_ids"]])
        confidence += list(np.abs(p - threshold))  # distance from the decision threshold
    order = np.argsort(confidence)[::-1]
    correct = np.array(correct)[order]
    accuracy = [correct[: int(c * len(correct))].mean() for c in coverages]
    rows += [{"system": name, "coverage": c, "accuracy": a} for c, a in zip(coverages, accuracy)]
    ax.plot(coverages, accuracy, marker="o", label=name)
ax.set_xlabel("Coverage (share of pairs answered)")
ax.set_ylabel("Accuracy on answered pairs")
ax.legend()
fig.savefig(cfg.results_dir / "selective_prediction.png", dpi=200, bbox_inches="tight")
pd.DataFrame(rows).to_csv(cfg.results_dir / "selective_prediction.csv", index=False)
