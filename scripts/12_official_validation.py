"""P2 final check: the saved fold models of the given systems on the official PAWS validation split.

That split shares no sentence with train, so it tests whether the CV scores (best epoch picked on the validation
fold) hold on unseen sentences, as P1's 07 did for the bigram models. Run after 09; same `--k/--seeds/--subsample`.
P3: `--ood mrpc|qqp` scores the same fold models on an out-of-domain sample instead and saves them to
results/p3/cv/p2-<system>@<set>.json, next to the LLM systems (scripts/15_analyse_p3.py).
"""

import argparse
import json

import numpy as np
from sklearn.metrics import f1_score

from paws.config import ROOT, p2_variant, variant_parser
from paws.data import OOD, SEP, load_ood, load_split
from paws.embeddings import PairTokenizer, load_embeddings
from paws.neural import encoder_patch
from paws.tutorial import part2

parser = argparse.ArgumentParser(parents=[variant_parser()])
parser.add_argument("systems", nargs="+", help="names of saved systems in results/p2/cv/")
parser.add_argument("--ood", choices=list(OOD), help="score an out-of-domain sample instead (P3)")
args = parser.parse_args()

cfg = p2_variant(args)
emb = load_embeddings(cfg)
tokenizer = PairTokenizer(cfg, emb)  # appends the SEP row, so the embedding matrix matches the trained models
if args.ood:
    evaluated = load_ood(cfg, args.ood)
else:
    evaluated = [(row["sentence1"] + SEP + row["sentence2"], row["label"]) for row in load_split(cfg, "validation")]
texts = [text for text, _ in evaluated]
gold = np.array([label for _, label in evaluated])
print(f"{args.ood or 'Official validation'}: {len(gold)} pairs, majority accuracy {max(gold.mean(), 1 - gold.mean()):.4f}")

results = {}
for name in args.systems:
    saved = json.loads((cfg.results_dir / "cv" / f"{name}.json").read_text())
    spec, seed = saved["spec"], cfg.seeds[0]
    accuracies, f1s, folds = [], [], []
    for fold in [f["fold"] for f in saved["folds"] if f["seed"] == seed]:
        path = cfg.results_dir / "models" / name / f"seed-{seed}" / f"fold-{fold}" / "model"
        # part2.experiment.load rebuilds the tutorial class; the patch makes it rebuild the siamese/BiLSTM encoder.
        with encoder_patch(spec["enc_type"], spec["siamese"], tokenizer.sep_id, spec.get("bidirectional", False)):
            model = part2.experiment.load(str(path), emb, device=cfg.device)
        logprobs = part2.experiment.predict_logprobs(model, tokenizer, texts, cfg.batch_size, device=cfg.device)
        predictions = logprobs.argmax(1)
        accuracies.append(float((predictions == gold).mean()))
        f1s.append(f1_score(gold, predictions))
        folds.append({"seed": seed, "fold": fold, "validation_ids": list(range(len(gold))), "predictions": predictions.tolist()})
    if args.ood:  # P3 result format (paws.experiment.run_p3_system)
        path = ROOT / "results" / "p3" / "cv" / f"p2-{name}@{args.ood}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"name": path.stem, "accuracies": accuracies, "f1": f1s, "folds": folds, "seeds_done": [seed]}))
        print(f"{name}: {args.ood} {np.mean(accuracies):.4f} vs CV {np.mean(saved['accuracies'][: len(accuracies)]):.4f}")
        continue
    results[name] = {"official_accuracies": accuracies, "cv_accuracies": saved["accuracies"][: len(accuracies)]}
    print(f"{name}: official {np.mean(accuracies):.4f} vs CV {np.mean(results[name]['cv_accuracies']):.4f}")

if not args.ood:
    (cfg.results_dir / "official_validation.json").write_text(json.dumps(results, indent=2))
