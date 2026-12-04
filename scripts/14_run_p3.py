"""P3: LLM systems (prompting, LoRA) on the P1/P2 grouped folds (seed 0) -> results/p3/cv/.

Each system is saved after every fold, and a rerun reuses finished systems. `--smoke` does a fast check in
results/smoke_p3 first. `--only NAME ...` runs a subset. Spec keys: see paws.experiment.run_p3_system.
"""

import argparse
import time

import numpy as np

from paws.config import ROOT, P3Config
from paws.data import OOD, load_ood, load_pairs
from paws.experiment import run_p3_system
from paws.splits import assert_no_shared_sentences, grouped_cross_validation_split

SYSTEMS = {
    # Instruction (0-shot); greedy systems also get "<name>+cal", see run_p3_system
    "0shot": {},
    "0shot+word-order": {"instruction": "word-order"},
    "0shot+minimal": {"instruction": "minimal"},
    # Number of demonstrations per class, their order and which ones (example_seed)
    "1shot": {"shots": 1},
    "2shot": {"shots": 2},
    "4shot": {"shots": 4},
    "2shot+grouped": {"shots": 2, "example_order": "grouped"},
    "2shot+ex1": {"shots": 2, "example_seed": 1},
    "2shot+ex2": {"shots": 2, "example_seed": 2},
    # Sampling instead of greedy decoding
    "0shot+T0.5": {"temperature": 0.5},
    "0shot+T1": {"temperature": 1.0},
    "0shot+T1+p0.9": {"temperature": 1.0, "top_p": 0.9},
    "2shot+T1": {"shots": 2, "temperature": 1.0},
    # Other models: another family of similar size, and the same family 3x larger
    "smollm2-360m+0shot": {"model": "smollm2-360m"},
    "smollm2-360m+2shot": {"model": "smollm2-360m", "shots": 2},
    "qwen-1.5b+0shot": {"model": "qwen-1.5b"},
    "qwen-1.5b+2shot": {"model": "qwen-1.5b", "shots": 2},
    # LoRA fine-tuning (0-shot prompt), tutorial defaults, then one change at a time
    "lora": {"lora": {}},
    "lora+r2": {"lora": {"r": 2, "alpha": 4}},
    "lora+r32": {"lora": {"r": 32, "alpha": 64}},
    "lora+all-linear": {"lora": {"target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}},
    "lora+n2000": {"lora": {}, "train_size": 2000},
    "lora+n5000": {"lora": {}, "train_size": 5000},
    # Stress tests: sentence order swapped (the label cannot change) and out-of-domain sets
    "0shot+swap": {"swap": True},
    "2shot+swap": {"shots": 2, "swap": True},
    "lora+swap": {"adapter_from": "lora", "swap": True},
    **{f"{base}@{ood}": spec | {"eval_set": ood} for ood in OOD for base, spec in
       [("0shot", {}), ("2shot", {"shots": 2}), ("lora", {"adapter_from": "lora"})]},
}

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true", help="2 folds, 200 pairs, separate results folder")
parser.add_argument("--only", nargs="+", choices=list(SYSTEMS), help="run only these systems")
args = parser.parse_args()

if args.smoke:
    cfg = P3Config(k=2, subsample_size=200, calibration_pairs=50, results_dir=ROOT / "results" / "smoke_p3")
else:
    cfg = P3Config()
cfg.make_dirs()
print(f"Device: {cfg.device}, results: {cfg.results_dir}", flush=True)

pairs = load_pairs(cfg)
splits = {seed: grouped_cross_validation_split(pairs, cfg.k, seed) for seed in cfg.seeds}
for data_splits in splits.values():
    assert_no_shared_sentences(data_splits, len(pairs))
eval_sets = {name: load_ood(cfg, name, 100 if args.smoke else 2000) for name in OOD}

for name in args.only or SYSTEMS:
    result = run_p3_system(name, SYSTEMS[name], splits, cfg, eval_sets)
    print(f"DONE {name} {time.strftime('%H:%M:%S')} {np.mean(result['accuracies']):.4f}", flush=True)
