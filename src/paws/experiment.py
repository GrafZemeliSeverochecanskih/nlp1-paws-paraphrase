"""Run the P1 systems (encoder x architecture), the P2 neural systems and the P3 LLM systems with k-fold CV; save results to disk."""

import json
import random
import time
from unittest.mock import patch

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from paws import tokenization
from paws.config import Config, P2Config, P3Config
from paws.data import OUTCOMES, SEP, load_pairs, split_pair, train_sentences
from paws.encoders import PairBagOfWords, PairBigram, PairEncoder, PairTokenIndicator
from paws.evaluation import fold_f1, majority_scores
from paws.models import TwoLayerSparseMLP
from paws.neural import encoder_patch
from paws.tutorial import part1, part2


def set_seed(seed: int) -> None:
    """Seed every generator training touches; part1 training functions take no seed themselves."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_system(
    name: str, encoder: PairEncoder, model_option: str, splits: dict[int, dict], cfg: Config, two_layer: bool = False
) -> dict:
    """Cross-validate one system over all seeds. Reuses a saved result when it was made with the same settings."""
    path = cfg.results_dir / "cv" / f"{name}.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["config"] == json.loads(json.dumps(cfg.to_dict())):  # JSON round trip: saved seeds are a list
            return saved

    scores = {"name": name, "config": cfg.to_dict(), "accuracies": [], "f1": []}
    for seed, data_splits in splits.items():
        set_seed(seed)
        # part1.smlp has no hook for another model; patching it keeps the training loop identical to the 1-layer MLP.
        model_class = TwoLayerSparseMLP if two_layer else part1.smlp.SparseMLP
        with patch.object(part1.smlp, "SparseMLP", model_class):
            result = part1.experiment.cross_validation_experiment(
                data_splits,
                OUTCOMES,
                encoder,
                model_option,
                save_to=str(cfg.results_dir / "models" / name / f"seed-{seed}"),
                loglin_args=cfg.loglin_args(),
                smlp_args=cfg.smlp_args(),
            )
        scores["accuracies"] += [float(accuracy) for accuracy in result["accuracies"].values()]
        scores["f1"] += [fold_f1(data_splits[fold], preds) for fold, preds in result["predictions"].items()]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scores, indent=2))
    return scores


def run_all(cfg: Config) -> None:
    """Majority baseline, three encoders with log-linear, then the best encoder with both MLPs."""
    cfg.make_dirs()
    tokenizer = tokenization.load(cfg)
    encoders = {
        "indicator": PairTokenIndicator(tokenizer),
        "bow": PairBagOfWords(tokenizer),
        "bigram": PairBigram(tokenizer, train_sentences(cfg), cfg.max_bigrams),
    }
    pairs = load_pairs(cfg)
    splits = {seed: part1.experiment.cross_validation_split(pairs, cfg.k, seed) for seed in cfg.seeds}

    baseline = [majority_scores(fold) for data_splits in splits.values() for fold in data_splits.values()]
    (cfg.results_dir / "cv").mkdir(parents=True, exist_ok=True)
    (cfg.results_dir / "cv" / "majority.json").write_text(
        json.dumps({"name": "majority", "accuracies": [a for a, _ in baseline], "f1": [f for _, f in baseline]}, indent=2)
    )

    logistic = {rep: run_system(f"{rep}+loglin", encoder, "logistic", splits, cfg) for rep, encoder in encoders.items()}
    best = max(logistic, key=lambda rep: np.mean(logistic[rep]["accuracies"]))
    print(f"Best representation with log-linear: {best}")
    run_system(f"{best}+mlp", encoders[best], "mlp", splits, cfg)
    run_system(f"{best}+mlp2", encoders[best], "mlp", splits, cfg, two_layer=True)


def run_p2_system(name: str, spec: dict, tokenizer, emb, splits: dict[int, dict], cfg: P2Config) -> dict:
    """Cross-validate one P2 system over all seeds with part2.experiment.cross_validation.

    spec: {"enc_type": "embed-and-pool" | "lstm", "siamese": bool, "bidirectional": bool (optional),
           "enc_kwargs": dict passed to the tutorial encoder (optional)}.
    Saves accuracies, F1 and per-fold predictions with validation ids (for error analysis) to cv/<name>.json.
    Saved after every seed, so a stopped run resumes at the first unfinished seed; reuses a finished result
    made with the same settings and spec.
    """
    path = cfg.results_dir / "cv" / f"{name}.json"
    settings = json.loads(json.dumps({"config": cfg.to_dict(), "spec": spec}))  # JSON round trip: tuples -> lists
    scores = {"name": name, **settings, "accuracies": [], "f1": [], "folds": [], "seeds_done": []}
    if path.exists():
        saved = json.loads(path.read_text())
        if {"config": saved["config"], "spec": saved["spec"]} == settings:
            saved.setdefault("seeds_done", list(cfg.seeds))  # files from before per-seed saving are complete
            if saved["seeds_done"] == list(cfg.seeds):
                return saved
            scores = saved

    enc_kwargs = {"freeze_embeddings": cfg.freeze_embeddings} | spec.get("enc_kwargs", {})
    if spec["enc_type"] == "lstm":
        enc_kwargs.setdefault("hidden_size", cfg.lstm_hidden)
    for seed, data_splits in splits.items():
        if seed in scores["seeds_done"]:
            continue
        set_seed(seed)
        with encoder_patch(spec["enc_type"], spec["siamese"], tokenizer.sep_id, spec.get("bidirectional", False)):
            result = part2.experiment.cross_validation(
                OUTCOMES,
                data_splits,
                tokenizer,
                emb,
                spec["enc_type"],
                dict(enc_kwargs),  # train() adds padding_idx in place
                cfg.regressor_kwargs(),
                cfg.opt_kwargs(),
                device=cfg.device,
                save_to=str(cfg.results_dir / "models" / name / f"seed-{seed}"),
            )
        for fold, predictions in result["predictions"].items():
            scores["accuracies"].append(float(result["accuracies"][fold]))
            scores["f1"].append(fold_f1(data_splits[fold], predictions))
            scores["folds"].append(
                {
                    "seed": seed,
                    "fold": fold,
                    "validation_ids": data_splits[fold]["validation_ids"],
                    "predictions": [int(p) for p in predictions],
                }
            )
        scores["seeds_done"].append(seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(scores))
    return scores


def best_threshold(p_paraphrase: list[float], gold: list[int]) -> float:
    """P(paraphrase) threshold with the highest accuracy on the given (training) pairs."""
    candidates = sorted(set(p_paraphrase)) + [1.01]
    return max(candidates, key=lambda t: sum((p >= t) == g for p, g in zip(p_paraphrase, gold)))


def run_p3_system(name: str, spec: dict, splits: dict[int, dict], cfg: P3Config, eval_sets: dict | None = None) -> dict:
    """Run one LLM system on every fold of the first seed's split and save cv/<name>.json (P2 format plus p_paraphrase).

    spec keys (all optional): model, instruction (paws.llm.INSTRUCTIONS), shots (demonstrations per class),
    example_order ("shuffled"/"grouped"), example_seed, temperature, top_p, lora (dict of P3Config lora_* overrides,
    {} = defaults), train_size (training pairs used for LoRA), adapter_from (reuse a LoRA system's saved adapters),
    swap (show sentence 2 first), eval_set (a key of eval_sets, e.g. an OOD set, evaluated instead of the fold).
    Greedy systems without LoRA also get "<name>+cal": the threshold on P(paraphrase) picked on
    cfg.calibration_pairs training pairs of the fold instead of argmax over A/B.
    Saved after every fold, so a stopped run resumes; a finished result with the same settings is reused.
    """
    from paws.llm import INSTRUCTIONS, LLMClassifier, few_shot_examples

    seed = cfg.seeds[0]
    path = cfg.results_dir / "cv" / f"{name}.json"
    settings = json.loads(json.dumps({"config": cfg.to_dict(), "spec": spec}))
    empty = {"name": name, **settings, "accuracies": [], "f1": [], "folds": [], "seeds_done": []}
    scores, calibrated = empty, json.loads(json.dumps(empty | {"name": name + "+cal"}))
    if path.exists():
        saved = json.loads(path.read_text())
        if {"config": saved["config"], "spec": saved["spec"]} == settings:
            if saved["seeds_done"] == [seed]:
                return saved
            scores = saved
            cal_path = path.with_name(f"{name}+cal.json")
            if cal_path.exists():
                calibrated = json.loads(cal_path.read_text())
    calibrate = spec.get("temperature", 0) == 0 and "lora" not in spec and "adapter_from" not in spec

    model_key = spec.get("model", cfg.model)
    lora = {key: getattr(cfg, f"lora_{key}") for key in ("r", "alpha", "dropout", "target_modules", "learning_rate", "epochs")}
    lora |= spec.get("lora", {})
    system_base = INSTRUCTIONS[spec.get("instruction", "default")]
    classifier = None
    for fold, data in splits[seed].items():
        if fold in [f["fold"] for f in scores["folds"]]:
            continue
        set_seed(seed)
        if cfg.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        record = {"seed": seed, "fold": fold}
        system = system_base
        if spec.get("shots", 0):
            system += few_shot_examples(data["training"], spec["shots"], spec.get("example_seed", 0), spec.get("example_order", "shuffled"))
        adapter_dir = cfg.results_dir / "models" / spec.get("adapter_from", name) / f"fold-{fold}"
        start = time.time()
        if "lora" in spec:
            classifier = LLMClassifier(model_key, cfg.device, train=True)
            training = data["training"]
            if spec.get("train_size"):
                training = random.Random(seed).sample(training, min(spec["train_size"], len(training)))
            record["losses"] = classifier.train_lora(
                training, system, lora["r"], lora["alpha"], lora["dropout"], list(lora["target_modules"]),
                lora["learning_rate"], lora["epochs"], cfg.lora_batch_size, seed,
            )
            record["trainable_parameters"] = sum(p.numel() for p in classifier.model.parameters() if p.requires_grad)
            classifier.model.save_pretrained(adapter_dir)
        elif "adapter_from" in spec:
            classifier = LLMClassifier(model_key, cfg.device, adapter_path=str(adapter_dir))
        elif classifier is None:
            classifier = LLMClassifier(model_key, cfg.device)
        record["train_seconds"] = time.time() - start

        evaluated = eval_sets[spec["eval_set"]] if spec.get("eval_set") else data["validation"]
        ids = list(range(len(evaluated))) if spec.get("eval_set") else data["validation_ids"]
        texts = [text for text, _ in evaluated]
        if spec.get("swap"):
            texts = [SEP.join(reversed(split_pair(text))) for text in texts]
        gold = [label for _, label in evaluated]
        start = time.time()
        out = classifier.predict(
            texts, system, cfg.llm_batch_size, spec.get("temperature", 0.0), spec.get("top_p", 1.0), seed
        )
        record["predict_seconds"] = time.time() - start
        record["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9 if cfg.device == "cuda" else 0.0
        record |= {"validation_ids": ids, "predictions": out["predictions"], "p_paraphrase": out["p_paraphrase"]}
        record["invalid_rate"] = float(np.mean([p == -1 for p in out["predictions"]]))
        record["free_valid_rate"] = float(np.mean(out["free_valid"]))
        scores["accuracies"].append(accuracy_score(gold, out["predictions"]))
        scores["f1"].append(f1_score(gold, [int(p == 1) for p in out["predictions"]], zero_division=0))  # invalid (-1): not a paraphrase
        scores["folds"].append(record)

        if calibrate:
            sample = random.Random(seed).sample(data["training"], cfg.calibration_pairs)
            p_train = classifier.predict([text for text, _ in sample], system, cfg.llm_batch_size)["p_paraphrase"]
            threshold = best_threshold(p_train, [label for _, label in sample])
            predictions = [int(p >= threshold) for p in out["p_paraphrase"]]
            calibrated["accuracies"].append(accuracy_score(gold, predictions))
            calibrated["f1"].append(f1_score(gold, predictions, pos_label=1, zero_division=0))
            calibrated["folds"].append(record | {"predictions": predictions, "threshold": threshold})
        if "lora" in spec or "adapter_from" in spec:  # one model per fold: free it before the next one
            classifier = None
            if cfg.device == "cuda":
                torch.cuda.empty_cache()

        done = len(scores["folds"]) == len(splits[seed])
        for result, file in [(scores, path)] + [(calibrated, path.with_name(f"{name}+cal.json"))] * calibrate:
            result["seeds_done"] = [seed] if done else []
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps(result))
        print(f"{name} fold {fold}: acc {scores['accuracies'][-1]:.4f}"
              + (f", +cal {calibrated['accuracies'][-1]:.4f}" if calibrate else "")
              + f", {record['train_seconds'] + record['predict_seconds']:.0f}s", flush=True)
    return scores
