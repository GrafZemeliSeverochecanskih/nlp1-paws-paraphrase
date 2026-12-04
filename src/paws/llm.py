"""P3: an instruction-tuned LLM as a paraphrase classifier (0-shot, few-shot, LoRA).

The pair is shown as a multiple-choice question, (A) different / (B) paraphrase, like the tutorial's A/B/C/D topics.
Greedy decoding is read from the next-token logits of "A" and "B" (one forward pass, never an unparseable answer);
sampling draws the first answer token from the full vocabulary, as `generate` would, so invalid answers can occur.
"""

import os
import random

# model.train() would fetch Hub kernels (liger) that need triton, which has no Windows build.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from paws.data import split_pair

MODELS = {
    "qwen-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",  # the tutorial's model
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M-Instruct",  # another family, similar size, not gated
    "qwen-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",  # same family, 3x larger (still fits 6 GB in bf16)
}
LETTERS = ("A", "B")  # index = label: 0 different, 1 paraphrase (paws.data.OUTCOMES)

INSTRUCTIONS = {
    "default": "You decide whether two sentences are paraphrases, i.e. whether they mean the same thing.\n"
    "The options are: (A) different meaning, (B) paraphrase.\n"
    "Just respond with the letter of the option (A/B).",
    # PAWS pairs share most words, so the instruction points at word order and who does what.
    "word-order": "You decide whether two sentences are paraphrases, i.e. whether they mean the same thing.\n"
    "The sentences often use almost the same words; check word order carefully: swapping who did what, "
    "or which word a modifier belongs to, changes the meaning, while moving a phrase can keep it.\n"
    "The options are: (A) different meaning, (B) paraphrase.\n"
    "Just respond with the letter of the option (A/B).",
    "minimal": "Do the two sentences mean the same thing? (A) no, (B) yes. Answer A or B.",
}


def user_turn(text: str) -> str:
    sentence1, sentence2 = split_pair(text)
    return f"Sentence 1: {sentence1}\nSentence 2: {sentence2}\nAnswer:"


def few_shot_examples(training: list[tuple[str, int]], per_class: int, seed: int, order: str = "shuffled") -> str:
    """Demonstrations drawn from the fold's training pairs only. order: "shuffled", or "grouped" (all A then all B)."""
    rng = random.Random(seed)
    chosen = [(text, label) for label in (0, 1) for text, _ in rng.sample([p for p in training if p[1] == label], per_class)]
    if order == "shuffled":
        rng.shuffle(chosen)
    return "\n\nHere are some examples:\n" + "\n".join(f"{user_turn(text)} {LETTERS[label]}" for text, label in chosen)


class LLMClassifier:
    def __init__(self, model_key: str, device: str, adapter_path: str | None = None, train: bool = False) -> None:
        """train=True loads fp32 weights (LoRA is then trained under bf16 autocast); otherwise bf16 on GPU."""
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(MODELS[model_key])
        self.tokenizer.padding_side = "left"  # the answer position is then the last one in every row
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.bfloat16 if device == "cuda" and not train else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(MODELS[model_key], dtype=dtype).to(device)
        if adapter_path:
            self.model = PeftModel.from_pretrained(self.model, adapter_path).to(device)
        self.letter_ids = [self.tokenizer.encode(letter, add_special_tokens=False)[0] for letter in LETTERS]
        assert all(self.tokenizer.decode([i]) == letter for i, letter in zip(self.letter_ids, LETTERS))
        # First-token id -> label for sampled answers: any token reading as A or B ("A", " A", "(B", "B)"), else -1.
        self.token_label = torch.full((self.model.get_output_embeddings().weight.shape[0],), -1, device=device)
        for i in range(len(self.tokenizer)):
            head = self.tokenizer.decode([i]).strip().lstrip("(")
            if head[:1] in LETTERS and (len(head) == 1 or not head[1].isalpha()):
                self.token_label[i] = LETTERS.index(head[0])

    def encode(self, texts: list[str], system: str) -> dict:
        prompts = [
            self.tokenizer.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": user_turn(t)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for t in texts
        ]
        return self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)

    def next_token_logits(self, texts: list[str], system: str) -> torch.Tensor:
        return self.model(**self.encode(texts, system), logits_to_keep=1).logits[:, -1].float()

    @torch.inference_mode()
    def predict(
        self, texts: list[str], system: str, batch_size: int = 32, temperature: float = 0.0, top_p: float = 1.0, seed: int = 0
    ) -> dict:
        """Per pair: prediction (0/1, or -1 for an invalid sampled answer) and P(paraphrase) renormalised over A/B.

        Also `free_valid`: whether unconstrained greedy decoding would start with A or B (how often free generation
        would need parsing or retries). Pairs are batched by length to cut padding.
        """
        self.model.eval()
        generator = torch.Generator(device=self.device).manual_seed(seed)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = {"predictions": [0] * len(texts), "p_paraphrase": [0.0] * len(texts), "free_valid": [False] * len(texts)}
        for start in range(0, len(order), batch_size):
            ids = order[start : start + batch_size]
            logits = self.next_token_logits([texts[i] for i in ids], system)
            ab = logits[:, self.letter_ids]
            p_paraphrase = ab.softmax(-1)[:, 1]
            if temperature == 0:
                predictions = ab.argmax(-1)
            else:
                probs = (logits / temperature).softmax(-1)
                if top_p < 1:  # keep the smallest set of tokens whose probability reaches top_p
                    sorted_probs, sorted_ids = probs.sort(-1, descending=True)
                    drop = sorted_probs.cumsum(-1) - sorted_probs >= top_p
                    probs = probs.scatter(-1, sorted_ids, sorted_probs.masked_fill(drop, 0))
                sampled = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
                predictions = self.token_label[sampled]
            free_valid = self.token_label[logits.argmax(-1)] >= 0
            for j, i in enumerate(ids):
                out["predictions"][i] = int(predictions[j])
                out["p_paraphrase"][i] = float(p_paraphrase[j])
                out["free_valid"][i] = bool(free_valid[j])
        return out

    def train_lora(
        self,
        training: list[tuple[str, int]],
        system: str,
        r: int,
        alpha: int,
        dropout: float,
        target_modules: list[str],
        learning_rate: float,
        epochs: int,
        batch_size: int,
        seed: int,
    ) -> list[float]:
        """Wrap the model in a new LoRA adapter and train it. Loss: cross-entropy of the answer letter at the answer
        position (the assistant turn), not of the prompt tokens. Returns the mean loss per 50 steps."""
        torch.manual_seed(seed)
        config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=target_modules, task_type="CAUSAL_LM")
        self.model = get_peft_model(self.model, config)
        self.model.print_trainable_parameters()
        optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=learning_rate)
        steps = epochs * -(-len(training) // batch_size)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 - step / steps)  # linear decay, as HF
        letter_ids = torch.tensor(self.letter_ids, device=self.device)
        rng, losses, window = random.Random(seed), [], []
        self.model.train()
        for epoch in range(epochs):
            data = training[:]
            rng.shuffle(data)
            for start in range(0, len(data), batch_size):
                batch = data[start : start + batch_size]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                    logits = self.next_token_logits([t for t, _ in batch], system)
                targets = letter_ids[torch.tensor([label for _, label in batch], device=self.device)]
                loss = torch.nn.functional.cross_entropy(logits, targets)
                loss.backward()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                window.append(loss.item())
                if len(window) == 50:
                    losses.append(sum(window) / 50)
                    print(f"epoch {epoch} step {start // batch_size} loss {losses[-1]:.4f}", flush=True)
                    window = []
        self.model.eval()
        return losses
