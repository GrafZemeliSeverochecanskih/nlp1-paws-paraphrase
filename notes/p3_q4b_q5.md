# P3: paraphrase check (Q4b) and the Q5 argument

## Q4b: do the T5 rewrites keep the meaning?
50 rows of `results/p3/paraphrase_samples.csv` checked by hand: does `rewritten` say the same as `sentence1`, so
that the gold label against `sentence2` still holds? Verdicts and a note per rejected row in
`results/p3/paraphrase_check.csv` (Y = same facts, B = borderline, a detail added or dropped, N = meaning changed).

| | gold 0 (different) | gold 1 (paraphrase) | all |
|---|---|---|---|
| Y | 22 | 10 | 32 / 50 (64%), 95% Wilson CI [0.50, 0.76] |
| B | 1 | 3 | 4 |
| N | 5 | 9 | 14 / 50 (28%) |

Y + B: 36 / 50 (72%), CI [0.58, 0.83].

Typical failures: lost negation ("would not prevent" -> "would prevent"), changed numbers ("6-4, 7-6" -> "6-6",
"eighteenth" -> "eighth"), invented relations ("was succeeded by"), dropped content words. Two rejected rows
(19933, 4649, both gold 0) drop exactly the words the PAWS pair swaps ("popular"/"controversial";
bassist/drummer/pianist). 4 of the 1000 rewrites are copies of sentence 1 apart from spacing (e.g. id 6025).

What this means for `paraphrase_table.csv`:
- LoRA changes 23% of its predictions on all 1000 pairs, but about 1 rewrite in 3 changes the meaning, and then a
  changed prediction can be correct. So 23% is an upper bound.
- Gold-paraphrase pairs are hit hardest: 10 of 22 kept the meaning, against 22 of 28 gold-different pairs. When a
  paraphrase pair's rewrite changes the meaning the true label becomes 0, so LoRA's 39% flip rate on gold-1 pairs
  (and part of the drop from 0.914 to 0.758) is partly correct behaviour scored against labels that no longer hold.
- On gold-different pairs a change of meaning rarely makes the pair a paraphrase, except when the rewrite drops
  the swapped words (2 of 28 checked). LoRA flips 12% of them (BiLSTM 24%, Qwen-0.5B 0-shot 38%).

Flips on the 32 rows whose rewrite kept the meaning (`paraphrase_kept_table.csv`, per-pair predictions in
`paraphrase_predictions.csv`), 95% Wilson CI:

| system | changed | gold 0 / gold 1 |
|---|---|---|
| LoRA | 2/32 (6%), [0.02, 0.20] | 1 / 1 |
| Qwen-1.5B 0-shot +cal | 7/32 (22%), [0.11, 0.39] | 7 / 0 |
| P2 bilstm+siamese | 8/32 (25%), [0.13, 0.42] | 2 / 6 |
| Qwen-0.5B 0-shot minimal +cal | 15/32 (47%), [0.31, 0.64] | 11 / 4 |

On verified rewrites LoRA is the most stable system: most of its 23% (and of its 12% on gold-different pairs,
here 1/22) comes from rewrites that changed the meaning. The BiLSTM still flips 6 of 10 verified gold-paraphrase
pairs, consistent with relying on word overlap.

Limits: 50 checked rows (wide CIs), one annotator, one paraphraser.

## Q5: LoRA's 0.91 measures PAWS, not paraphrase detection
Claim: LoRA's 0.91 grouped-CV accuracy estimates its accuracy on new PAWS-style pairs well, but does not show
that it detects paraphrase in general. The main evidence is that it does not transfer to other paraphrase data;
sentence order also moves its answers. Rewording, which we expected to break it, did not.

1. The CV number holds on its own terms: 0.909 +- 0.010 over 5 grouped folds (no source sentence crosses folds),
   and LoRA beats 2-shot Qwen-0.5B and the best P1/P2 systems with P > 0.999 in the ROPE comparisons, and every
   other prompted system by at least 0.11 accuracy (Qwen-1.5B 0-shot +cal 0.797). It
   answers a narrow question: how well the model does on more PAWS.
2. Rewording: no clear brittleness. Sentence order: some. LoRA changes 23% of its predictions when sentence 1 is
   rewritten, but on the 32 rewrites verified to keep the meaning it changes 2 (6%, CI [0.02, 0.20]), the fewest
   of all systems (BiLSTM 25%, Qwen-1.5B 22%, Qwen-0.5B 47%). So most of the 23% was a reaction to a real change
   of meaning. With 32 rows this does not prove robustness: up to 20% is still compatible with the data.
   Swapping the two sentences, which cannot change the label, changes 6% of LoRA's answers (`swap_table.csv`); a
   model comparing meanings symmetrically would change none. The prompted systems change about 1%, but they
   predict almost only one class, so they have little room to change.
3. No transfer to other paraphrase data. Without retraining, LoRA scores 0.663 on MRPC, below the 0.678 majority
   baseline, and 0.748 on QQP (majority 0.615) (`ood_table.csv`). PAWS pairs share most words by design, so the
   cue that matters there is word order and role swaps; MRPC and QQP pairs differ in wording.
4. Selective prediction supports one point only. Ranking pairs by LoRA's distance from its threshold, accuracy
   rises from 0.909 at full coverage to 0.985 on the most confident half and 1.00 on the top 10%
   (`selective_prediction.csv`); for 2-shot Qwen-0.5B the most confident 10% are 41% correct. So LoRA's confidence
   is informative on PAWS. It was measured on the same in-distribution folds, not under rewording or domain shift,
   so it supports "abstaining on low-confidence pairs would help on PAWS", not "LoRA knows when it is wrong".

Conclusion: report 0.91 as in-distribution PAWS accuracy, with the below-majority MRPC score (0.663 vs 0.678) as
the main limit on how far it generalises and the 6% swap inconsistency as support. The rewrite test does not add
to the case: on meaning-preserving rewrites LoRA was the most stable system (2/32), so it is robust to rewording
within PAWS as far as 32 checked rows can show. "LoRA learned PAWS, not paraphrase" rests on the transfer result.

Caveats: one paraphraser, 1000 test pairs, 50 rewrites checked by one annotator (32 kept the meaning). The OOD
sets are 2000 sampled pairs each. MRPC/QQP define paraphrase differently from PAWS, so part of the drop can be a
label mismatch rather than a model failure.
