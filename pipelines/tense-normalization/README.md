# Tense normalization pass

One-shot rephrase of v1 questions from past tense to forward-looking tense.

## Why

~85 % of v1 question generations came out in past tense ("How many corridors *were proposed* in Budget 2026?") rather than the intended future tense ("How many corridors *will be proposed* in Budget 2026?"). The question still resolves correctly because the model doesn't have access to post-creation articles, but the prompt reads as retrospective — biasing the model toward factual recall rather than forecasting reasoning.

This script fixes phrasing only. Facts, resolution date, ground truth — all unchanged.

## Script

- `tense_fix.py` — takes `05_curated_v1_1000.jsonl`, runs each question through GPT-4o-mini with a rephrase prompt, writes `05_curated_v1b_tense_fixed.jsonl`

## Result

- 1000 questions processed in ~2 min (concurrency 20)
- 846 / 1000 (84.6 %) had detectable tense issues and were rephrased
- Cost: ~$5

## Running

```bash
python tense_fix.py \
  --input ../../datasets/questions/05_curated_v1_1000.jsonl \
  --output ../../datasets/questions/05_curated_v1b_tense_fixed.jsonl
```
