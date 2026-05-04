# Question generation pipeline v2 — 50/50 answer-type balanced

Addresses v1's 71 % yes/no skew by pre-assigning half the clusters to yes/no and half to free-form (name/number/date) before generation.

## Diff from v1

Only **Stage 3** is different. Stages 01, 02, 04, 05 are unchanged — reuse the v1 scripts.

- `03_question_generation_balanced.py` — pre-assigns each of the 2,721 clusters (from Phase 2) to either `yes_no` or `free_form` via seeded random shuffle. The GPT-4o prompt requires generating a question of the assigned type, or `skip=true` if the cluster doesn't naturally support it.

## Expected distribution

Input: 2,721 clusters (1,360 assigned yes_no, 1,361 assigned free_form).

If GPT-4o honors the assignments without too much skipping:
- ~1,200 yes_no questions
- ~1,200 free-form questions (split across name / number / date)
- After dedup + curation: 1,000 final, targeting ~50/50 split

## Running

```bash
cd pipelines/question-gen-v2
python 03_question_generation_balanced.py --concurrency 20 \
  --input ../../datasets/questions/02_phase2_clusters.jsonl \
  --output ../../datasets/questions/03_phase3_questions_v2.jsonl

# Then reuse v1's stages 04 + 05:
python ../question-gen-v1/04_evidence_retrieval.py \
  --input ../../datasets/questions/03_phase3_questions_v2.jsonl \
  --output ../../datasets/questions/04_phase4_with_retrieval_v2.jsonl

python ../question-gen-v1/05_curate.py \
  --input ../../datasets/questions/04_phase4_with_retrieval_v2.jsonl \
  --output ../../datasets/questions/05_curated_v2_1000.jsonl
```

## Status

As of 2026-04-24 13:11 UTC — Stage 03 is running on VM #1 (~15 min), Stage 04 will run after (~2 hrs), Stage 05 after that (~2 min). Final dataset expected ~3 hrs from Stage 03 launch.
