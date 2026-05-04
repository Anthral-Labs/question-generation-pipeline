# Question generation pipeline v1 — corpus-driven

Generates pol/geo forecasting questions from the GDELT corpus, end-to-end.

## Pipeline

```
GDELT corpus (31.5M articles)
       │
       ▼
┌──────────────────────────┐
│ 01_polgeo_event_filter   │  Sample ~100K articles, GPT-4o-mini classifies
│                          │  {POLITICS, GEOPOLITICS, OTHER} × {EVENT=YES, NO}
│                          │  → ~25K pol/geo event candidates
└─────────────┬────────────┘
              ▼
┌──────────────────────────┐
│ 02_event_clustering      │  Embed each candidate (OAI text-embedding-3-small)
│                          │  Cluster with cosine NN within ±7 days
│                          │  Drop clusters < 3 articles
│                          │  → ~2,700 event clusters
└─────────────┬────────────┘
              ▼
┌──────────────────────────┐
│ 03_question_generation   │  GPT-4o generates a forecasting question per cluster
│                          │  (one question per event, using 3–5 articles for ground
│                          │   truth + abstraction)
│                          │  → ~2,250 questions
└─────────────┬────────────┘
              ▼
┌──────────────────────────┐
│ 04_evidence_retrieval    │  Union retrieval (TF-IDF ∪ OAI FAISS → rerank)
│                          │  for each question, date-filtered to question_start_date
│                          │  → ~2,000 questions with 5 evidence articles
└─────────────┬────────────┘
              ▼
┌──────────────────────────┐
│ 05_curate                │  Quality filter, dedupe by title similarity,
│                          │  balance by answer type + cluster size
│                          │  → 1,000 final curated questions
└──────────────────────────┘
```

## Outputs (one per stage)

All outputs land in `datasets/questions/`:

| Stage | File | Count |
|---|---|---|
| 01 | `01_phase1_pol-geo-event-classified.jsonl` | 100,000 sampled + classified |
| 02 | `02_phase2_clusters.jsonl` | 2,721 clusters |
| 03 | `03_phase3_questions_v1.jsonl` | 2,252 generated questions |
| 04 | `04_phase4_with_retrieval.jsonl` | 1,987 questions with evidence |
| 05 | `05_curated_v1_1000.jsonl` | 1,000 final curated |

## Known issues in v1

- **Tense inconsistency** — ~85 % of v1 questions use past tense ("X was announced") instead of future tense ("X will be announced"). See `pipelines/tense-normalization/` for the v1b fix → `05_curated_v1b_tense_fixed.jsonl`.
- **Yes/no skew** — 71 % of v1 questions are yes/no, 29 % free-form. See `pipelines/question-gen-v2/` for balanced regeneration → `05_curated_v2_1000.jsonl`.

## Cost / runtime

Total pipeline end-to-end (all 5 stages):
- **LLM cost**: ~$30 (GPT-4o-mini for 01; GPT-4o for 03)
- **Compute**: CPU + one A100 for embedding + local FAISS
- **Wall-clock**: ~3 hours (dominated by 04 retrieval at ~3.5 s/question)

## Quick start

```bash
cd pipelines/question-gen-v1

# Stage 1: classify 100K articles
python 01_polgeo_event_filter.py --sample 100000 --concurrency 25 \
  --output ../../datasets/questions/01_phase1_pol-geo-event-classified.jsonl

# Stage 2: cluster
python 02_event_clustering.py \
  --input ../../datasets/questions/01_phase1_pol-geo-event-classified.jsonl \
  --output ../../datasets/questions/02_phase2_clusters.jsonl

# Stage 3: generate questions
python 03_question_generation.py --concurrency 20 \
  --input ../../datasets/questions/02_phase2_clusters.jsonl \
  --output ../../datasets/questions/03_phase3_questions_v1.jsonl

# Stage 4: attach evidence articles
python 04_evidence_retrieval.py \
  --input ../../datasets/questions/03_phase3_questions_v1.jsonl \
  --output ../../datasets/questions/04_phase4_with_retrieval.jsonl

# Stage 5: curate final 1K
python 05_curate.py \
  --input ../../datasets/questions/04_phase4_with_retrieval.jsonl \
  --output ../../datasets/questions/05_curated_v1_1000.jsonl
```
