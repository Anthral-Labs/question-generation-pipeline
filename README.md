# question-generation-pipeline

End-to-end code that generates the **forecasting questions** behind Anthral Labs' GDELT-derived datasets:

- [`rajatagarwal457/gdelt-forecast-binary`](https://huggingface.co/datasets/rajatagarwal457/gdelt-forecast-binary) — 1,215 yes/no
- [`rajatagarwal457/gdelt-forecast-freeform`](https://huggingface.co/datasets/rajatagarwal457/gdelt-forecast-freeform) — 924 free-form (name / number / date / phrase)

Built from the **GDELT 2.0** news corpus (~31.5 M articles, Aug 2025 – Apr 2026). Each question is paired with the original event-cluster articles plus a top-K bundle of retrieved evidence dated **strictly before** the question's creation date — so it can be used for leakage-free forecasting evaluation out of the box.

---

## TL;DR

Two complementary pipelines for turning a news corpus into forecasting questions:

| Pipeline | What it does | Where it ran | Output |
|---|---|---|---|
| **v2-balanced** *(canonical)* | 5-stage classify → cluster → generate (50/50 yes-no/free-form) → retrieve → curate, single-shot GPT-4o | The two HF datasets above | ~2,700 clusters → ~2,200 questions → 1,215 binary + 924 free-form |
| **v3-react** *(experimental)* | Single multi-tool ReAct agent (`gpt-5`, `reasoning_effort=medium`) does seed-search → confirm → forward-resolution → submit per question | Smoke test only (5 / 5 valid, see `experiments/025-react-question-gen-gdelt.md`) | Drop-in alternative producing the same schema; ~5 min/q at ~$3/q |

The HF datasets live above were produced by **v2-balanced**. v3-react is the next-gen generator — more capable, more expensive — modelled on FutureSearch's *Automating Forecasting Question Generation and Resolution* (arxiv 2601.22444) but using our **frozen** corpus instead of live web search for reproducibility.

---

## v2-balanced — the pipeline that produced the published datasets

```
GDELT 2.0 corpus (~31.5 M articles, Aug 2025 – Apr 2026)
       │
       ▼
┌──────────────────────────┐
│ 01 polgeo_event_filter   │ Sample 100K · GPT-4o-mini classifies
│                          │ {POLITICS, GEOPOLITICS, OTHER} × {EVENT=YES, NO}
│   pipelines/v1/          │ → ~25K pol/geo event candidates
└─────────────┬────────────┘
              ▼
┌──────────────────────────┐
│ 02 event_clustering      │ OpenAI text-embedding-3-small +
│                          │ cosine NN within ±7 days
│   pipelines/v1/          │ → 2,721 clusters of size 3-5
└─────────────┬────────────┘
              ▼
┌──────────────────────────┐
│ 03 question_generation   │ GPT-4o per cluster · pre-assigned answer
│      _balanced.py        │ type (yes_no / free_form) · `skip=true` if
│                          │ the cluster doesn't naturally support it
│   pipelines/v2-balanced/ │ → ~2,250 candidate questions
└─────────────┬────────────┘
              ▼
┌──────────────────────────┐
│ 04 evidence_retrieval    │ TF-IDF ∪ OpenAI-embed FAISS · top-50 each
│                          │ → URL-dedup → dense rerank → top-5
│                          │ Hard date filter `article_date < q_start_date`
│   pipelines/v1/          │ → 1,987 q with retrieval bundled
└─────────────┬────────────┘
              ▼
┌──────────────────────────┐
│ 05 curate                │ Title-similarity dedup · cluster-size
│                          │ balance · answer-type balance
│   pipelines/v1/          │ → 2,139 final after relaxed budget
└─────────────┬────────────┘
              ▼
┌──────────────────────────┐
│ build_and_push_hf.py     │ Splits 2,139 → binary (1,215) + free-form
│                          │ (924) parquet, writes dataset cards, pushes
│   pipelines/dataset-     │
│   publishing/            │ → HF Hub
└──────────────────────────┘
```

**Why v1 stages are reused.** Only stage 03 of v1 had an answer-type skew problem (71 % yes/no, 29 % free-form). v2 fixes that one stage. Stages 01/02/04/05 are unchanged — symlinking would also work, but we keep an explicit `v2-balanced/` directory holding only the changed file so the diff is obvious.

**Cost / runtime end-to-end:** ~$30 in LLM calls, ~3 hours wall (mostly stage 04 retrieval at ~3.5 s/q on CPU + one A100 for the embedding step).

---

## v3-react — experimental successor

A single ReAct-style agent (`gpt-5`, native function calling) that does the whole thing end-to-end per question, with three tools:

- `search_gdelt(query, date_min, date_max, k)` — TF-IDF ∪ FAISS over the same frozen corpus
- `fetch_article(id)` — full article text
- `submit_question(...)` — typed schema-enforced submit

Internally the agent goes through three phases per question:
1. **Search-seed** (turns 1-4) — find a forecast-worthy event in the seed window
2. **Confirm-event** (turns 5-8) — narrower searches + `fetch_article` to verify details
3. **Forward-resolution** (turns 9-12) — search the corpus *after* the candidate `resolution_date` to derive ground truth
4. **Submit** (turns 13-17), with `tool_choice` forced to `submit_question` on the final turn

5 / 5 successful submits in the smoke test. Full card and the 5 produced questions: [`experiments/025-react-question-gen-gdelt.md`](experiments/025-react-question-gen-gdelt.md).

This is the path forward for scaling, but the published HF datasets were produced by v2.

---

## Repo layout

```
pipelines/
  v1/                          5-stage corpus-driven pipeline (the original)
    01_polgeo_event_filter.py
    02_event_clustering.py
    03_question_generation.py        ← superseded by v2's balanced version
    04_evidence_retrieval.py
    05_curate.py
    README.md
  v2-balanced/                 swap-in stage 03 with 50/50 answer-type balance
    03_question_generation_balanced.py
    README.md
  v3-react/                    experimental ReAct multi-tool generator
    agent_gen_react.py
    run_smoke.sh
  retrieval-union/             stage-04 dependency (TF-IDF ∪ FAISS → rerank)
    retrieve_creation_cutoff_politics_geo.py
    retrieve_pg_320_creation_cutoff.py
    retrieve_for_new_eval.py
    README.md
  tense-normalization/         post-hoc fix for v1's past-tense skew
    tense_fix.py
    README.md
  dataset-publishing/
    build_and_push_hf.py       splits curated output → binary + freeform parquet → HF
    README_binary.md           dataset card published with the binary HF dataset
    README_freeform.md         dataset card for the free-form HF dataset

experiments/
  025-react-question-gen-gdelt.md   full card for the v3-react smoke
  025-results/gen_smoke_5.jsonl     the 5 questions the v3 smoke produced (validates schema)
```

---

## Quick start (v2-balanced, the canonical run)

```bash
# Set this — every script reads it lazily
export OPENAI_API_KEY=sk-...
export OUT=datasets/questions

# 1. classify pol/geo events from a 100K GDELT sample
python pipelines/v1/01_polgeo_event_filter.py --sample 100000 --concurrency 25 \
  --output $OUT/01_phase1_pol-geo-event-classified.jsonl

# 2. cluster
python pipelines/v1/02_event_clustering.py \
  --input  $OUT/01_phase1_pol-geo-event-classified.jsonl \
  --output $OUT/02_phase2_clusters.jsonl

# 3. generate questions (balanced 50/50 answer-type)
python pipelines/v2-balanced/03_question_generation_balanced.py --concurrency 20 \
  --input  $OUT/02_phase2_clusters.jsonl \
  --output $OUT/03_phase3_questions_v2.jsonl

# 4. attach evidence (date-filtered, leakage-free by construction)
python pipelines/v1/04_evidence_retrieval.py \
  --input  $OUT/03_phase3_questions_v2.jsonl \
  --output $OUT/04_phase4_with_retrieval_v2.jsonl

# 5. curate, dedupe, balance
python pipelines/v1/05_curate.py \
  --input  $OUT/04_phase4_with_retrieval_v2.jsonl \
  --output $OUT/05_curated_v2.jsonl

# 6. publish to Hugging Face (binary + freeform splits, with dataset cards)
HF_TOKEN=hf_... python pipelines/dataset-publishing/build_and_push_hf.py \
  --input $OUT/04_phase4_with_retrieval_v2.jsonl
```

`pipelines/v1/04_evidence_retrieval.py` expects the TF-IDF and FAISS indexes to be present locally; see [`pipelines/retrieval-union/README.md`](pipelines/retrieval-union/README.md) for the index format.

To try v3-react instead:

```bash
bash pipelines/v3-react/run_smoke.sh
```

---

## Citations

```bibtex
@misc{anthral_qgen_pipeline_2026,
  author = {Anthral Labs},
  title  = {Question-generation pipeline: GDELT-derived forecasting questions for LLM evaluation},
  year   = {2026},
  url    = {https://github.com/Anthral-Labs/question-generation-pipeline},
}
```

The v3-react pipeline implements the generator half of:

> Bezou-Vrakatseli, Phan, Halawi, Mazeika et al. *Automating Forecasting Question Generation and Resolution.* (arXiv 2601.22444, Jan 2026)

— but with `search_gdelt` against a frozen corpus instead of live `web_search`, for reproducibility.

---

## License

Code: MIT. Data files (questions, retrieval, dataset cards): CC-BY-4.0. See `LICENSE`. The retrieved article text fields ultimately come from the GDELT 2.0 corpus — respect upstream news-publisher licenses when redistributing.
