# 025 — ReAct question generator on the frozen GDELT corpus

| | |
|---|---|
| **Status** | ✅ Smoke complete (5/5 successful submits, all questions look real and correctly framed) |
| **Date** | 2026-05-03 |
| **Model** | `gpt-5` with `reasoning_effort="medium"` via OpenAI Chat Completions + native function calling |
| **Tools** | `search_gdelt(query, date_min, date_max, k)`, `fetch_article(id)`, `submit_question(...)` |
| **Corpus** | Frozen GDELT 2.0 (Aug 2025 → Apr 2026, ~31.5M articles), TF-IDF ∪ OpenAI-embed FAISS |
| **Wall time** | 5 questions / 28 min total / ~5.6 min per question |
| **Cost** | ~$15-20 for the smoke (gpt-5 with medium reasoning + multiple tool calls per question) |

## Why this experiment exists

Implements the **generator half** of FutureSearch's "Automating Forecasting Question Generation and Resolution" (arxiv 2601.22444, Jan 2026), but **using our frozen GDELT corpus instead of live web search**. The paper's contribution is a multi-agent ReAct pipeline that turns a seed news event into a polished forecasting question with derived ground truth. We swap their `web_search` tool for `search_gdelt` against our reproducible FAISS index — same agentic pattern, deterministic source corpus.

This gives us a path to scale beyond the existing **Phase 1-5 generator** (which produces `gdelt-forecast-binary` / `gdelt-forecast-freeform` on HuggingFace via single-shot GPT-4o on pre-clustered articles). The new ReAct generator is more capable — it can search dynamically, search forward to derive ground truth, and use richer prompting — at the cost of being more expensive per question.

The companion live-web **resolver** (paper's other half) lives separately at `pipelines/question-resolution-live/resolve_question.py`. Resolver uses GPT-5 + the OpenAI Responses API's built-in `web_search` tool (since our frozen corpus may not always contain post-resolution coverage for newer questions).

## Method

### Single agent, single question, multi-stage internally

For each seed (a topic hint + a date window for the seed event), the agent:

1. **Search-seed phase** (turns 1-4): broad searches in the seed window to find a forecast-worthy event
2. **Confirm-event phase** (turns 5-8): narrower searches + `fetch_article` on the most relevant snippet to verify event details
3. **Forward-resolution phase** (turns 9-12): searches the corpus AFTER the candidate `resolution_date` for evidence of what actually happened
4. **Submit** (turn 13-17): `submit_question(...)` with the populated schema

Built-in safeguards:
- `MAX_TURNS = 18` (after smoke iteration — initial 12 was too tight)
- Budget-pressure system messages injected when ≤4 turns remain
- `tool_choice` forced to `submit_question` on the final turn (model can't skip)
- Question schema enforced via OpenAI function-calling (typed args, required fields)

### Output schema

Matches the existing Phase 5 curated format so it's a drop-in alternative:

```json
{
  "question_title": "...",
  "background": "...",
  "resolution_criteria": "...",
  "answer_type": "yes_no" | "name" | "number" | "date" | "free_form",
  "ground_truth_answer": "yes" | "no" | "<string>" | "unknown",
  "question_start_date": "YYYY-MM-DD",
  "resolution_date": "YYYY-MM-DD",
  "seed_urls": [...],
  "seed_dates": [...],
  "sources_agree": true | false,
  "quality_flags": [...],
  "agent_notes": "..."
}
```

### FutureSearch-style prompting choices baked in

- **Dual-bounded temporal framing**: question must say "between [start] and [end]", never just "by [end]". Forces the agent to pin both ends of the resolution window.
- **Resolution criteria must name authoritative source classes** (Reuters, AP, AFP, BBC, official agency statements) explicitly.
- **One question per session**: avoids the agent trying to bundle multiple ideas. Pick the best one.
- **Explicit `ground_truth_unknown_in_corpus` flag** if the agent can't find post-resolution coverage — prevents invented GT.

## Smoke results — 5 seeds × 1 question each

| # | Seed topic + window | Generated question | GT (agent-derived) | Turns | Wall (s) |
|---|---|---|---|---|---|
| 1 | Ukraine-Russia / 2025-08-15 → 2025-09-15 | Will Trump+Putin+Zelensky hold a trilateral meeting between 2025-08-19 and 2025-10-14? | **no** (Budapest summit cancelled) | 13 | 176 |
| 2 | South Asian / 2025-08-15 → 2025-09-15 | Will Nepal's Election Commission announce the next general election date/schedule between 2025-09-15 and 2025-11-20? | **yes** | 15 | 272 |
| 3 | Middle East / 2025-09-01 → 2025-10-01 | Between 2025-09-10 and 2025-11-14, will mediators publicly announce an Israel-Hamas ceasefire-hostage-release agreement? | **yes** (Oct 29 announcement) | 17 | 244 |
| 4 | European / 2025-08-15 → 2025-09-30 | Will Moldova's PAS win ≥51 of 101 seats in the Sep 28 election (results announced 2025-09-25 → 2025-10-20)? | **yes** (PAS got 55) | 5 | 76 |
| 5 | African / 2025-09-01 → 2025-10-01 | Between 2025-09-29 and 2025-11-25, will Guinea's junta leader Doumbouya formally submit his presidential candidacy? | **yes** | 13 | 215 |

### Quality assessment

All 5 questions:
- ✅ Real, non-trivial events (the agent actively researched and chose, not single-shot from a pre-clustered batch)
- ✅ Dual-bounded temporal framing
- ✅ Resolution criteria name Reuters/AP/AFP/BBC + official sources
- ✅ Ground truth derived from forward-search in the corpus (no `unknown` flags, all `sources_agree=True`)
- ✅ Agent notes explain why the question is forecast-worthy and how GT was derived

Sample agent reasoning trail (Q5, Guinea):
- Seed search hits Sep 21 referendum + Sep 29 announcement of Dec 28 election
- Agent fetches multiple seed articles to confirm
- Forward search to Nov 2025 finds `ewn.co.za/.../guinea-junta-chief-officially-enters-race-for-president` (Nov 3)
- Confirms candidacy → GT = "yes"
- Submits with 6 seed URLs spanning Sept-Nov, sources_agree=True

The generator is **doing the FutureSearch pattern correctly**: search → fetch → search forward → derive GT → submit.

## Reproduce

```bash
# On VM #1 (where /data/cleaned + /mnt/data2/openai_embed live)
set -a; source /data/.env; set +a   # OPENAI_API_KEY

uv run --no-project \
  --with openai --with faiss-cpu --with 'numpy<2' --with scipy --with scikit-learn --with pydantic \
  python pipelines/question-gen-v3-react/agent_gen_react.py \
    --seed-topic "South Asian elections" \
    --seed-date-min 2025-08-15 \
    --seed-date-max 2025-09-30 \
    --output ~/q3_one.jsonl \
    --model gpt-5 \
    --reasoning-effort medium

# Or run the 5-seed smoke
bash pipelines/question-gen-v3-react/run_smoke.sh
```

## Scaling

To replace Phase 1-5 (or run alongside it) for a larger corpus:

| | Cost / question | Wall time / question | 1k questions |
|---|---|---|---|
| Phase 1-5 (existing) | ~$0.025 | <1 sec (single GPT-4o call) | ~$25, <30 min |
| **025 ReAct** | **~$3-4** | **~5 min** | **~$3,000-4,000, ~3.5 hrs (parallelism)** |

ReAct is **120-160× more expensive per question**. Worth it only if quality is meaningfully better.

### Where ReAct should beat Phase 1-5

- **Forward-search GT derivation**: Phase 5 curates GT from cluster articles (which may include articles after the question's stated `resolution_date` — leakage source). ReAct explicitly searches the post-resolution window and cites those articles. Cleaner provenance.
- **Multi-event reasoning**: Phase 1-5 commits to a single article cluster. ReAct can pivot if a seed search reveals a more interesting event nearby.
- **Verifier built into generation**: prompt + tool-choice constraints prevent malformed questions. Phase 5 needs a separate dedup + flag pass.

### Where Phase 1-5 wins

- **Cost**: 100× cheaper.
- **Coverage**: pre-clustering ensures the question's evidence base is ≥3 articles. ReAct may pick a niche event with thin coverage.
- **Reproducibility**: same corpus → same questions. ReAct is non-deterministic at temp>0 (we used reasoning_effort=medium which has nondet sampling under the hood).

### Recommendation

Use ReAct for **harder / more research-heavy topics** where Phase 1-5 underperforms — e.g., questions requiring synthesis of multiple events, or where ground truth lives in the post-resolution window not the seed cluster. Use Phase 1-5 for **bulk volume** at low marginal cost.

A hybrid pipeline: Phase 1-5 produces 1000s of cheap questions; ReAct produces 100-200 polished questions; Phase 6-style verifier ensemble (FutureSearch-style) flags Phase 1-5 questions that fail quality checks.

## Artifacts

- Code: [`pipelines/question-gen-v3-react/agent_gen_react.py`](../../pipelines/question-gen-v3-react/agent_gen_react.py), [`run_smoke.sh`](../../pipelines/question-gen-v3-react/run_smoke.sh)
- Results: [`results/gen_smoke_5.jsonl`](results/gen_smoke_5.jsonl) — 5 questions + full ReAct trace per question

## Related work

- **FutureSearch (arxiv 2601.22444)**: live-web ReAct generator + ensemble verifier + automated resolver. We build on the generator pattern, swap the search backend.
- **Pitfalls in Evaluating Language Model Forecasters** ([arxiv 2506.00723](https://arxiv.org/abs/2506.00723)): names "temporal leakage" as the top failure mode. Our `seed_dates` capture lets us audit per-question whether the seed article actually predates the resolution event (mitigating one form of leakage at the question level).
- **Simulated Ignorance Fails** ([arxiv 2601.13717](https://arxiv.org/abs/2601.13717)): even "prompted-cutoff" generation leaks ~70% of the way back to full-knowledge performance. Our retrieval-only generator (no model uses live web during generation) is a stronger isolation than that.

## Followups

1. **026** — Live-web resolver (the second half of the FutureSearch pipeline). Code already drafted at `pipelines/question-resolution-live/resolve_question.py`. Needs smoke test against ground-truth questions from existing HF datasets.
2. **027** — End-to-end pipeline: generator (025) → resolver (026) on a few hundred Q's. Compare resolver's GT to the generator's auto-derived GT — agreement rate is the trust signal.
3. Scale 025 to ~100 questions across diverse seed topics for a real benchmark contribution. Compare resulting questions vs Phase 5's `gdelt-forecast-binary` for quality.
