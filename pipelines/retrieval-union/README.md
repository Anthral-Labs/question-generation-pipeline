# Static union retrieval (TF-IDF ∪ OAI-FAISS → rerank → top-5)

The retrieval pipeline used by every experiment 001–011.

## Why union retrieval

On pol/geo questions, neither TF-IDF nor dense embedding retrieval alone gives satisfactory coverage:
- **TF-IDF** catches high-salience surface matches (named entities, distinctive phrases) but misses paraphrases
- **Dense (OpenAI text-embedding-3-small)** catches semantic similarity but underperforms on entity-heavy queries

The union of top-50 from each → dedup by URL → rerank by dense-embedding cosine vs. query → top-5 achieves significantly higher coverage than either alone (~84 % coverage of the 320 pol/geo test set vs. ~60 % for dense-alone or TF-IDF-alone).

## Scripts

- `retrieve_aljz.py` — adapted for the aljazeeraLate2025 split. Has `--date-field {resolution_date, question_start_date}` flag for loose vs strict posture.
- `retrieve_pg_320.py` — same pipeline for the 320-question pol/geo test set
- `retrieve_pg_320_creation_cutoff.py` — creation-date-specific variant used for a legacy eval
- `retrieve_creation_cutoff_politics_geo.py` — generic pol/geo retrieval
- `retrieve_for_new_eval.py` — general eval-set retrieval
- `build_faiss_index.py` (née `assemble_openai_embed_index.py`) — one-time corpus-side FAISS build (moved to `infra/corpus-build/` as well; this copy for convenience)

## Inputs / outputs

**Input**:
- Questions JSONL (has `question_title`, `created_at` or `question_start_date`)
- TF-IDF index at `/data/tfidf_index/`
- OAI FAISS at `/mnt/data2/openai_embed/faiss.index` + metadata

**Output**:
- One line per question: `{qid, chunks: [{title, domain, date, text, url, source}, ...]}`
- Top-5 chunks per question, content-hash-deduped

## Date cutoff semantics

Every retrieval script enforces `article_date < date_cutoff`:
- `loose` / `resolution_date`: article must be published before resolution — allows "leakage window"
- `strict` / `question_start_date`: article must be published before question creation — leakage-clean
- `dayminus1`: article must be published before `resolution_date − 1 day` — removes final-24h leakage

Each experiment card documents which posture it used.

## Quick start

```bash
# Loose retrieval for aljz
python retrieve_aljz.py --date-field resolution_date \
  --output ../../datasets/retrieval/aljz_with_our_retrieval_loose.jsonl

# Strict retrieval for aljz
python retrieve_aljz.py --date-field question_start_date \
  --output ../../datasets/retrieval/aljz_with_our_retrieval_strict.jsonl
```
