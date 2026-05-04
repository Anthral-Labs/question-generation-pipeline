"""Build two HF datasets from Phase 4 v2 output and push to the Hub.

Splits 2139 questions into:
  - rajatagarwal457/gdelt-forecast-binary  (yes_no, 1215 rows)
  - rajatagarwal457/gdelt-forecast-freeform (name+number+free_form+date, 924 rows)

Both keep `sources_agree` as a column so users can filter the 5 borderline rows.

Usage:
  HF_TOKEN=hf_... python build_and_push_hf.py --input phase4_with_retrieval_v2.jsonl
"""
import argparse
import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, create_repo, upload_file


HF_USER = "rajatagarwal457"
BINARY_REPO = f"{HF_USER}/gdelt-forecast-binary"
FREEFORM_REPO = f"{HF_USER}/gdelt-forecast-freeform"

CARD_HEADER_BINARY = """---
license: cc-by-4.0
language:
- en
pretty_name: GDELT-Forecast Binary
size_categories:
- 1K<n<10K
task_categories:
- text-generation
- question-answering
tags:
- forecasting
- temporal-reasoning
- gdelt
- news
- evaluation
---

# GDELT-Forecast Binary

1,215 yes/no forecasting questions generated from clusters of news articles in the GDELT 2.0 corpus (Aug 2025 – Apr 2026). Each question is paired with the original seed-event articles, top-5 retrieved evidence articles dated strictly before the question creation date, and a verified ground-truth answer.

## Intended use

Training and evaluating LLM-based forecasting models in a *strict forecasting posture* — the model sees only news that was publicly available before the question's creation date, then predicts the resolution. Companion to [`gdelt-forecast-freeform`](https://huggingface.co/datasets/rajatagarwal457/gdelt-forecast-freeform), which contains 924 non-binary questions (name, number, date, free-form) built from the same corpus.

## How it was built

Five-stage pipeline over the GDELT 2.0 corpus (~31.7 M articles):

1. **Politics/geopolitics filter** — GPT-4o-mini classifies articles by topic; ~2 % retained.
2. **Event clustering** — articles describing the same event clustered with a similarity-graph approach. 2,721 clusters of size 3-5 retained.
3. **Question generation** — GPT-4o reads each cluster and writes a forecasting question that resolves *after* the most recent article in the cluster. Answer type pre-assigned (here: yes/no). Sources must agree on the answer.
4. **Evidence retrieval** — for each question, top-5 articles retrieved from the corpus via TF-IDF ∪ OpenAI-embed FAISS → OpenAI rerank, filtered to publication date strictly < question creation date.
5. **Aggregation** — questions with ≥ 5 evidence articles kept. No similarity-based dedup at this stage (we leave that to downstream consumers).

## Schema

| Column | Type | Description |
|---|---|---|
| `qid` | int | Synthetic question ID. Stable within this release. |
| `cluster_id` | int | ID of the source event cluster. |
| `cluster_size` | int | Number of articles in the source cluster (3-5). |
| `question_title` | string | The forecasting question itself. |
| `background` | string | One- or two-sentence summary of the event context. |
| `resolution_criteria` | string | How the answer is defined and what counts as a match. |
| `answer_type` | string | Always `yes_no` in this dataset. |
| `ground_truth_answer` | string | Either `yes` or `no`. |
| `question_start_date` | string (YYYY-MM-DD) | The cutoff. **No information from this date or later is allowed when forecasting.** |
| `resolution_date` | string (YYYY-MM-DD) | When the question's outcome is known. |
| `seed_urls` | list[string] | URLs of the original cluster articles (the ones GPT-4o read to generate the question). |
| `seed_dates` | list[string] | Publication dates of the seed articles. |
| `evidence_articles` | list[struct] | Top-5 retrieved evidence articles. Each: `{url, date, source, text}`. All dated strictly before `question_start_date`. |
| `sources_agree` | bool | Whether the seed articles' implied answers agreed during generation. 5 rows have `False`; treat with caution. |
| `quality_flags` | list[string] | Empty in this release. |
| `required_type` | string | The answer type that was requested at generation time (always `yes_no` here). |

## Statistics

- **Total questions**: 1,215
- **Cluster size**: 3 → 538, 4 → 251, 5 → 426
- **Sources agree**: 1,212 / 1,215
- **Date range** (`question_start_date`): late Aug 2025 → mid Mar 2026
- **Median forecast horizon** (cutoff → resolution): ~14 days
- **Ground-truth balance**: roughly 60 / 40 yes / no

## Strict forecasting posture

`question_start_date` is the cutoff. The retrieval pipeline filters all evidence to dates `< question_start_date`. If you build your own retrieval, **respect this cutoff** — articles dated on or after `question_start_date` may contain explicit answers, leading to leakage.

## Known limitations

- **GDELT date metadata** is trusted; we have not audited mis-dating systematically.
- Some questions may be **answerable from priors alone** if the model has memorised related real-world events. We recommend pairing with a no-context baseline run.
- Some questions are **near-duplicates** of others (no dedup at this stage). If you need a dedup'd subset, embed `question_title` and drop pairs with cosine sim ≥ 0.85.

## Citation

If you use this dataset, please cite:

```bibtex
@misc{anthral2026gdeltforecast,
  title  = {GDELT-Forecast: Strict-cutoff forecasting benchmarks from GDELT news clusters},
  author = {Rajat Agarwal and Anthral Labs},
  year   = {2026},
  url    = {https://huggingface.co/datasets/rajatagarwal457/gdelt-forecast-binary},
}
```

## License

CC-BY-4.0, matching the upstream GDELT 2.0 license. Attribution: cite this dataset and acknowledge GDELT as the source corpus.
"""

CARD_HEADER_FREEFORM = """---
license: cc-by-4.0
language:
- en
pretty_name: GDELT-Forecast Free-form
size_categories:
- n<1K
task_categories:
- text-generation
- question-answering
tags:
- forecasting
- temporal-reasoning
- gdelt
- news
- evaluation
---

# GDELT-Forecast Free-form

924 free-form forecasting questions (named entities, numbers, dates, short narrative answers) generated from clusters of news articles in the GDELT 2.0 corpus (Aug 2025 – Apr 2026). Each question is paired with the original seed-event articles, top-5 retrieved evidence articles dated strictly before the question creation date, and a verified ground-truth answer.

## Intended use

Training and evaluating LLM-based forecasting models on *non-binary* questions in a *strict forecasting posture*. Companion to [`gdelt-forecast-binary`](https://huggingface.co/datasets/rajatagarwal457/gdelt-forecast-binary) (1,215 yes/no questions from the same corpus).

This split is harder than the binary one in two ways:
- **Open answer space**: the model must generate the right name / number / date / phrase rather than choose between two options.
- **Judging cost**: exact-match doesn't work for most rows — you need a fuzzy judge (e.g., GPT-4o) to score predictions.

## Distribution by answer type

| `answer_type` | Count | Description |
|---|---|---|
| `name` | 402 | Person, organization, location, or other proper noun |
| `number` | 370 | Numeric quantity (allow ±1 % relative error per OpenForecaster convention) |
| `free_form` | 140 | Short narrative or open-ended answer |
| `date` | 12 | A specific date |

## How it was built

Same five-stage pipeline as [`gdelt-forecast-binary`](https://huggingface.co/datasets/rajatagarwal457/gdelt-forecast-binary). At Phase 3 (question generation), each cluster was assigned a non-yes/no answer type by GPT-4o based on what kind of question best fit the underlying event. See the binary dataset card for full pipeline details.

## Schema

Identical to `gdelt-forecast-binary`. See that card's "Schema" section. Notable differences:

- `answer_type` ∈ `{name, number, free_form, date}`
- `ground_truth_answer` is a free-form string
- `required_type` documents what the generation prompt asked for; it usually matches `answer_type` but the model occasionally produced a different valid type

## Statistics

- **Total questions**: 924
- **Cluster size**: 3 → 351, 4 → 199, 5 → 374
- **Sources agree**: 922 / 924
- **Date range** (`question_start_date`): late Aug 2025 → mid Mar 2026

## Strict forecasting posture

Same as the binary split. **Respect the `question_start_date` cutoff** when building your own retrieval.

## Judging non-binary answers

Exact-match is too strict for most rows. We recommend the OpenForecaster-style GPT-4o judge prompt:

> Your task is to judge whether the given response to a question matches a given ground truth answer or not.
> For numeric answers, the relative error must be ≤ 1 % to count as a match.
> For names and free-form answers, the response can be more specific or paraphrase the ground truth, but must cover the same information.

Implementation reference: `local_reward.py` in the [Anthral forecast-research repo](https://github.com/Anthral-Labs/forecast-research).

## Known limitations

Same as the binary split. Additionally: **answer phrasing variance** is high. The same fact may be expressed many valid ways; do not rely on exact-match scoring.

## Citation

```bibtex
@misc{anthral2026gdeltforecast,
  title  = {GDELT-Forecast: Strict-cutoff forecasting benchmarks from GDELT news clusters},
  author = {Rajat Agarwal and Anthral Labs},
  year   = {2026},
  url    = {https://huggingface.co/datasets/rajatagarwal457/gdelt-forecast-freeform},
}
```

## License

CC-BY-4.0, matching upstream GDELT 2.0.
"""


def normalise_row(r: dict, qid: int) -> dict:
    """Project the phase4 row onto the public schema."""
    ev = []
    for a in r.get("evidence_articles", []):
        ev.append({
            "url": a.get("url", ""),
            "date": str(a.get("date", "")),
            "source": a.get("source", ""),
            "text": a.get("text", ""),
        })
    return {
        "qid": qid,
        "cluster_id": int(r.get("cluster_id", -1)),
        "cluster_size": int(r.get("cluster_size", 0)),
        "question_title": r.get("question_title", ""),
        "background": r.get("background", ""),
        "resolution_criteria": r.get("resolution_criteria", ""),
        "answer_type": r.get("answer_type", ""),
        "ground_truth_answer": str(r.get("ground_truth_answer", "")),
        "question_start_date": str(r.get("question_start_date", ""))[:10],
        "resolution_date": str(r.get("resolution_date", ""))[:10],
        "seed_urls": list(r.get("seed_urls", [])),
        "seed_dates": [str(d) for d in r.get("seed_dates", [])],
        "evidence_articles": ev,
        "sources_agree": bool(r.get("sources_agree", False)),
        "quality_flags": list(r.get("quality_flags", [])),
        "required_type": r.get("required_type", ""),
    }


def write_split(rows: list[dict], out_dir: Path, name: str, card_header: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / f"{name}.parquet"
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, parquet_path, compression="snappy")
    card_path = out_dir / "README.md"
    card_path.write_text(card_header)
    print(f"  wrote {parquet_path} ({parquet_path.stat().st_size / 1e6:.1f} MB) and {card_path}")
    return parquet_path, card_path


def push_to_hub(repo_id: str, parquet_path: Path, card_path: Path, token: str) -> None:
    print(f"\n→ {repo_id}")
    create_repo(repo_id, repo_type="dataset", exist_ok=True, token=token)
    upload_file(
        repo_id=repo_id,
        repo_type="dataset",
        path_in_repo=f"data/{parquet_path.name}",
        path_or_fileobj=str(parquet_path),
        token=token,
    )
    upload_file(
        repo_id=repo_id,
        repo_type="dataset",
        path_in_repo="README.md",
        path_or_fileobj=str(card_path),
        token=token,
    )
    print(f"   ✓ pushed → https://huggingface.co/datasets/{repo_id}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/tmp/phase4v2.jsonl")
    ap.add_argument("--out-dir", default="datasets/hf_export")
    ap.add_argument("--push", action="store_true", help="Push to Hugging Face Hub (needs HF_TOKEN env var)")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.input)]
    print(f"Loaded {len(rows)} phase4 rows from {args.input}")

    binary, freeform = [], []
    for i, r in enumerate(rows):
        out = normalise_row(r, qid=i)
        (binary if out["answer_type"] == "yes_no" else freeform).append(out)
    print(f"  binary: {len(binary)}, freeform: {len(freeform)}")

    out_dir = Path(args.out_dir)
    bin_pq, bin_card = write_split(binary, out_dir / "binary", "gdelt_forecast_binary", CARD_HEADER_BINARY)
    ff_pq, ff_card = write_split(freeform, out_dir / "freeform", "gdelt_forecast_freeform", CARD_HEADER_FREEFORM)

    if args.push:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise SystemExit("HF_TOKEN env var not set")
        push_to_hub(BINARY_REPO, bin_pq, bin_card, token)
        push_to_hub(FREEFORM_REPO, ff_pq, ff_card, token)


if __name__ == "__main__":
    main()
