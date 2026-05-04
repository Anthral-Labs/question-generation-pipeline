"""
Phase 3: generate a forecast question from each cluster of 3-5 pol/geo event articles.

Input:  /mnt/data2/q-gen/data/phase2_clusters.jsonl   (from Phase 2)
Output: /mnt/data2/q-gen/data/phase3_questions.jsonl

For each cluster, call GPT-4o (sync or batch API) to:
  1. Identify the bounded factual outcome described across the articles
  2. Phrase a question that could have been asked BEFORE the event
  3. Extract ground-truth answer with a confidence marker that all sources agree
  4. Produce resolution_criteria and answer_type

Schema of output rows (match OpenForesight-style so we can reuse training pipeline):
  {
    "cluster_id": int,
    "question_title": str,
    "background": str,
    "resolution_criteria": str,
    "answer_type": "name" | "date" | "number" | "yes_no",
    "resolution_date": "YYYY-MM-DD",    # = date of seed article (event happened this day)
    "question_start_date": "YYYY-MM-DD", # = resolution_date - 14 days (reasonable forecast window)
    "ground_truth_answer": str,
    "sources_agree": bool,               # do all articles corroborate?
    "quality_flags": list[str],          # any concerns (e.g., "low_confidence", "partial_agreement")
    "seed_urls": [str],                  # URLs of cluster articles
  }
"""
import argparse
import json
import logging
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

MODEL = "gpt-4o"   # GPT-4o (not mini) — quality matters for question generation
MAX_TEXT_CHARS = 1800
FORECAST_WINDOW_DAYS = 14   # question created this many days before event

PROMPT_TEMPLATE = """You will be given {n} news articles, all describing the same real-world event. Your task is to generate a high-quality forecasting question that could have been asked BEFORE the event occurred.

A good forecasting question:
- Has a single clear factual answer that all the articles corroborate
- Is phrased specifically (a name, date, number, or yes/no outcome) — not vague speculation
- Would have been genuinely uncertain at the time a forecaster was asked
- Has a resolution that can be unambiguously verified from the articles

Return your response as a JSON object with these fields:

{{
  "question_title": "one-sentence question phrased as it would be asked BEFORE the event",
  "background": "2-3 sentence factual context that a forecaster would have known before the event (no spoilers about the outcome)",
  "resolution_criteria": "precise rules for how this question resolves, including which source would be authoritative",
  "answer_type": "name" | "date" | "number" | "yes_no",
  "ground_truth_answer": "the concrete resolved answer as a short string",
  "sources_agree": true | false,
  "quality_flags": ["string", ...],
  "skip": true | false
}}

Set "skip": true if:
- The articles don't describe a single bounded event (too vague, multi-part, ongoing)
- The articles disagree on the outcome
- The event is trivial / not worth forecasting about
- You can't identify a specific factual outcome

If skip=true, other fields can be null.

Do NOT reveal the outcome in question_title or background.

Here are the {n} articles:

{articles_block}

Respond with ONLY the JSON object. No preamble, no explanation."""


def format_articles(arts: list[dict]) -> str:
    blocks = []
    for i, a in enumerate(arts, 1):
        text = (a.get("text_prefix") or "")[:MAX_TEXT_CHARS]
        blocks.append(f"=== Article {i} ({a['date']}) ===\nURL: {a['url']}\n{text}")
    return "\n\n".join(blocks)


def parse_date(date_str: str) -> datetime:
    return datetime.strptime(str(date_str)[:8], "%Y%m%d")


def generate_one(client: OpenAI, cluster: dict) -> dict:
    arts = cluster["articles"][:5]  # cap at 5
    prompt = PROMPT_TEMPLATE.format(n=len(arts), articles_block=format_articles(arts))

    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You generate forecasting questions from news articles. Respond with valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content
        obj = json.loads(raw)
    except Exception as e:
        return {"cluster_id": cluster["cluster_id"], "error": str(e)}

    if obj.get("skip"):
        return {"cluster_id": cluster["cluster_id"], "skipped": True, "reason": obj.get("quality_flags") or []}

    resolution_date = parse_date(cluster["seed_date"])
    start_date = resolution_date - timedelta(days=FORECAST_WINDOW_DAYS)

    return {
        "cluster_id": cluster["cluster_id"],
        "question_title": obj.get("question_title"),
        "background": obj.get("background"),
        "resolution_criteria": obj.get("resolution_criteria"),
        "answer_type": obj.get("answer_type"),
        "resolution_date": resolution_date.strftime("%Y-%m-%d"),
        "question_start_date": start_date.strftime("%Y-%m-%d"),
        "ground_truth_answer": obj.get("ground_truth_answer"),
        "sources_agree": obj.get("sources_agree", False),
        "quality_flags": obj.get("quality_flags") or [],
        "seed_urls": [a["url"] for a in arts],
        "seed_dates": [a["date"] for a in arts],
        "cluster_size": cluster["size"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="/mnt/data2/q-gen/data/phase2_clusters.jsonl")
    parser.add_argument("--output", default="/mnt/data2/q-gen/data/phase3_questions.jsonl")
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    OUT = Path(args.output)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    log.info("Loading clusters from %s", args.input)
    clusters = [json.loads(line) for line in open(args.input)]
    if args.limit:
        clusters = clusters[:args.limit]
    log.info("  %d clusters", len(clusters))

    client = OpenAI()

    t0 = time.time()
    n_ok = n_skip = n_err = 0
    with open(OUT, "w") as fout:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [ex.submit(generate_one, client, c) for c in clusters]
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                fout.write(json.dumps(r) + "\n")
                if r.get("error"):
                    n_err += 1
                elif r.get("skipped"):
                    n_skip += 1
                else:
                    n_ok += 1
                if i % 100 == 0:
                    dt = time.time() - t0
                    log.info(
                        "  %d/%d (%.1f/s) — ok=%d skip=%d err=%d",
                        i, len(clusters), i / dt, n_ok, n_skip, n_err,
                    )

    dt = time.time() - t0
    log.info("Done in %.0f min. ok=%d skip=%d err=%d", dt / 60, n_ok, n_skip, n_err)


if __name__ == "__main__":
    main()
