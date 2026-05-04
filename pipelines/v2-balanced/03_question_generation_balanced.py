"""
Phase 3 v2: generate questions from clusters with explicit 50/50 yes_no vs free-form target.

Strategy: pre-assign each cluster (round-robin, seeded random) to either:
  - "yes_no"    — LLM asked to produce a binary question
  - "free_form" — LLM asked to produce a name/number/date question

If the cluster doesn't naturally support the assigned type, LLM returns skip=true.

Input:  /mnt/data2/q-gen/data/phase2_clusters.jsonl
Output: /mnt/data2/q-gen/data/phase3_questions_v2.jsonl
"""
import argparse
import json
import logging
import random
import time
from datetime import datetime, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

MODEL = "gpt-4o"
MAX_TEXT_CHARS = 1800
FORECAST_WINDOW_DAYS = 14

PROMPT_BASE = """You will be given {n} news articles, all describing the same real-world event. Your task is to generate a high-quality forecasting question that could have been asked BEFORE the event occurred.

A good forecasting question:
- Has a single clear factual answer that all articles corroborate
- Is phrased in FORWARD-LOOKING tense as if asked on {question_start_date} (BEFORE the event actually occurred). Use "will", "by {resolution_date}", etc. NEVER past tense like "was", "were", "did".
- Would have been genuinely uncertain at that time
- Has a resolution that can be unambiguously verified

REQUIRED ANSWER TYPE FOR THIS CLUSTER: {required_type}

{type_instructions}

Return your response as a JSON object with these fields:

{{
  "question_title": "one-sentence question, FUTURE TENSE, asked as if on {question_start_date}",
  "background": "2-3 sentence factual context that a forecaster would have known before the event (no spoilers about the outcome)",
  "resolution_criteria": "precise rules for how this question resolves, including which source would be authoritative",
  "answer_type": "yes_no" | "name" | "number" | "date",
  "ground_truth_answer": "the concrete resolved answer as a short string",
  "sources_agree": true | false,
  "quality_flags": ["string", ...],
  "skip": true | false
}}

Set "skip": true if:
- The cluster does not naturally support the REQUIRED ANSWER TYPE (e.g., you're asked to produce a name question but the cluster has no named entity as outcome)
- The articles don't describe a single bounded event
- The articles disagree on the outcome
- The event is trivial or not forecast-worthy

If skip=true, other fields can be null.

Do NOT reveal the outcome in question_title or background.

Here are the {n} articles:

{articles_block}

Respond with ONLY the JSON object. No preamble."""

TYPE_INSTRUCTIONS = {
    "yes_no": (
        "Generate a YES/NO question. "
        "Format: 'Will [specific event] happen/occur/be decided by [resolution_date]?' "
        "Ground truth must be exactly 'yes' or 'no' (lowercase)."
    ),
    "free_form": (
        "Generate a FREE-FORM question. Pick the most natural answer type from the event: "
        "(a) NAME — who/what was appointed/elected/named/announced? (answer = a person/org/company name) "
        "(b) NUMBER — how many? what percentage? what count? (answer = a number) "
        "(c) DATE — when did X happen? (answer = YYYY-MM-DD) "
        "Do NOT generate a yes/no question. "
        "Pick the answer type that fits the event best."
    ),
}


def format_articles(arts: list[dict]) -> str:
    blocks = []
    for i, a in enumerate(arts, 1):
        text = (a.get("text_prefix") or "")[:MAX_TEXT_CHARS]
        blocks.append(f"=== Article {i} ({a['date']}) ===\nURL: {a['url']}\n{text}")
    return "\n\n".join(blocks)


def parse_date(date_str: str) -> datetime:
    return datetime.strptime(str(date_str)[:8], "%Y%m%d")


def generate_one(client: OpenAI, cluster: dict, required_type: str) -> dict:
    arts = cluster["articles"][:5]
    resolution_date = parse_date(cluster["seed_date"])
    start_date = resolution_date - timedelta(days=FORECAST_WINDOW_DAYS)

    prompt = PROMPT_BASE.format(
        n=len(arts),
        articles_block=format_articles(arts),
        required_type=required_type,
        type_instructions=TYPE_INSTRUCTIONS[required_type],
        question_start_date=start_date.strftime("%Y-%m-%d"),
        resolution_date=resolution_date.strftime("%Y-%m-%d"),
    )

    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You generate forecasting questions. Respond with valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        obj = json.loads(resp.choices[0].message.content)
    except Exception as e:
        return {"cluster_id": cluster["cluster_id"], "error": str(e), "required_type": required_type}

    if obj.get("skip"):
        return {"cluster_id": cluster["cluster_id"], "skipped": True, "reason": obj.get("quality_flags") or [], "required_type": required_type}

    # Validate: if required_type=yes_no, answer_type must be yes_no. If required_type=free_form, must NOT be yes_no.
    answer_type = obj.get("answer_type") or ""
    if required_type == "yes_no" and answer_type != "yes_no":
        return {"cluster_id": cluster["cluster_id"], "skipped": True, "reason": ["type_mismatch_yesno"], "required_type": required_type}
    if required_type == "free_form" and answer_type == "yes_no":
        return {"cluster_id": cluster["cluster_id"], "skipped": True, "reason": ["type_mismatch_freeform"], "required_type": required_type}

    return {
        "cluster_id": cluster["cluster_id"],
        "question_title": obj.get("question_title"),
        "background": obj.get("background"),
        "resolution_criteria": obj.get("resolution_criteria"),
        "answer_type": answer_type,
        "resolution_date": resolution_date.strftime("%Y-%m-%d"),
        "question_start_date": start_date.strftime("%Y-%m-%d"),
        "ground_truth_answer": obj.get("ground_truth_answer"),
        "sources_agree": obj.get("sources_agree", False),
        "quality_flags": obj.get("quality_flags") or [],
        "seed_urls": [a["url"] for a in arts],
        "seed_dates": [a["date"] for a in arts],
        "cluster_size": cluster["size"],
        "required_type": required_type,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="/mnt/data2/q-gen/data/phase2_clusters.jsonl")
    parser.add_argument("--output", default="/mnt/data2/q-gen/data/phase3_questions_v2.jsonl")
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    clusters = [json.loads(l) for l in open(args.input)]
    if args.limit:
        clusters = clusters[:args.limit]

    # Pre-assign each cluster to yes_no or free_form (round-robin then shuffle)
    assignments = (["yes_no"] * (len(clusters) // 2)) + (["free_form"] * (len(clusters) - len(clusters) // 2))
    random.shuffle(assignments)
    log.info("Loaded %d clusters, assigned %d yes_no and %d free_form", len(clusters), assignments.count("yes_no"), assignments.count("free_form"))

    client = OpenAI()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    n_ok = n_skip = n_err = 0
    n_yn = n_ff = 0
    with open(args.output, "w") as fout:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [ex.submit(generate_one, client, c, assignments[i]) for i, c in enumerate(clusters)]
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                fout.write(json.dumps(r) + "\n")
                if r.get("error"):
                    n_err += 1
                elif r.get("skipped"):
                    n_skip += 1
                else:
                    n_ok += 1
                    if r["answer_type"] == "yes_no":
                        n_yn += 1
                    else:
                        n_ff += 1
                if i % 100 == 0:
                    dt = time.time() - t0
                    log.info("  %d/%d (%.1f/s) — ok=%d (yn=%d ff=%d) skip=%d err=%d",
                             i, len(clusters), i/dt, n_ok, n_yn, n_ff, n_skip, n_err)

    log.info("Done in %.0f min. ok=%d (yn=%d ff=%d) skip=%d err=%d", (time.time()-t0)/60, n_ok, n_yn, n_ff, n_skip, n_err)


if __name__ == "__main__":
    main()
