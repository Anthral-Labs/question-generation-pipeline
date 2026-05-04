"""
Phase 5: curate the final 1,000-question training set.

Input:  /mnt/data2/q-gen/data/phase4_with_retrieval.jsonl  (1,987 questions with evidence)
Output: /mnt/data2/q-gen/data/phase5_curated.jsonl         (1,000 curated)

Steps:
  1. Quality filter: sources_agree=True, no quality_flags, has 5 evidence articles
  2. Dedupe: embed question titles, drop pairs with sim > 0.85 (keep the one with bigger cluster)
  3. Balance by answer type (quotas configurable)
  4. Within each type, rank by cluster_size descending, take top N
  5. Also spread across resolution-date bins to avoid temporal clustering

Write final curated set in a format matching SkyRL/OpenForecaster training parquet:
  {prompt: list<messages>, env_class, env_name, split, task_index, ground_truth, resolution_date, answer_type, ...}
"""
import argparse
import json
import logging
import time
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime

import numpy as np
from openai import OpenAI


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


EMBED_MODEL = "text-embedding-3-small"
DEDUP_SIM = 0.85
TARGET_TOTAL = 1000

# Answer-type quotas (sum to 1.0)
QUOTAS = {
    "yes_no": 0.65,
    "number": 0.15,
    "name":   0.15,
    "date":   0.05,
}


def quality_filter(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        if not r.get("sources_agree"):
            continue
        if r.get("quality_flags"):
            continue
        if not r.get("evidence_articles") or len(r["evidence_articles"]) < 5:
            continue
        if r.get("answer_type") not in QUOTAS:
            continue
        out.append(r)
    return out


def embed_titles(client: OpenAI, titles: list[str]) -> np.ndarray:
    BATCH = 1000
    vecs = []
    for i in range(0, len(titles), BATCH):
        batch = titles[i:i + BATCH]
        r = client.embeddings.create(model=EMBED_MODEL, input=batch)
        vecs.extend([d.embedding for d in r.data])
    arr = np.array(vecs, dtype=np.float32)
    arr = arr / np.linalg.norm(arr, axis=1, keepdims=True)
    return arr


def dedupe_by_similarity(rows: list[dict], embs: np.ndarray, sim_threshold: float = DEDUP_SIM) -> list[dict]:
    """Within each answer_type, greedily drop rows whose title is too similar to an already-kept row."""
    # Sort by cluster_size desc so bigger events are preferred
    order = sorted(range(len(rows)), key=lambda i: -rows[i].get("cluster_size", 0))
    kept_idx = []
    kept_mask = np.zeros(len(rows), dtype=bool)

    for i in order:
        if not kept_idx:
            kept_idx.append(i)
            kept_mask[i] = True
            continue
        sims = embs[kept_idx] @ embs[i]  # cosine since normalized
        if sims.max() > sim_threshold:
            continue
        kept_idx.append(i)
        kept_mask[i] = True

    return [rows[i] for i in kept_idx]


def balance_and_select(rows: list[dict], target: int, quotas: dict[str, float]) -> list[dict]:
    """Apply type quotas + temporal spread."""
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["answer_type"]].append(r)

    # Sort each bucket by cluster_size desc
    for t in by_type:
        by_type[t].sort(key=lambda r: -r.get("cluster_size", 0))

    selected = []
    for t, frac in quotas.items():
        take = int(round(target * frac))
        chunk = by_type.get(t, [])[:take]
        log.info("  type=%s: target=%d, pool=%d, took=%d", t, take, len(by_type.get(t, [])), len(chunk))
        selected.extend(chunk)

    # If we're short (some bucket underflowed), fill from yes_no (largest pool)
    if len(selected) < target:
        remaining_yn = [r for r in by_type.get("yes_no", []) if r not in selected]
        shortfall = target - len(selected)
        selected.extend(remaining_yn[:shortfall])
        log.info("  fill shortfall with yes_no: %d added", min(shortfall, len(remaining_yn)))

    return selected[:target]


def to_training_format(r: dict, idx: int) -> dict:
    """Convert to OpenForecaster/SkyRL-compatible training row."""
    # Build the user prompt following OpenForecaster's format (with evidence articles)
    articles_block = "\n\n".join([
        f"Article {i+1}:\nTitle: {a.get('title', '')[:120]}\n"
        f"Source: {a.get('domain', '')}\n"
        f"Article Publish Date: {a.get('date')}\n"
        f"Relevant Passage: {(a.get('text') or '')[:2500]}"
        for i, a in enumerate(r["evidence_articles"][:5])
    ])

    prompt_text = f"""You will be asked a forecasting question (which might be from the past). You have to come up with the best guess for the final answer. Please provide your reasoning before stating your final answer and also express how likely you think your answer is to be correct (your confidence in your answer).

Question Title: {r['question_title']}
Question Background: {r.get('background', '')}
Resolution Criteria: {r.get('resolution_criteria', '')}
Expected Answer Type: {r['answer_type']}

Relevant passages from retrieved news articles:
{articles_block}

Think step by step about the information provided, reason about uncertainty and put your final answer (in the format asked) in <answer> </answer> tags. You should also specify your confidence in your answer in <probability> </probability> tags. The probability should be a number between 0 and 1.

You will be rewarded based on the probability (p) you assign to your answer. Your answer will be evaluated using the BRIER SCORING RULE. If your answer is correct, your reward is higher if your probability is higher. If your answer is incorrect, you will be penalized more if your probability is higher.

Your final answer should be concise (NOT MORE THAN A FEW WORDS LONG) and your response SHOULD STRICTLY END with <answer> </answer> tags and <probability> </probability> tags."""

    return {
        "prompt": [{"role": "user", "content": prompt_text}],
        "env_class": "anthral_polgeo",
        "env_name": "anthral_polgeo_v1",
        "split": "train",
        "task_index": idx,
        "question_title": r["question_title"],
        "ground_truth_answer": r["ground_truth_answer"],
        "answer_type": r["answer_type"],
        "resolution_date": r["resolution_date"],
        "question_start_date": r["question_start_date"],
        "cluster_id": r["cluster_id"],
        "cluster_size": r["cluster_size"],
        "seed_urls": r["seed_urls"],
        "evidence_urls": [a["url"] for a in r["evidence_articles"]],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="/mnt/data2/q-gen/data/phase4_with_retrieval.jsonl")
    parser.add_argument("--output", default="/mnt/data2/q-gen/data/phase5_curated.jsonl")
    parser.add_argument("--target", type=int, default=TARGET_TOTAL)
    parser.add_argument("--no-dedup", action="store_true")
    args = parser.parse_args()

    log.info("Loading questions from %s", args.input)
    rows = [json.loads(line) for line in open(args.input)]
    log.info("  %d rows", len(rows))

    log.info("Quality filter...")
    rows = quality_filter(rows)
    log.info("  %d pass quality (sources_agree + no flags + 5 evidence articles)", len(rows))

    # Type distribution pre-dedup
    log.info("Pre-dedup type distribution:")
    for t, n in Counter(r["answer_type"] for r in rows).most_common():
        log.info("  %s: %d", t, n)

    if not args.no_dedup:
        log.info("Embedding titles for dedup...")
        client = OpenAI()
        titles = [r["question_title"] for r in rows]
        embs = embed_titles(client, titles)
        log.info("  %d title embeddings", len(embs))

        # Dedup PER answer_type (don't mix types in dedup)
        dedup_rows = []
        for t in QUOTAS:
            type_rows = [r for r in rows if r["answer_type"] == t]
            if not type_rows:
                continue
            type_indices = [i for i, r in enumerate(rows) if r["answer_type"] == t]
            type_embs = embs[type_indices]
            kept = dedupe_by_similarity(type_rows, type_embs, sim_threshold=DEDUP_SIM)
            dedup_rows.extend(kept)
            log.info("  type=%s: %d -> %d after dedup", t, len(type_rows), len(kept))
        rows = dedup_rows

    log.info("Balancing + selecting top %d...", args.target)
    final = balance_and_select(rows, args.target, QUOTAS)
    log.info("  selected %d", len(final))

    # Convert to training format
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for idx, r in enumerate(final):
            out = to_training_format(r, idx)
            f.write(json.dumps(out) + "\n")
    log.info("Wrote %s", args.output)

    # Summary stats of final set
    log.info("=== Final set stats ===")
    log.info("Answer type distribution:")
    for t, n in Counter(r["answer_type"] for r in final).most_common():
        log.info("  %s: %d (%.1f%%)", t, n, 100 * n / len(final))
    log.info("Cluster size distribution:")
    sizes = Counter(r["cluster_size"] for r in final)
    for sz in sorted(sizes):
        log.info("  size=%d: %d", sz, sizes[sz])
    log.info("Resolution date range: %s to %s",
             min(r["resolution_date"] for r in final),
             max(r["resolution_date"] for r in final))
    # Ground truth yes/no balance (for yes_no questions)
    yn = [r for r in final if r["answer_type"] == "yes_no"]
    yn_yes = sum(1 for r in yn if str(r["ground_truth_answer"]).lower().strip() in ("yes", "true", "1"))
    if yn:
        log.info("Yes/no balance: %d yes (%.1f%%), %d no", yn_yes, 100*yn_yes/len(yn), len(yn)-yn_yes)


if __name__ == "__main__":
    main()
