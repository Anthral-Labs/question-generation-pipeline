"""
Phase 2: cluster pol/geo event articles into event clusters.

Input:  /mnt/data2/q-gen/data/phase1_classified.jsonl  (from Phase 1)
Output: /mnt/data2/q-gen/data/phase2_clusters.jsonl

For each pol/geo event article:
  1. Load its text from /data/cleaned/{date}_articles.json
  2. Batch-embed with text-embedding-3-small
  3. Find k nearest neighbors via in-memory FAISS flat-IP
  4. Filter to neighbors with date within ±7 days and sim > threshold
  5. Build clusters (seed + top-4 neighbors); drop clusters < 3 articles
  6. Dedupe URL across clusters

Each output line:
  {
    "cluster_id": int,
    "seed_url": str,
    "seed_date": str,
    "articles": [
      {"url", "date", "text_prefix" (first 2000 chars), "sim"}
      ...
    ]
  }
"""
import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from openai import OpenAI

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

CLEANED_DIR = Path("/data/cleaned")
EMBED_MODEL = "text-embedding-3-small"
EMBED_BATCH = 1000   # OAI supports up to 2048 per call
EMBED_CHARS = 1500   # first 1500 chars of each article
SIM_THRESHOLD = 0.55  # cosine sim for neighbor to be considered same event
MAX_NEIGHBORS_PER_CLUSTER = 4
WINDOW_DAYS = 7
MIN_CLUSTER_SIZE = 3


def parse_date(s: str) -> datetime:
    return datetime.strptime(str(s)[:8], "%Y%m%d")


def load_phase1(path: Path) -> list[dict]:
    rows = []
    for line in open(path):
        r = json.loads(line)
        if r.get("topic") in ("POLITICS", "GEOPOLITICS") and r.get("is_event") == "YES":
            rows.append(r)
    return rows


def load_texts_for_urls(records: list[dict]) -> dict[str, str]:
    """Load article text for each URL from /data/cleaned/{date}_articles.json."""
    by_date = defaultdict(set)
    for r in records:
        by_date[str(r["date"])[:8]].add(r["url"])

    texts = {}
    for date, urls in sorted(by_date.items()):
        f = CLEANED_DIR / f"{date}_articles.json"
        if not f.exists():
            continue
        with open(f) as fh:
            day = json.load(fh)
        for art in day:
            if art["url"] in urls:
                texts[art["url"]] = (art.get("text") or "")
    return texts


def embed_batch(client: OpenAI, texts: list[str]) -> np.ndarray:
    """Embed a batch of texts, returning (N, 1536) normalized vectors."""
    # Truncate each to EMBED_CHARS
    clipped = [t[:EMBED_CHARS] if t else " " for t in texts]
    resp = client.embeddings.create(model=EMBED_MODEL, input=clipped)
    vecs = np.array([d.embedding for d in resp.data], dtype=np.float32)
    # Normalize for cosine-sim via dot product
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return vecs / norms


def build_index(embeddings: np.ndarray):
    """Build a simple flat-IP matrix for brute-force top-k search (for 25K × 1536, trivial memory)."""
    return embeddings


def find_neighbors(query_vec, all_vecs, all_dates, query_date, k=20, window_days=WINDOW_DAYS):
    """Find top-k candidates, filter by date window, return (indices, sims)."""
    sims = all_vecs @ query_vec  # dot product = cosine (since both normalized)
    # Filter by date window
    qd = parse_date(query_date)
    mask = np.array([
        abs((parse_date(d) - qd).days) <= window_days
        for d in all_dates
    ])
    masked_sims = np.where(mask, sims, -1.0)
    top_idx = np.argpartition(-masked_sims, min(k + 1, len(masked_sims) - 1))[:k + 1]
    top_idx = top_idx[np.argsort(-masked_sims[top_idx])]
    return top_idx, masked_sims[top_idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="/mnt/data2/q-gen/data/phase1_classified.jsonl")
    parser.add_argument("--output", default="/mnt/data2/q-gen/data/phase2_clusters.jsonl")
    parser.add_argument("--sim-threshold", type=float, default=SIM_THRESHOLD)
    parser.add_argument("--max-articles", type=int, default=None, help="limit for debugging")
    args = parser.parse_args()

    OUT = Path(args.output)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    log.info("Loading Phase 1 pol/geo events from %s", args.input)
    records = load_phase1(Path(args.input))
    if args.max_articles:
        records = records[:args.max_articles]
    log.info("  %d pol/geo event articles", len(records))

    log.info("Loading article texts from /data/cleaned/")
    texts = load_texts_for_urls(records)
    records = [r for r in records if r["url"] in texts and len(texts[r["url"]]) >= 400]
    log.info("  %d articles with text ≥400 chars", len(records))

    client = OpenAI()

    log.info("Embedding %d articles in batches of %d...", len(records), EMBED_BATCH)
    all_vecs = np.zeros((len(records), 1536), dtype=np.float32)
    t0 = time.time()
    for i in range(0, len(records), EMBED_BATCH):
        batch = records[i:i + EMBED_BATCH]
        batch_texts = [texts[r["url"]] for r in batch]
        try:
            vecs = embed_batch(client, batch_texts)
            all_vecs[i:i + len(batch)] = vecs
        except Exception as e:
            log.error("Batch %d failed: %s. Retrying one-by-one.", i, e)
            for j, r in enumerate(batch):
                try:
                    vecs = embed_batch(client, [texts[r["url"]]])
                    all_vecs[i + j] = vecs[0]
                except Exception as e2:
                    log.error("  skip %s: %s", r["url"], e2)
        if (i // EMBED_BATCH) % 5 == 0:
            log.info("  %d/%d (%.0fs elapsed)", i + len(batch), len(records), time.time() - t0)
    log.info("Embedding done in %.0fs", time.time() - t0)

    log.info("Building clusters (brute-force top-k via matmul)...")
    all_dates = [r["date"] for r in records]
    used = set()  # URLs already assigned to a cluster

    clusters = []
    for i, seed in enumerate(records):
        if seed["url"] in used:
            continue
        idxs, sims = find_neighbors(
            all_vecs[i], all_vecs, all_dates, seed["date"],
            k=MAX_NEIGHBORS_PER_CLUSTER + 3,  # oversample then filter
        )
        # Take the seed + up to MAX_NEIGHBORS_PER_CLUSTER others above threshold, not already used
        cluster_items = [(i, 1.0)]  # seed
        for idx, sim in zip(idxs, sims):
            if idx == i:
                continue
            if sim < args.sim_threshold:
                break
            if records[idx]["url"] in used:
                continue
            cluster_items.append((int(idx), float(sim)))
            if len(cluster_items) >= 1 + MAX_NEIGHBORS_PER_CLUSTER:
                break
        if len(cluster_items) < MIN_CLUSTER_SIZE:
            continue
        # Mark all used
        for idx, _ in cluster_items:
            used.add(records[idx]["url"])

        articles_out = []
        for idx, sim in cluster_items:
            r = records[idx]
            articles_out.append({
                "url": r["url"],
                "date": r["date"],
                "text_prefix": texts[r["url"]][:2000],
                "sim": round(sim, 4),
            })
        clusters.append({
            "cluster_id": len(clusters),
            "seed_url": seed["url"],
            "seed_date": seed["date"],
            "size": len(articles_out),
            "articles": articles_out,
        })
        if len(clusters) % 500 == 0:
            log.info("  %d clusters built (used %d/%d articles)", len(clusters), len(used), len(records))

    log.info("Built %d clusters covering %d/%d articles", len(clusters), len(used), len(records))

    with open(OUT, "w") as f:
        for c in clusters:
            f.write(json.dumps(c) + "\n")
    log.info("Wrote %s", OUT)

    # Cluster size distribution
    from collections import Counter
    sizes = Counter(c["size"] for c in clusters)
    for sz, n in sorted(sizes.items()):
        log.info("  size=%d: %d clusters", sz, n)


if __name__ == "__main__":
    main()
