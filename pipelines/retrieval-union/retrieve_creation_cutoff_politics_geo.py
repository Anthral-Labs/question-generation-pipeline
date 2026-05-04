"""
Re-retrieve for the 72 Politics/Geo questions using question creation_date
as the article cutoff (matching Karkar/Lossfunk, Halawi, OpenForesighter).

Critical change vs previous retrieval:
  - OLD: article_date < (resolution_date - 30 days)
  - OLD-FIX-1: article_date < resolution_date            (no buffer)
  - NEW (this script): article_date < created_at        (matches the literature)

The old cutoffs allowed articles from after the question was created, which
is a leakage risk: a forecaster making the prediction at creation time
couldn't have read those future articles.

Also: NO Gate 2 (LLM leakage filter). Drop it entirely.

Inputs:
  /data/eval/eval_test_politics_geo.jsonl              — 72 questions
  /data/eval/eval_test_politics_geo_created_at.json   — {qid: ISO timestamp}
  /mnt/data2/faiss.index                                — existing FAISS
  /mnt/data2/metadata.jsonl                             — fixed metadata

Output:
  /data/eval/eval_test_politics_geo_creation_cutoff.jsonl
"""

import json
import logging
from pathlib import Path
from datetime import datetime

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

INDEX_DIR = Path("/mnt/data2")
ARTICLES_DIR = Path("/data/cleaned")
INPUT_PATH = Path("/data/eval/eval_test_politics_geo.jsonl")
CREATED_AT_PATH = Path("/data/eval/eval_test_politics_geo_created_at.json")
OUTPUT_PATH = Path("/data/eval/eval_test_politics_geo_creation_cutoff.jsonl")

TOP_K = 20
MAX_CHUNKS = 5
MAX_CHUNK_CHARS = 5000
NPROBE = 32


def load_faiss_index():
    import faiss
    logger.info("Loading FAISS from %s", INDEX_DIR / "faiss.index")
    index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
    faiss.downcast_index(index).nprobe = NPROBE
    logger.info("Index loaded: %d vectors, nprobe=%d", index.ntotal, NPROBE)
    metadata = []
    with open(INDEX_DIR / "metadata.jsonl") as f:
        for line in f:
            if line.strip():
                metadata.append(json.loads(line))
    logger.info("Metadata: %d entries", len(metadata))
    return index, metadata


def load_article_text_for_days(days_needed: set) -> dict:
    """Load article text only for the specific days we need (memory-efficient)."""
    logger.info("Loading article texts for %d days", len(days_needed))
    text_lookup = {}
    for day in days_needed:
        f = ARTICLES_DIR / f"{day}_articles.json"
        if not f.exists():
            continue
        with open(f) as fp:
            articles = json.load(fp)
        for art in articles:
            url = art.get("url", "")
            text = art.get("text", "")
            if url and text:
                text_lookup[(day, url)] = text
    logger.info("Loaded %d articles for %d days", len(text_lookup), len(days_needed))
    return text_lookup


def load_embedding_model():
    from sentence_transformers import SentenceTransformer
    import torch
    logger.info("Loading Qwen3-Embedding-0.6B...")
    return SentenceTransformer(
        "Qwen/Qwen3-Embedding-0.6B",
        model_kwargs={"torch_dtype": torch.float16, "attn_implementation": "sdpa"},
        tokenizer_kwargs={"padding_side": "left"},
    )


def parse_iso_to_date(iso_str: str) -> datetime | None:
    """Parse ISO 8601 like '2025-11-13T22:40:14.443308Z' to datetime."""
    if not iso_str:
        return None
    s = iso_str.rstrip("Z").split(".")[0]
    try:
        return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        try:
            return datetime.strptime(s[:10], "%Y-%m-%d")
        except ValueError:
            return None


def passes_creation_cutoff(article_date: str, creation_dt: datetime) -> bool:
    """Article date (YYYYMMDD) must be strictly before question creation date."""
    if not article_date or not creation_dt:
        return False
    try:
        art_dt = datetime.strptime(article_date.replace("-", "")[:8], "%Y%m%d")
        # strictly before (article must be on a day before creation)
        return art_dt.date() < creation_dt.date()
    except (ValueError, TypeError):
        return False


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    index, metadata = load_faiss_index()
    model = load_embedding_model()
    # text_lookup loaded later, only for days we actually need

    records = []
    with open(INPUT_PATH) as f:
        for line in f:
            records.append(json.loads(line))
    logger.info("Loaded %d politics/geo questions", len(records))

    created_at = json.load(open(CREATED_AT_PATH))
    # Parse all creation dates upfront
    creation_dates = {}
    n_missing = 0
    for r in records:
        qid = str(r.get("question_id", ""))
        ct_iso = created_at.get(qid)
        creation_dates[qid] = parse_iso_to_date(ct_iso)
        if not creation_dates[qid]:
            n_missing += 1
    if n_missing:
        logger.warning("Missing creation_date for %d questions", n_missing)

    titles = [r.get("title", "") for r in records]
    logger.info("Embedding %d titles...", len(titles))
    query_emb = model.encode(
        titles, batch_size=64, show_progress_bar=False, normalize_embeddings=True
    ).astype(np.float32)

    logger.info("FAISS search top-%d", TOP_K)
    distances, indices = index.search(query_emb, TOP_K)

    # Pass 1: collect which days we need to load
    days_needed = set()
    per_question_hits = []  # list of {url: (dist, meta)} per question
    for i, rec in enumerate(records):
        qid = str(rec.get("question_id", ""))
        creation_dt = creation_dates.get(qid)
        seen = {}
        for rank in range(TOP_K):
            chunk_idx = int(indices[i][rank])
            dist = float(distances[i][rank])
            if chunk_idx < 0 or chunk_idx >= len(metadata):
                continue
            meta = metadata[chunk_idx]
            url = meta.get("article_url", "")
            if url not in seen or dist < seen[url][0]:
                seen[url] = (dist, meta)
        # Filter by creation cutoff and collect days
        for url, (dist, meta) in seen.items():
            article_date = meta.get("article_date", "")
            if passes_creation_cutoff(article_date, creation_dt):
                days_needed.add(article_date)
        per_question_hits.append(seen)
    logger.info("Need texts from %d unique days", len(days_needed))

    # Load texts only for those days (memory-efficient)
    text_lookup = load_article_text_for_days(days_needed)

    # Pass 2: build candidates with texts
    out_records = []
    n_with_ctx = 0
    for i, rec in enumerate(records):
        qid = str(rec.get("question_id", ""))
        creation_dt = creation_dates.get(qid)
        seen = per_question_hits[i]

        candidates = []
        for url, (dist, meta) in seen.items():
            article_date = meta.get("article_date", "")
            if not passes_creation_cutoff(article_date, creation_dt):
                continue
            text = text_lookup.get((article_date, url), "")
            if not text:
                continue
            cos = 1 - dist ** 2 / 2 if dist <= 1.4 else 0.0
            candidates.append({
                "chunk_id": meta.get("chunk_id"),
                "url": url,
                "date": article_date,
                "text": text[:MAX_CHUNK_CHARS],
                "score": round(cos, 4),
            })

        # Sort by similarity (high cosine first)
        candidates.sort(key=lambda x: -x["score"])
        chunks = candidates[:MAX_CHUNKS]
        if chunks:
            n_with_ctx += 1

        out_records.append({
            "question_id": rec.get("question_id"),
            "question_idx": rec.get("question_idx"),
            "title": rec.get("title"),
            "description": rec.get("description", ""),
            "category": rec.get("category"),
            "source": rec.get("source", ""),
            "resolution_date": rec.get("resolution_date"),
            "created_at": creation_dt.isoformat() if creation_dt else None,
            "outcomes": rec.get("outcomes"),
            "resolution": rec.get("resolution"),
            "known_answer": rec.get("known_answer"),
            "market_price": None,
            "volume": rec.get("volume"),
            "chunks": chunks,
            "num_chunks": len(chunks),
        })

    with open(OUTPUT_PATH, "w") as f:
        for r in out_records:
            f.write(json.dumps(r) + "\n")

    logger.info("Saved %d records to %s", len(out_records), OUTPUT_PATH)
    logger.info("With context: %d / %d (%.1f%%)",
                n_with_ctx, len(out_records),
                100 * n_with_ctx / max(len(out_records), 1))


if __name__ == "__main__":
    main()
