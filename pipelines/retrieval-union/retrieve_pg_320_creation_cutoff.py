"""
Creation-cutoff retrieval for the 320 Politics+Geopolitics questions from
eval_set_binary.json. No Gate 2, no relevance filter, no domain blocklist —
just FAISS top-K + `article_date < created_time`.

Memory-efficient: load article texts only for the days we actually need.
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
INPUT_JSONL = Path("/data/eval/eval_pg_320.jsonl")
OUTPUT_JSONL = Path("/data/eval/eval_pg_320_creation_cutoff.jsonl")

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
    if not article_date or not creation_dt:
        return False
    try:
        art_dt = datetime.strptime(article_date.replace("-", "")[:8], "%Y%m%d")
        return art_dt.date() < creation_dt.date()
    except (ValueError, TypeError):
        return False


def main():
    OUTPUT_JSONL.parent.mkdir(parents=True, exist_ok=True)

    index, metadata = load_faiss_index()
    model = load_embedding_model()

    records = []
    with open(INPUT_JSONL) as f:
        for line in f:
            records.append(json.loads(line))
    logger.info("Loaded %d records", len(records))

    # Parse creation dates
    creation_dates = [parse_iso_to_date(r.get("created_at", "")) for r in records]
    n_missing = sum(1 for d in creation_dates if d is None)
    if n_missing:
        logger.warning("%d records have no parseable created_at", n_missing)

    titles = [r.get("title", "") for r in records]
    logger.info("Embedding %d titles...", len(titles))
    query_emb = model.encode(
        titles, batch_size=64, show_progress_bar=False, normalize_embeddings=True
    ).astype(np.float32)

    logger.info("FAISS search top-%d", TOP_K)
    distances, indices = index.search(query_emb, TOP_K)

    # Pass 1: collect days we need
    days_needed = set()
    per_question_hits = []
    for i, rec in enumerate(records):
        creation_dt = creation_dates[i]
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
        for url, (dist, meta) in seen.items():
            article_date = meta.get("article_date", "")
            if passes_creation_cutoff(article_date, creation_dt):
                days_needed.add(article_date)
        per_question_hits.append(seen)
    logger.info("Need texts from %d unique days", len(days_needed))

    text_lookup = load_article_text_for_days(days_needed)

    # Pass 2: assemble with texts
    out_records = []
    n_with_ctx = 0
    for i, rec in enumerate(records):
        creation_dt = creation_dates[i]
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

        candidates.sort(key=lambda x: -x["score"])
        chunks = candidates[:MAX_CHUNKS]
        if chunks:
            n_with_ctx += 1

        new_rec = dict(rec)
        new_rec["chunks"] = chunks
        new_rec["num_chunks"] = len(chunks)
        out_records.append(new_rec)

    with open(OUTPUT_JSONL, "w") as f:
        for r in out_records:
            f.write(json.dumps(r) + "\n")

    logger.info("Saved %d records to %s", len(out_records), OUTPUT_JSONL)
    logger.info("With context: %d / %d (%.1f%%)",
                n_with_ctx, len(out_records),
                100 * n_with_ctx / max(len(out_records), 1))


if __name__ == "__main__":
    main()
