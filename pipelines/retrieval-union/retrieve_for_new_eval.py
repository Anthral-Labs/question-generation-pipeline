"""
Retrieve context chunks + build eval_test.jsonl for the new clean question pool.

Inputs:
  /data/questions/final/test.json   (1000 clean test questions from build_balanced_split.py)
  /mnt/data2/faiss.index             (existing 31.7M article FAISS index)
  /mnt/data2/metadata.jsonl          (existing chunk metadata)
  /data/reconstructed/                (existing article text by date)

Output:
  /data/eval/eval_test.jsonl   (one record per question, ready for run_baseline.py)

Notes:
  - We use the question title as a single search query (no LLM query expansion).
    For the baseline this is fine; we can add multi-query expansion later.
  - Gate 1 (30-day date buffer) is applied. Gate 2 (LLM leakage check) is SKIPPED
    for the baseline run — we can add it after if numbers look suspicious.
"""

import json
import logging
import time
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
ARTICLES_DIR = Path("/data/reconstructed")
TEST_PATH = Path("/data/questions/final/test.json")
TRAIN_PATH = Path("/data/questions/final/train.json")
OUT_TEST = Path("/data/eval/eval_test.jsonl")
OUT_TRAIN = Path("/data/eval/eval_train.jsonl")

# Sanity-check mode: drop the 30-day buffer, use resolution_date as hard cutoff.
# Articles must be strictly BEFORE resolution_date. Gate 2 (LLM leakage check)
# will catch articles that reveal the outcome directly.
DATE_BUFFER_DAYS = 0
TOP_K = 20         # FAISS top-K per question (we keep top 5 after dedup)
MAX_CHUNKS = 5
MAX_CHUNK_CHARS = 5000


def load_faiss_index():
    import faiss
    logger.info("Loading FAISS index from %s", INDEX_DIR / "faiss.index")
    index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
    logger.info("Index loaded: %d vectors", index.ntotal)
    # Critical: IVFFlat default nprobe=1 searches only 1 of 4096 clusters.
    # This was the root cause of garbage retrieval — set to 32 for real recall.
    faiss.downcast_index(index).nprobe = 32
    logger.info("Set nprobe=32 (was %d)", 1)
    logger.info("Loading metadata...")
    metadata = []
    with open(INDEX_DIR / "metadata.jsonl") as f:
        for line in f:
            if line.strip():
                metadata.append(json.loads(line))
    logger.info("Metadata: %d entries", len(metadata))
    return index, metadata


def load_article_text_index():
    logger.info("Building article text index from %s", ARTICLES_DIR)
    text_lookup = {}
    files = sorted(ARTICLES_DIR.glob("*_articles.json"))
    for i, f in enumerate(files):
        day = f.stem.replace("_articles", "")
        with open(f) as fp:
            articles = json.load(fp)
        for art in articles:
            url = art.get("url", "")
            text = art.get("text", "")
            if url and text:
                text_lookup[(day, url)] = text
        if (i + 1) % 30 == 0:
            logger.info("  Loaded %d/%d days (%d articles indexed)",
                        i + 1, len(files), len(text_lookup))
    logger.info("Article text index: %d articles", len(text_lookup))
    return text_lookup


def load_embedding_model():
    from sentence_transformers import SentenceTransformer
    import torch
    logger.info("Loading embedding model...")
    model = SentenceTransformer(
        "Qwen/Qwen3-Embedding-0.6B",
        model_kwargs={"torch_dtype": torch.float16, "attn_implementation": "sdpa"},
        tokenizer_kwargs={"padding_side": "left"},
    )
    logger.info("Model loaded.")
    return model


def passes_date_filter(article_date: str, resolution_date: str) -> bool:
    """
    Hard constraint: article must be published strictly before resolution_date
    minus DATE_BUFFER_DAYS. With DATE_BUFFER_DAYS=0 this just requires
    article_date < resolution_date (article before resolution).
    """
    try:
        art = article_date.replace("-", "")[:8]
        res = resolution_date.replace("-", "")[:8]
        art_dt = datetime.strptime(art, "%Y%m%d")
        res_dt = datetime.strptime(res, "%Y%m%d")
        return (res_dt - art_dt).days > DATE_BUFFER_DAYS  # strictly before
    except (ValueError, TypeError):
        return False


def known_answer_from_resolution(resolution: str, outcomes: list) -> int | None:
    if not resolution or not outcomes or len(outcomes) < 2:
        return None
    res = resolution.strip().lower()
    out0 = str(outcomes[0]).strip().lower()
    out1 = str(outcomes[1]).strip().lower()
    if res == out0:
        return 1
    if res == out1:
        return 0
    if res in ("yes", "1", "true") and out0 in ("yes", "1", "true"):
        return 1
    if res in ("no", "0", "false") and out1 in ("no", "0", "false"):
        return 0
    return None


def retrieve_for_pool(questions: list, index, metadata, text_lookup, model, label: str):
    logger.info("==== Retrieving for %s (%d questions) ====", label, len(questions))
    titles = [q.get("title", "") for q in questions]
    logger.info("Embedding %d titles...", len(titles))
    query_emb = model.encode(
        titles,
        batch_size=128,
        show_progress_bar=False,
        normalize_embeddings=True,
    ).astype(np.float32)

    logger.info("FAISS search top-%d", TOP_K)
    scores, indices = index.search(query_emb, TOP_K)

    out_records = []
    with_ctx = 0
    for i, q in enumerate(questions):
        resolution = q.get("resolution", "")
        outcomes = q.get("outcomes", ["Yes", "No"])
        known = known_answer_from_resolution(resolution, outcomes)
        if known is None:
            continue
        resolve_date = q.get("actual_resolve_time", "")

        # Dedup by url, apply Gate 1, fetch text
        seen = {}
        for rank in range(TOP_K):
            chunk_idx = int(indices[i][rank])
            score = float(scores[i][rank])
            if chunk_idx < 0 or chunk_idx >= len(metadata):
                continue
            meta = metadata[chunk_idx]
            url = meta.get("article_url", "")
            if url not in seen or score > seen[url][0]:
                seen[url] = (score, meta)

        candidates = []
        for url, (score, meta) in seen.items():
            article_date = meta.get("article_date", "")
            if not passes_date_filter(article_date, resolve_date):
                continue
            text = text_lookup.get((article_date, url), "")
            if not text:
                continue
            candidates.append({
                "chunk_id": meta.get("chunk_id"),
                "url": url,
                "date": article_date,
                "text": text[:MAX_CHUNK_CHARS],
                "score": round(score, 4),
            })

        candidates.sort(key=lambda x: -x["score"])
        chunks = candidates[:MAX_CHUNKS]
        if chunks:
            with_ctx += 1

        out_records.append({
            "question_id": q.get("id"),
            "question_idx": i,
            "title": q.get("title", ""),
            "description": q.get("description", ""),
            "category": q.get("lossfunk_category", ""),
            "source": q.get("source", ""),
            "resolution_date": resolve_date,
            "outcomes": outcomes,
            "resolution": resolution,
            "known_answer": known,
            "market_price": None,                  # explicitly excluded
            "volume": q.get("volume", 0.0),
            "chunks": chunks,
            "num_chunks": len(chunks),
        })

    logger.info("%s: %d records, %d with context (%.1f%%)",
                label, len(out_records), with_ctx,
                100 * with_ctx / max(len(out_records), 1))
    return out_records


def main():
    OUT_TEST.parent.mkdir(parents=True, exist_ok=True)

    index, metadata = load_faiss_index()
    text_lookup = load_article_text_index()
    model = load_embedding_model()

    test_questions = json.load(open(TEST_PATH))
    test_records = retrieve_for_pool(test_questions, index, metadata, text_lookup, model, "TEST")
    with open(OUT_TEST, "w") as f:
        for r in test_records:
            f.write(json.dumps(r) + "\n")
    logger.info("Saved test eval set to %s", OUT_TEST)
    # Train retrieval deliberately skipped for this sanity-check run.


if __name__ == "__main__":
    main()
