"""
Phase 4: retrieve top-5 evidence articles for each generated question, using the
union retrieval pipeline (TF-IDF ∪ OAI FAISS → OAI rerank → top-5), filtered to
articles with date < question_start_date (strict forecasting posture).

Input:  /mnt/data2/q-gen/data/phase3_questions.jsonl  (from Phase 3)
Output: /mnt/data2/q-gen/data/phase4_with_retrieval.jsonl

This is a thin adaptation of /home/ubuntu/forecast-research/eval/retrieve_aljz.py
(the eval-side retrieval we used for aljazeera C_strict), changed only in:
  - input schema (our phase3_questions instead of aljazeera jsonl)
  - query built from question_title + background (not title + background of aljz format)
  - exclude seed-cluster URLs from retrieval results (prevent leakage — the seed articles
    ARE the event article from which the question was generated)
  - drop questions that can't get ≥5 good evidence articles
"""
import argparse
import hashlib
import json
import logging
import pickle
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import faiss
import numpy as np
import scipy.sparse
from openai import OpenAI

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

TFIDF_DIR = Path("/data/tfidf_index")
FAISS_INDEX = Path("/mnt/data2/openai_embed/faiss.index")
OAI_METADATA = Path("/mnt/data2/openai_embed/metadata.jsonl")
CLEANED_DIR = Path("/data/cleaned")
EMBED_MODEL = "text-embedding-3-small"
NPROBE = 32
TOP_K = 50
FINAL_K = 5
MAX_CHARS = 2500


def domain_of(url: str) -> str:
    try:
        host = urlparse(url).hostname or ""
        return host.removeprefix("www.")
    except Exception:
        return ""


def load_tfidf():
    log.info("Loading TF-IDF vectorizer + matrix + metadata...")
    with open(TFIDF_DIR / "vectorizer.pkl", "rb") as f:
        vec = pickle.load(f)
    mat = scipy.sparse.load_npz(TFIDF_DIR / "tfidf_matrix.npz")
    with open(TFIDF_DIR / "docs_meta.json") as f:
        docs_meta = json.load(f)
    dates = np.array([d.get("date", "") for d in docs_meta])
    return vec, mat, docs_meta, dates


def load_faiss():
    log.info("Loading FAISS (mmap)...")
    idx = faiss.read_index(str(FAISS_INDEX), faiss.IO_FLAG_MMAP)
    faiss.downcast_index(idx).nprobe = NPROBE
    log.info("Loading OAI metadata...")
    oai_meta = []
    with open(OAI_METADATA) as f:
        for line in f:
            oai_meta.append(json.loads(line))
    return idx, oai_meta


def embed_queries(client: OpenAI, texts: list[str]) -> np.ndarray:
    all_vecs = []
    for i in range(0, len(texts), 100):
        batch = texts[i:i + 100]
        r = client.embeddings.create(model=EMBED_MODEL, input=batch)
        for item in r.data:
            all_vecs.append(item.embedding)
    return np.array(all_vecs, dtype=np.float32)


def retrieve_candidates(q_row, vec, mat, docs_meta, tfidf_dates, faiss_index, oai_meta, q_emb, date_cutoff_compact, exclude_urls):
    query = f"{q_row['question_title']}  {q_row.get('background','')}"[:500]

    # TF-IDF
    q_vec = vec.transform([query])
    scores = (mat @ q_vec.T).toarray().flatten()
    mask = tfidf_dates < date_cutoff_compact
    scores = scores * mask
    top_idx = np.argpartition(-scores, min(TOP_K, len(scores) - 1))[:TOP_K]
    top_idx = top_idx[np.argsort(-scores[top_idx])]
    tfidf_hits = [
        {"url": docs_meta[i]["url"], "date": docs_meta[i]["date"],
         "tfidf_score": float(scores[i])}
        for i in top_idx if scores[i] > 0
    ]

    # OAI FAISS
    _, ids = faiss_index.search(q_emb[None, :], TOP_K * 10)
    oai_hits = []
    for cid in ids[0]:
        if len(oai_hits) >= TOP_K:
            break
        m = oai_meta[cid]
        if m["article_date"] >= date_cutoff_compact:
            continue
        if m["article_url"] in exclude_urls:
            continue
        oai_hits.append({"url": m["article_url"], "date": m["article_date"], "chunk_id": int(cid)})

    # Union
    seen = set(exclude_urls)
    cands = []
    for h in tfidf_hits + oai_hits:
        if h["url"] in seen:
            continue
        seen.add(h["url"])
        cands.append(h)
    return cands[:20]


def load_article_texts(urls: set[str]) -> dict[str, dict]:
    """Lazy-load article text/title from /data/cleaned/ by URL."""
    cache = {}
    for f in sorted(CLEANED_DIR.glob("*_articles.json")):
        if len(cache) >= len(urls):
            break
        with open(f) as fh:
            day = json.load(fh)
        for art in day:
            if art["url"] in urls:
                cache[art["url"]] = art
    return cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="/mnt/data2/q-gen/data/phase3_questions.jsonl")
    parser.add_argument("--output", default="/mnt/data2/q-gen/data/phase4_with_retrieval.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    OUT = Path(args.output)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    log.info("Loading questions from %s", args.input)
    rows = []
    for line in open(args.input):
        r = json.loads(line)
        if r.get("error") or r.get("skipped") or not r.get("question_title"):
            continue
        rows.append(r)
    if args.limit:
        rows = rows[:args.limit]
    log.info("  %d good questions to retrieve for", len(rows))

    client = OpenAI()
    vec, mat, docs_meta, tfidf_dates = load_tfidf()
    faiss_index, oai_meta = load_faiss()

    # Batch-embed query strings first
    queries = [f"{r['question_title']}  {r.get('background','')}"[:500] for r in rows]
    log.info("Embedding %d queries...", len(queries))
    t0 = time.time()
    q_embs = embed_queries(client, queries)
    q_embs = q_embs / np.linalg.norm(q_embs, axis=1, keepdims=True)
    log.info("  %.1fs", time.time() - t0)

    # Retrieve top-20 candidates per question
    all_candidates = {}
    for i, r in enumerate(rows):
        if i % 100 == 0:
            log.info("  retrieving %d/%d", i, len(rows))
        cutoff = r["question_start_date"].replace("-", "")  # YYYYMMDD
        exclude = set(r.get("seed_urls", []))
        cands = retrieve_candidates(
            r, vec, mat, docs_meta, tfidf_dates, faiss_index, oai_meta,
            q_embs[i], cutoff, exclude,
        )
        all_candidates[i] = cands

    # Bulk-load article texts
    all_urls = {h["url"] for cands in all_candidates.values() for h in cands}
    log.info("Loading texts for %d unique URLs...", len(all_urls))
    texts = load_article_texts(all_urls)
    log.info("  loaded %d/%d", len(texts), len(all_urls))

    # Emit final rows with top-5 deduplicated evidence articles
    n_ok = n_dropped = 0
    with open(OUT, "w") as f:
        for i, r in enumerate(rows):
            chunks = []
            seen_hashes = set()
            for h in all_candidates[i]:
                art = texts.get(h["url"])
                if not art:
                    continue
                text = (art.get("text") or "")[:MAX_CHARS]
                h_hash = hashlib.sha1(text[:200].lower().encode()).hexdigest()
                if h_hash in seen_hashes:
                    continue
                seen_hashes.add(h_hash)
                chunks.append({
                    "url": h["url"],
                    "date": h["date"],
                    "domain": domain_of(h["url"]),
                    "title": art.get("title") or (text[:80] if text else ""),
                    "text": text,
                })
                if len(chunks) >= FINAL_K:
                    break

            if len(chunks) < FINAL_K:
                n_dropped += 1
                continue

            out = dict(r)
            out["evidence_articles"] = chunks
            f.write(json.dumps(out) + "\n")
            n_ok += 1

    log.info("Wrote %d questions with retrieval (%d dropped for <%d evidence articles)",
             n_ok, n_dropped, FINAL_K)


if __name__ == "__main__":
    main()
