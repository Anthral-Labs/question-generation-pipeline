"""
Phase 1: pol/geo + event filter on GDELT cleaned articles.

Random-samples N articles from /data/cleaned/*_articles.json, calls GPT-4o-mini
concurrently, returns topic (POLITICS/GEOPOLITICS/OTHER) + is_event (YES/NO) per article.

Runs sync with thread pool (simpler than batch API at this scale — ~100K articles).
Expected cost: ~$2 at GPT-4o-mini rates. Expected wall-clock: ~2-3 hrs at CONCURRENCY=20.

Output: /mnt/data2/q-gen/data/phase1_classified.jsonl
Each line: {url, date, topic, is_event, text_prefix}

Run:
    python3 qgen_phase1_filter.py --sample 100000
    python3 qgen_phase1_filter.py --sample 1000 --concurrency 10  # smoke test
"""
import argparse
import glob
import json
import logging
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

CLEANED_DIR = Path("/data/cleaned")
OUT_PATH = Path("/mnt/data2/q-gen/data/phase1_classified.jsonl")
MODEL = "gpt-4o-mini"
MAX_CHARS = 800  # first 800 chars usually suffices for topic + event-ness

PROMPT = """Classify this news article on two dimensions.

TOPIC — pick one:
  POLITICS      = domestic politics, elections, legislation, government actions, party affairs, political scandals
  GEOPOLITICS   = international relations, foreign policy, wars, sanctions, diplomacy, military conflicts, trade disputes
  OTHER         = sports, finance, tech, entertainment, science, crime, local news, celebrity, etc.

IS_EVENT — pick one:
  YES  = describes a specific factual occurrence that happened on an identifiable date (someone did X, an announcement was made, a vote passed, a summit occurred, a deal was signed, an attack happened)
  NO   = opinion, analysis, commentary, feature, explainer, forecast, listicle, general background

Article URL: {url}
First {n_chars} chars: {text}

Respond with exactly this format (no other text):
TOPIC=<POLITICS|GEOPOLITICS|OTHER> IS_EVENT=<YES|NO>"""

PARSE_RE = re.compile(
    r"TOPIC\s*=\s*(POLITICS|GEOPOLITICS|OTHER)\s+IS_EVENT\s*=\s*(YES|NO)",
    re.IGNORECASE,
)


def sample_articles(n: int, min_chars: int = 400) -> list[dict]:
    """Sample n articles uniformly across the 243 daily files. Filter by min text length."""
    files = sorted(glob.glob(str(CLEANED_DIR / "*_articles.json")))
    log.info("Found %d daily files", len(files))
    per_file = max(1, n // len(files)) + 10

    samples = []
    for f in files:
        with open(f) as fh:
            day = json.load(fh)
        day = [a for a in day if len(a.get("text") or "") >= min_chars]
        if not day:
            continue
        pick = random.sample(day, min(per_file, len(day)))
        samples.extend(pick)
        if len(samples) >= n * 1.3:
            break
    random.shuffle(samples)
    log.info("Sampled %d articles", min(n, len(samples)))
    return samples[:n]


def classify_one(article: dict, client: OpenAI) -> dict:
    text = (article.get("text") or "")[:MAX_CHARS]
    url = article.get("url", "")
    date = article.get("date", "")
    prompt = PROMPT.format(url=url, n_chars=MAX_CHARS, text=text)

    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=16,
            temperature=0.0,
        )
        out = resp.choices[0].message.content.strip()
    except Exception as e:
        return {"url": url, "date": date, "topic": "ERROR", "is_event": "ERROR", "error": str(e)}

    m = PARSE_RE.search(out)
    if not m:
        return {"url": url, "date": date, "topic": "PARSE_FAIL", "is_event": "PARSE_FAIL", "raw": out}

    return {
        "url": url,
        "date": date,
        "topic": m.group(1).upper(),
        "is_event": m.group(2).upper(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=100_000)
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--min-chars", type=int, default=400)
    parser.add_argument("--output", default=str(OUT_PATH))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    OUT = Path(args.output)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    log.info("Sampling %d articles...", args.sample)
    articles = sample_articles(args.sample, min_chars=args.min_chars)
    log.info("  got %d", len(articles))

    client = OpenAI()

    t0 = time.time()
    done = 0
    counts = {"POLITICS": 0, "GEOPOLITICS": 0, "OTHER": 0, "PARSE_FAIL": 0, "ERROR": 0}
    event_counts = {"YES": 0, "NO": 0}

    with open(OUT, "w") as fout:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [ex.submit(classify_one, a, client) for a in articles]
            for fut in as_completed(futs):
                r = fut.result()
                fout.write(json.dumps(r) + "\n")
                done += 1
                counts[r.get("topic", "ERROR")] = counts.get(r.get("topic", "ERROR"), 0) + 1
                if r.get("is_event") in ("YES", "NO"):
                    event_counts[r["is_event"]] += 1
                if done % 500 == 0:
                    dt = time.time() - t0
                    rate = done / dt
                    eta = (len(articles) - done) / rate
                    pg = counts["POLITICS"] + counts["GEOPOLITICS"]
                    pg_pct = 100 * pg / done
                    log.info(
                        "  %d/%d (%.1f/s, ETA %.0fm) — pol/geo %d (%.1f%%), events %d",
                        done, len(articles), rate, eta/60, pg, pg_pct, event_counts["YES"],
                    )

    dt = time.time() - t0
    log.info("Done in %.0f min. Counts: %s, events YES=%d NO=%d",
             dt/60, counts, event_counts["YES"], event_counts["NO"])

    # Quick summary of pol/geo EVENT candidates
    polgeo_events = sum(
        1 for line in open(OUT)
        if (r := json.loads(line)).get("topic") in ("POLITICS", "GEOPOLITICS")
        and r.get("is_event") == "YES"
    )
    log.info("Pol/geo EVENT articles in output: %d", polgeo_events)


if __name__ == "__main__":
    main()
