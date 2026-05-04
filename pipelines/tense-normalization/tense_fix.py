"""
Tense normalization pass: rephrase any past-tense question titles into forward-looking
tense, as if asked on question_start_date. Keep all facts identical.

Input:  /mnt/data2/q-gen/data/phase5_curated.jsonl  (1000 curated)
Output: /mnt/data2/q-gen/data/phase5_curated_tense_fixed.jsonl

Uses GPT-4o-mini via sync concurrent calls (~$5, ~10 min).
"""
import argparse
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

MODEL = "gpt-4o-mini"

PROMPT = """A forecasting question has been written in ambiguous or past tense. Your job: rephrase its title (and background if needed) so it clearly reads as a FORWARD-LOOKING FORECAST asked on {question_start_date}, before the event actually occurred.

Rules:
- Keep all concrete facts, names, dates, numbers exactly the same
- Shift verb tense from past/present to future where needed ("were proposed" → "will be proposed")
- Do NOT change the actual factual question — only its grammatical framing
- If the question is already in proper future tense, just echo back unchanged
- Background can stay mostly the same, but trim any language that reveals the outcome

Original:
  Title: {title}
  Background: {background}

Respond with ONLY a JSON object:
{{"title": "...", "background": "...", "changed": true|false}}"""


def fix_one(client: OpenAI, row: dict) -> dict:
    title = row.get("question_title", "")
    # Extract background from prompt content
    prompt_content = row["prompt"][0]["content"]
    m_bg = re.search(r"Question Background:\s*(.+?)(?:\n\nResolution|\nResolution Criteria|\n\nExpected)", prompt_content, re.DOTALL)
    background = (m_bg.group(1).strip() if m_bg else "")[:1500]

    if not title:
        return row

    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You rephrase forecasting question prompts. Respond with valid JSON only."},
                {"role": "user", "content": PROMPT.format(
                    question_start_date=row.get("question_start_date", "unknown"),
                    title=title,
                    background=background,
                )},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=1024,
        )
        obj = json.loads(resp.choices[0].message.content)
    except Exception as e:
        log.error("fix failed for idx %d: %s", row.get("task_index"), e)
        return row

    if obj.get("changed"):
        new_title = obj.get("title") or title
        new_bg = obj.get("background") or background
        # Patch the prompt content: replace title line and background line
        new_content = prompt_content
        new_content = re.sub(r"Question Title:[^\n]*", f"Question Title: {new_title}", new_content, count=1)
        new_content = re.sub(
            r"Question Background:.+?(?=\n\nResolution|\nResolution Criteria|\n\nExpected)",
            f"Question Background: {new_bg}",
            new_content,
            count=1,
            flags=re.DOTALL,
        )
        row = dict(row)
        row["question_title"] = new_title
        row["prompt"] = [{"role": "user", "content": new_content}]
        row["_tense_fixed"] = True
    else:
        row = dict(row)
        row["_tense_fixed"] = False
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="/mnt/data2/q-gen/data/phase5_curated.jsonl")
    parser.add_argument("--output", default="/mnt/data2/q-gen/data/phase5_curated_tense_fixed.jsonl")
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    rows = [json.loads(l) for l in open(args.input)]
    if args.limit:
        rows = rows[:args.limit]
    log.info("Loaded %d rows", len(rows))

    client = OpenAI()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    n_changed = 0
    results = [None] * len(rows)
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        fut2idx = {ex.submit(fix_one, client, r): i for i, r in enumerate(rows)}
        done = 0
        for fut in as_completed(fut2idx):
            i = fut2idx[fut]
            r = fut.result()
            results[i] = r
            if r.get("_tense_fixed"):
                n_changed += 1
            done += 1
            if done % 50 == 0:
                log.info("  %d/%d (%.1f/s, changed=%d)", done, len(rows), done/(time.time()-t0), n_changed)

    with open(args.output, "w") as f:
        for r in results:
            if r is not None:
                f.write(json.dumps(r) + "\n")
    log.info("Done in %.0f min. Changed %d/%d (%.1f%%)", (time.time()-t0)/60, n_changed, len(rows), 100*n_changed/len(rows))


if __name__ == "__main__":
    main()
