"""ReAct-style forecasting question generator over the frozen GDELT corpus.

Adapted from "Automating Forecasting Question Generation and Resolution for AI
Evaluation" (FutureSearch et al., arxiv 2601.22444). Their generator uses live
web search; we replace that with our frozen GDELT FAISS+TF-IDF index. Same
ReAct pattern: an LLM agent searches the corpus, reads articles, drafts +
refines a forecasting question, and submits it.

Tools the agent has:
  - search_gdelt(query, date_min, date_max, k=5)
        Search the corpus, returns top-k article references with snippets.
        date_min/date_max filter article publication date (YYYY-MM-DD).
  - fetch_article(id)
        Fetch up to 3000 chars of full text for a previously-seen article.
  - submit_question(question_obj)
        Final output. Ends the agent loop.

Output schema (matches the existing Phase 5 curated format):
  {
    "qid": str (synthetic, set by caller),
    "question_title": str,
    "background": str (1-2 sentence event context),
    "resolution_criteria": str (precise, dual-bounded temporal framing),
    "answer_type": "yes_no" | "name" | "number" | "date" | "free_form",
    "ground_truth_answer": str | None,  # if agent could derive from corpus
    "question_start_date": str (YYYY-MM-DD, the cutoff for forecasting),
    "resolution_date": str (YYYY-MM-DD, when the question resolves),
    "seed_urls": list[str],
    "seed_dates": list[str],
    "sources_agree": bool (agent's self-assessment),
    "quality_flags": list[str] (if anything off),
    "agent_notes": str (free-form trail of what the agent considered),
    "num_turns": int,
  }

Usage:
  python agent_gen_react.py \
      --seed-topic "South Asian elections" \
      --seed-date-min 2025-08-01 --seed-date-max 2025-09-15 \
      --output one_question.jsonl \
      --model gpt-5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import pickle
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import faiss
import numpy as np
import scipy.sparse
from openai import OpenAI


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


# -------------------------------------------------------------------
# Config
# -------------------------------------------------------------------
TFIDF_DIR = Path("/data/tfidf_index")
FAISS_INDEX = Path("/mnt/data2/openai_embed/faiss.index")
OAI_METADATA = Path("/mnt/data2/openai_embed/metadata.jsonl")
CLEANED_DIR = Path("/data/cleaned")
EMBED_MODEL = "text-embedding-3-small"
NPROBE = 32

MAX_TURNS = 18
MAX_ARTICLE_CHARS = 3000
MAX_SNIPPET_CHARS = 250


# -------------------------------------------------------------------
# Tool schemas (OpenAI function calling)
# -------------------------------------------------------------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_gdelt",
            "description": (
                "Search the frozen GDELT news corpus (Aug 2025 - Apr 2026). "
                "Returns top-k article references with date, source, and a "
                "250-char snippet. Each result has an ARTICLE# id usable in "
                "fetch_article. Filter results by article publication date "
                "via date_min and date_max."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Focused search query, 3-10 words.",
                    },
                    "date_min": {
                        "type": "string",
                        "description": "Earliest article date to include, YYYY-MM-DD inclusive.",
                    },
                    "date_max": {
                        "type": "string",
                        "description": "Latest article date to include, YYYY-MM-DD exclusive.",
                    },
                    "k": {
                        "type": "integer",
                        "description": "Number of results (default 5, max 10).",
                        "default": 5,
                    },
                },
                "required": ["query", "date_min", "date_max"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_article",
            "description": (
                "Fetch up to 3000 characters of full body text for an "
                "ARTICLE# id from a previous search."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "integer",
                        "description": "ARTICLE# id from a prior search_gdelt call.",
                    },
                },
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_question",
            "description": (
                "Submit the final forecasting question. Ends the session. "
                "Provide all required fields with care; this is the artifact "
                "that downstream training and evaluation will use."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question_title": {
                        "type": "string",
                        "description": (
                            "The question itself, phrased as a yes/no or "
                            "what/who/when/which form. Use dual-bounded temporal "
                            "framing: 'between [start] and [end]'."
                        ),
                    },
                    "background": {
                        "type": "string",
                        "description": (
                            "1-2 sentences setting up the event context. State "
                            "facts a forecaster would reasonably know AT THE "
                            "QUESTION_START_DATE — do not include details from "
                            "after the question was 'asked'."
                        ),
                    },
                    "resolution_criteria": {
                        "type": "string",
                        "description": (
                            "Precise rules for resolution. State explicitly what "
                            "counts as YES vs NO (or what answer format is required). "
                            "Reference an authoritative source class for resolution "
                            "(e.g., major wire reports, official agency statements)."
                        ),
                    },
                    "answer_type": {
                        "type": "string",
                        "enum": ["yes_no", "name", "number", "date", "free_form"],
                    },
                    "ground_truth_answer": {
                        "type": "string",
                        "description": (
                            "The actual resolution, IF you found unambiguous evidence "
                            "in the corpus (typically articles dated AFTER the "
                            "question's resolution_date). For yes_no use 'yes' or 'no'. "
                            "For others use the literal answer string. Set to 'unknown' "
                            "if you cannot confidently determine from the corpus."
                        ),
                    },
                    "question_start_date": {
                        "type": "string",
                        "description": "YYYY-MM-DD. The cutoff date — only news before this date is available to forecasters.",
                    },
                    "resolution_date": {
                        "type": "string",
                        "description": "YYYY-MM-DD. The date by which the question must be resolved.",
                    },
                    "seed_urls": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "URLs of the articles you read to write this question.",
                    },
                    "seed_dates": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Publication dates (YYYYMMDD or YYYY-MM-DD) of the seed articles.",
                    },
                    "sources_agree": {
                        "type": "boolean",
                        "description": (
                            "Set to true if the seed articles all point to a "
                            "consistent picture of the event. False if they disagree."
                        ),
                    },
                    "quality_flags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Any concerns about this question. Example flags: "
                            "'subjective', 'ambiguous_resolution', 'time_horizon_too_short', "
                            "'ground_truth_unknown_in_corpus', 'requires_specialized_knowledge'."
                        ),
                    },
                    "agent_notes": {
                        "type": "string",
                        "description": "Brief commentary on why this is a good forecasting question.",
                    },
                },
                "required": [
                    "question_title",
                    "background",
                    "resolution_criteria",
                    "answer_type",
                    "ground_truth_answer",
                    "question_start_date",
                    "resolution_date",
                    "seed_urls",
                    "seed_dates",
                    "sources_agree",
                    "quality_flags",
                ],
            },
        },
    },
]


SYSTEM_PROMPT = """You are an automated forecasting question generator. Your job is to read recent news from a frozen news corpus (GDELT, Aug 2025 - Apr 2026) and write ONE forecasting question about the outcome of an event you find.

A great forecasting question:
- Asks about a future event whose answer is NOT trivially knowable from the seed articles alone (i.e., the seed articles describe events leading up to it, but not the resolution).
- Has a clear, unambiguous resolution criterion. A reader should be able to look at news on the resolution date and say "yes/no" or give the exact answer with no judgment call.
- Uses dual-bounded temporal framing: "between [start_date] and [end_date]" — never just "by [end_date]".
- Has answer_type matching the question's natural form (yes_no for binary, name/number/date for short-form, free_form only as last resort).
- Has a question_start_date that's the seed event date (or just after the seed article was published — that's when a forecaster would have started thinking about it).
- Has a resolution_date 2-12 weeks after question_start_date (long enough to be uncertain, short enough to verify).

YOUR PROCESS:

1. SEARCH for news in your seed topic and date window. Read snippets to find a forecast-worthy event.
2. If a snippet looks like a strong seed, FETCH the full article to confirm.
3. SEARCH FORWARD (date_min = your candidate resolution_date, date_max = ~30 days later) to see what actually happened. The corpus may or may not have post-resolution coverage. If it does, you can set ground_truth_answer confidently.
4. If you can't find post-resolution evidence in the corpus, set ground_truth_answer = "unknown" and add quality_flag "ground_truth_unknown_in_corpus".
5. SUBMIT the question via submit_question.

IMPORTANT RULES:
- One question per session. Pick the best forecast-worthy event you find; don't try to write multiple questions.
- The question must be ANSWERABLE FROM POST-EVENT NEWS REPORTING. Don't ask about private decisions, internal company strategy, or things that wouldn't be reported.
- Avoid questions where the seed article already states the resolution (e.g., the event already happened by seed date). Question must be about something genuinely uncertain at question_start_date.
- Don't generate sports-prediction or stock-price-prediction questions; those are domains outside our retrieval substrate's strength.

BUDGET DISCIPLINE — VERY IMPORTANT:
- You have AT MOST 18 tool calls. Don't waste them.
- Spend turns 1-4 finding a candidate topic + reading 1-2 seed articles.
- Spend turns 5-8 confirming the event details and searching for resolution evidence in the post-resolution_date window.
- Spend turns 9-12 refining your understanding (more searches if needed).
- Submit by turn 13-14. The system will FORCE submit_question on the final turn — better to submit cleanly than to be cut off.
- A submitted question with imperfect ground_truth (set to 'unknown' if needed, with quality_flag 'ground_truth_unknown_in_corpus') is FAR better than running out of turns with no question at all.

Available tool calls:
  search_gdelt(query, date_min, date_max, k)
  fetch_article(id)
  submit_question(...)"""


# -------------------------------------------------------------------
# Retrieval infrastructure (lifted from agent_blf_xml_eval.py)
# -------------------------------------------------------------------
@dataclass
class RetrievalCtx:
    vec: Any
    mat: Any
    docs_meta: list
    tfidf_dates: np.ndarray
    faiss_index: Any
    oai_meta: list
    oai_client: OpenAI


def load_retrieval_ctx(oai_client: OpenAI) -> RetrievalCtx:
    log.info("Loading TF-IDF + FAISS indexes...")
    with open(TFIDF_DIR / "vectorizer.pkl", "rb") as f:
        vec = pickle.load(f)
    mat = scipy.sparse.load_npz(TFIDF_DIR / "tfidf_matrix.npz")
    with open(TFIDF_DIR / "docs_meta.json") as f:
        docs_meta = json.load(f)
    tfidf_dates = np.array([d.get("date", "") for d in docs_meta])
    faiss_idx = faiss.read_index(str(FAISS_INDEX), faiss.IO_FLAG_MMAP)
    faiss.downcast_index(faiss_idx).nprobe = NPROBE
    oai_meta = []
    with open(OAI_METADATA) as f:
        for line in f:
            oai_meta.append(json.loads(line))
    log.info("  loaded.")
    return RetrievalCtx(vec, mat, docs_meta, tfidf_dates, faiss_idx, oai_meta, oai_client)


_url_to_text_cache: dict[str, str] = {}


def _load_day_texts(date_yyyymmdd: str) -> dict[str, str]:
    f = CLEANED_DIR / f"{date_yyyymmdd}_articles.json"
    if not f.exists():
        return {}
    with open(f) as fh:
        day = json.load(fh)
    return {a["url"]: a.get("text") or "" for a in day}


def get_article_text(url: str, date_yyyymmdd: str) -> str:
    if url in _url_to_text_cache:
        return _url_to_text_cache[url]
    day_map = _load_day_texts(date_yyyymmdd)
    for u, t in day_map.items():
        _url_to_text_cache[u] = t
    return _url_to_text_cache.get(url, "")


def _domain_of(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").removeprefix("www.")
    except Exception:
        return ""


def _norm_date(d: str) -> str:
    """Normalize a date to YYYYMMDD compact form."""
    return d.replace("-", "")[:8] if d else ""


def retrieve_in_window(
    ctx: RetrievalCtx,
    query: str,
    date_min: str,
    date_max: str,
    k: int = 5,
) -> list[dict]:
    """Return top-k candidate articles with date in [date_min, date_max)."""
    dmin = _norm_date(date_min)
    dmax = _norm_date(date_max)
    TOP_K_POOL = 60

    # TF-IDF
    q_vec = ctx.vec.transform([query[:500]])
    scores = (ctx.mat @ q_vec.T).toarray().flatten()
    mask = (ctx.tfidf_dates >= dmin) & (ctx.tfidf_dates < dmax)
    scores = scores * mask
    top_idx = np.argpartition(-scores, min(TOP_K_POOL, len(scores) - 1))[:TOP_K_POOL]
    top_idx = top_idx[np.argsort(-scores[top_idx])]
    tfidf_hits = [
        {"url": ctx.docs_meta[i]["url"], "date": ctx.docs_meta[i]["date"], "score": float(scores[i])}
        for i in top_idx if scores[i] > 0
    ][:TOP_K_POOL]

    # OAI embedding
    r = ctx.oai_client.embeddings.create(model=EMBED_MODEL, input=[query[:500]])
    q_emb = np.array(r.data[0].embedding, dtype=np.float32)
    q_emb = q_emb / np.linalg.norm(q_emb)
    _, ids = ctx.faiss_index.search(q_emb[None, :], TOP_K_POOL * 10)
    oai_hits = []
    for cid in ids[0]:
        if len(oai_hits) >= TOP_K_POOL:
            break
        m = ctx.oai_meta[cid]
        ad = m["article_date"]
        if not (dmin <= ad < dmax):
            continue
        oai_hits.append({"url": m["article_url"], "date": ad, "chunk_id": int(cid)})

    seen = set()
    cands = []
    for h in tfidf_hits + oai_hits:
        if h["url"] in seen:
            continue
        seen.add(h["url"])
        cands.append(h)
    return cands[:k * 3]


def build_search_results_block(
    ctx: RetrievalCtx,
    query: str,
    date_min: str,
    date_max: str,
    k: int,
    seen_articles: dict[int, dict],
    next_id_holder: list[int],
) -> str:
    cands = retrieve_in_window(ctx, query, date_min, date_max, k=k)
    seen_hashes = {a["content_hash"] for a in seen_articles.values()}
    out_refs = []

    for c in cands:
        if len(out_refs) >= k:
            break
        text = get_article_text(c["url"], str(c["date"]))
        if not text or len(text) < 200:
            continue
        h = hashlib.sha1(text[:200].lower().encode()).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        aid = next_id_holder[0]
        next_id_holder[0] += 1
        seen_articles[aid] = {
            "id": aid,
            "url": c["url"],
            "date": str(c["date"]),
            "domain": _domain_of(c["url"]),
            "content_hash": h,
            "full_text": text[:MAX_ARTICLE_CHARS],
        }
        snippet = text[:MAX_SNIPPET_CHARS].replace("\n", " ").strip()
        first_line = text.split("\n", 1)[0].strip()
        title = first_line[:100] if first_line else (text[:100] or "(no title)")
        out_refs.append(
            f"ARTICLE#{aid}: \"{title}\" ({c['date']}, {_domain_of(c['url'])})\n  Snippet: {snippet}..."
        )

    if not out_refs:
        return f"(no results for query={query!r} in [{date_min}, {date_max}))"
    return "Search results:\n\n" + "\n\n".join(out_refs)


# -------------------------------------------------------------------
# Agent loop
# -------------------------------------------------------------------
@dataclass
class GenState:
    seed_topic: str
    seed_date_min: str
    seed_date_max: str
    seen_articles: dict[int, dict] = field(default_factory=dict)
    next_id: list[int] = field(default_factory=lambda: [1])
    turns: list[dict] = field(default_factory=list)
    final_question: dict | None = None
    terminated_reason: str = ""


def initial_user_prompt(state: GenState) -> str:
    return (
        f"SEED TOPIC: {state.seed_topic}\n"
        f"SEED DATE WINDOW: [{state.seed_date_min}, {state.seed_date_max})\n\n"
        "Use search_gdelt to find a forecast-worthy event in this topic and date range. "
        "Read the snippets, fetch the most relevant article, then write ONE forecasting "
        "question about its outcome. Try to derive a ground truth by searching forward "
        "for post-resolution coverage in the corpus. End with submit_question."
    )


def run_generator_agent(
    client: OpenAI,
    model: str,
    ctx: RetrievalCtx,
    seed_topic: str,
    seed_date_min: str,
    seed_date_max: str,
    reasoning_effort: str = "medium",
) -> GenState:
    state = GenState(seed_topic, seed_date_min, seed_date_max)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": initial_user_prompt(state)},
    ]

    for turn_i in range(MAX_TURNS):
        # Inject budget pressure into the latest user/tool message context
        turns_left = MAX_TURNS - turn_i
        is_final = (turn_i == MAX_TURNS - 1)
        if turns_left <= 4 and not is_final:
            # Append a system reminder
            messages.append({
                "role": "system",
                "content": (
                    f"REMINDER: {turns_left} tool calls remaining. "
                    "If you have a candidate event, START DRAFTING — call submit_question. "
                    "Set ground_truth_answer='unknown' + quality_flag if you can't confirm from corpus. "
                    "On the final turn the system will FORCE submit_question."
                ),
            })

        try:
            kwargs = dict(
                model=model,
                messages=messages,
                tools=TOOLS,
                tool_choice=(
                    {"type": "function", "function": {"name": "submit_question"}}
                    if is_final else "auto"
                ),
            )
            # gpt-5 supports reasoning_effort via kwarg
            if model.startswith("gpt-5") or model.startswith("o1") or model.startswith("o3"):
                kwargs["reasoning_effort"] = reasoning_effort
            resp = client.chat.completions.create(**kwargs)
        except Exception as e:
            state.terminated_reason = f"model_error: {e}"
            return state

        choice = resp.choices[0]
        msg = choice.message
        tool_calls = msg.tool_calls or []

        if not tool_calls:
            state.terminated_reason = "no_tool_call"
            state.turns.append({
                "turn": turn_i,
                "action": "no_tool_call",
                "content": (msg.content or "")[:500],
            })
            return state

        # Append the assistant message with tool_calls
        messages.append(msg.model_dump(exclude_unset=True))

        for tc in tool_calls:
            fn_name = tc.function.name
            try:
                args = json.loads(tc.function.arguments)
            except Exception:
                args = {}

            turn_entry = {"turn": turn_i, "action": fn_name, "args": args}
            tool_response: str = ""

            if fn_name == "search_gdelt":
                query = args.get("query", "")
                dmin = args.get("date_min", state.seed_date_min)
                dmax = args.get("date_max", state.seed_date_max)
                k = min(max(int(args.get("k") or 5), 1), 10)
                tool_response = build_search_results_block(
                    ctx, query, dmin, dmax, k, state.seen_articles, state.next_id
                )

            elif fn_name == "fetch_article":
                aid = int(args.get("id") or -1)
                art = state.seen_articles.get(aid)
                if not art:
                    tool_response = (
                        f"Error: ARTICLE#{aid} not found. Valid IDs: "
                        f"{sorted(state.seen_articles)[-10:]}"
                    )
                else:
                    tool_response = f"ARTICLE#{aid} full text:\n\n{art['full_text']}"

            elif fn_name == "submit_question":
                state.final_question = args
                state.terminated_reason = "submit"
                turn_entry["tool_response"] = "(submitted)"
                state.turns.append(turn_entry)
                return state

            else:
                tool_response = f"Error: unknown tool {fn_name!r}"

            turn_entry["tool_response"] = tool_response
            state.turns.append(turn_entry)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": tool_response,
            })

    state.terminated_reason = "max_turns"
    return state


# -------------------------------------------------------------------
# Main / batch
# -------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-topic", required=True, help="Topic hint, e.g. 'South Asian elections'")
    ap.add_argument("--seed-date-min", required=True, help="YYYY-MM-DD")
    ap.add_argument("--seed-date-max", required=True, help="YYYY-MM-DD")
    ap.add_argument("--output", required=True, help="JSONL to append the generated question + trace")
    ap.add_argument("--model", default="gpt-5")
    ap.add_argument("--reasoning-effort", default="medium")
    ap.add_argument("--qid-prefix", default="v3-react", help="Prefix for synthetic qid")
    args = ap.parse_args()

    OUT = Path(args.output)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    client = OpenAI()
    ctx = load_retrieval_ctx(client)

    t0 = time.time()
    state = run_generator_agent(
        client, args.model, ctx,
        seed_topic=args.seed_topic,
        seed_date_min=args.seed_date_min,
        seed_date_max=args.seed_date_max,
        reasoning_effort=args.reasoning_effort,
    )

    # Synthesize a qid
    seed_hash = hashlib.sha1(
        f"{args.seed_topic}|{args.seed_date_min}|{args.seed_date_max}|{time.time()}".encode()
    ).hexdigest()[:10]
    qid = f"{args.qid_prefix}-{seed_hash}"

    record = {
        "qid": qid,
        "seed_topic": args.seed_topic,
        "seed_date_window": [args.seed_date_min, args.seed_date_max],
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "terminated_reason": state.terminated_reason,
        "num_turns": len(state.turns),
        "wall_time_s": round(time.time() - t0, 2),
        "question": state.final_question,
        "seen_article_ids": sorted(state.seen_articles),
        "seen_article_urls": {aid: art["url"] for aid, art in state.seen_articles.items()},
        "turns": state.turns,
    }

    with open(OUT, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")

    log.info(
        "qid=%s terminated=%s turns=%d wall=%.1fs question=%s",
        qid,
        state.terminated_reason,
        len(state.turns),
        time.time() - t0,
        (state.final_question or {}).get("question_title", "(none)")[:120],
    )


if __name__ == "__main__":
    main()
