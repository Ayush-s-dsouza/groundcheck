"""
Component 1b: Hard test-set generator.

Generates ~100 adversarial questions in two categories:

  Type 1 (truncation-biased): questions whose answers live past the first 600
    characters of the source article. By construction the answer is in the
    content_text[600:] tail — the snippet the RAG system actually reads is only
    that first 600 chars, so these questions directly stress-test truncation.

  Type 2 (multi-source synthesis): questions that require combining facts from
    2–3 saves that share a tag. No single save's 600-char snippet is sufficient;
    the system must retrieve and synthesise across multiple chunks.

Output: data/testset_hard.json  (data/testset.json is left untouched)
Corpus index format matches testset.json so run.py works unchanged.

Usage:
    uv run python testset_hard.py

Credentials required (in .env):
    SUPABASE_URL, SUPABASE_ANON_KEY, RECALL_REFRESH_TOKEN  — user-id auth
    SUPABASE_SERVICE_KEY                                    — DB read (this file only)
    ANTHROPIC_API_KEY                                       — question generation
"""

import asyncio
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import httpx
from dotenv import load_dotenv

import auth

load_dotenv()

SNIPPET_LEN = 600
MIN_TAIL_LEN = 400          # min chars after snippet to qualify for Type 1
TAIL_WINDOW = 2400          # how much tail text to show the model (chars)
TYPE1_TARGET = 50
TYPE2_TARGET = 50
TYPE2_MIN_GROUP = 2         # min saves per tag to use that tag
MAX_TYPE2_ROUNDS = 12       # how many times to cycle through groups
OUTPUT_PATH = Path("data/testset_hard.json")

SUPABASE_URL = os.environ["SUPABASE_URL"]
SERVICE_KEY = os.environ["SUPABASE_SERVICE_KEY"]


# ── Supabase fetch ─────────────────────────────────────────────────────────────

def _sb_headers() -> dict:
    return {
        "apikey": SERVICE_KEY,
        "Authorization": f"Bearer {SERVICE_KEY}",
        "Content-Type": "application/json",
    }


async def _fetch_all_saves(user_id: str) -> list[dict]:
    rows: list[dict] = []
    page_size = 1000
    offset = 0
    async with httpx.AsyncClient(timeout=30) as client:
        while True:
            url = (
                f"{SUPABASE_URL}/rest/v1/saves"
                f"?select=id,title,content_text,tag,created_at"
                f"&user_id=eq.{user_id}"
                f"&content_type=eq.article"
                f"&content_text=not.is.null"
                f"&order=created_at.desc"
                f"&limit={page_size}&offset={offset}"
            )
            r = await client.get(url, headers=_sb_headers())
            r.raise_for_status()
            batch: list[dict] = r.json()
            if not batch:
                break
            rows.extend(batch)
            if len(batch) < page_size:
                break
            offset += page_size
    return rows


# ── Prompts ────────────────────────────────────────────────────────────────────

_TYPE1_PROMPT = """\
This is the CONTINUATION of an article — everything starting from character 600.
The opening 600 characters are NOT shown to you; treat them as unavailable.

Article title: {title}
Continuation (from character 600 onwards):
---
{tail}
---

Generate exactly 1 specific factual question that:
- Is answerable ONLY from the continuation text above
- Would NOT be answerable from the first 600 characters (which you have not seen)
- Probes a specific claim, number, name, date, or relationship in the continuation
- Is NOT a yes/no question
- Is NOT answerable from general knowledge alone

Return a JSON object with no markdown fences: {{"question": "..."}}"""


_TYPE2_PROMPT = """\
You are generating test questions for a RAG faithfulness evaluator.
Every question must have a checkable factual answer — one where a wrong answer is obviously wrong (wrong name, wrong number, wrong tool, wrong company).

{articles}

Generate exactly 1 question that:
- Combines ONE concrete fact from Article 1 with ONE concrete fact from at least one other article
- Has a specific, verifiable answer: names, numbers, dates, product names, tools, roles, or dollar amounts — NOT opinions or analyses
- CANNOT be fully answered from any single article excerpt above
- Is NOT a yes/no question
- Is NOT a vague comparison ("how might X relate to Y", "what role does X play in Y")

Good example: "What company did [Person A] leave before starting [Company B], and what specific metric did [Person C] cite to justify [decision]?"
Bad example: "How does [concept from Article 1] relate to [approach in Article 2]?"

Return a JSON object with no markdown fences: {{"question": "..."}}"""


# ── Question generators ────────────────────────────────────────────────────────

def _strip_fences(text: str) -> str:
    text = text.strip()
    for fence in ("```json", "```"):
        if text.startswith(fence):
            text = text[len(fence):].strip()
    if text.endswith("```"):
        text = text[:-3].strip()
    return text


async def _gen_type1(client: anthropic.AsyncAnthropic, save: dict) -> str | None:
    full = (save.get("content_text") or "").strip()
    tail = full[SNIPPET_LEN : SNIPPET_LEN + TAIL_WINDOW].strip()
    if not tail:
        return None
    prompt = _TYPE1_PROMPT.format(title=save.get("title", "Untitled"), tail=tail)
    try:
        msg = await client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=128,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = _strip_fences(msg.content[0].text)
        q = json.loads(raw).get("question", "").strip()
        return q or None
    except Exception as e:
        print(f"  WARNING type1 ({save.get('title', '')[:40]!r}): {e}")
        return None


async def _gen_type2(client: anthropic.AsyncAnthropic, saves: list[dict]) -> str | None:
    parts = []
    for i, s in enumerate(saves, 1):
        # Use up to 800 chars per article so each excerpt fits in one prompt
        excerpt = (s.get("content_text") or "")[:800].strip()
        parts.append(f'Article {i} — "{s.get("title", "Untitled")}"\n{excerpt}')
    prompt = _TYPE2_PROMPT.format(articles="\n\n".join(parts))
    try:
        msg = await client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=128,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = _strip_fences(msg.content[0].text)
        q = json.loads(raw).get("question", "").strip()
        return q or None
    except Exception as e:
        titles = ", ".join(s.get("title", "")[:25] for s in saves)
        print(f"  WARNING type2 ({titles!r}): {e}")
        return None


# ── Main ───────────────────────────────────────────────────────────────────────

async def main() -> None:
    OUTPUT_PATH.parent.mkdir(exist_ok=True)

    if OUTPUT_PATH.exists():
        existing = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
        q_count = len(existing.get("questions", []))
        print(
            f"data/testset_hard.json already exists ({q_count} questions). "
            "Delete it to regenerate."
        )
        return

    print("Exchanging refresh token...")
    user_id = await auth.get_user_id()
    print(f"User ID: {user_id}")

    print("Fetching corpus from Supabase...")
    all_saves = await _fetch_all_saves(user_id)
    print(f"Total article saves: {len(all_saves)}")

    # Corpus index (same format as testset.py — run.py uses this for truncation detection)
    corpus: dict[str, dict] = {
        s["id"]: {
            "title": s.get("title", ""),
            "content_snippet": (s.get("content_text") or "")[:SNIPPET_LEN].strip(),
            "full_content_text": (s.get("content_text") or "").strip(),
        }
        for s in all_saves
    }

    client = anthropic.AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    # ── Type 1: truncation-biased ──────────────────────────────────────────────
    type1_eligible = [
        s for s in all_saves
        if len((s.get("content_text") or "").strip()) >= SNIPPET_LEN + MIN_TAIL_LEN
    ]
    print(f"\nType 1 eligible (>{SNIPPET_LEN + MIN_TAIL_LEN} chars total): {len(type1_eligible)}")

    random.shuffle(type1_eligible)
    type1_pool = type1_eligible[:TYPE1_TARGET]

    type1_questions: list[dict] = []
    print(f"Generating Type 1 questions ({len(type1_pool)} candidates)...")
    for i, save in enumerate(type1_pool, 1):
        print(f"  [{i:2d}/{len(type1_pool)}] {save.get('title', '')[:65]}")
        q = await _gen_type1(client, save)
        if q:
            type1_questions.append({
                "question": q,
                "question_type": "type_1",
                "source_id": save["id"],
                "source_title": save.get("title", ""),
                "expected_truncation": True,
            })
    print(f"Type 1 generated: {len(type1_questions)}")

    # ── Type 2: multi-source synthesis ────────────────────────────────────────
    tag_groups: dict[str, list[dict]] = {}
    for s in all_saves:
        tag = (s.get("tag") or "").strip()
        if tag:
            tag_groups.setdefault(tag, []).append(s)

    usable_groups = {t: v for t, v in tag_groups.items() if len(v) >= TYPE2_MIN_GROUP}
    print(f"\nType 2 tag groups with >={TYPE2_MIN_GROUP} saves: {len(usable_groups)}")
    for tag, saves in sorted(usable_groups.items(), key=lambda x: -len(x[1])):
        print(f"  '{tag}': {len(saves)} saves")

    if not usable_groups:
        print("WARNING: no usable tag groups found — Type 2 questions will be 0.")

    group_list = list(usable_groups.items())
    random.shuffle(group_list)

    type2_questions: list[dict] = []
    seen_pairs: set[frozenset] = set()

    for _ in range(MAX_TYPE2_ROUNDS):
        if len(type2_questions) >= TYPE2_TARGET:
            break
        for tag, saves in group_list:
            if len(type2_questions) >= TYPE2_TARGET:
                break
            n = min(3, len(saves))
            # Try a few times to find a fresh combination
            sample = None
            for _ in range(6):
                candidate = random.sample(saves, n)
                key = frozenset(s["id"] for s in candidate)
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    sample = candidate
                    break
            if sample is None:
                continue

            titles_short = " / ".join(s.get("title", "")[:25] for s in sample)
            print(f"  [{len(type2_questions)+1:2d}/{TYPE2_TARGET}] tag='{tag}' — {titles_short[:70]}")
            q = await _gen_type2(client, sample)
            if q:
                type2_questions.append({
                    "question": q,
                    "question_type": "type_2",
                    "source_id": sample[0]["id"],
                    "source_title": sample[0].get("title", ""),
                    "source_ids": [s["id"] for s in sample],
                    "source_titles": [s.get("title", "") for s in sample],
                    "tag": tag,
                })

    print(f"Type 2 generated: {len(type2_questions)}")
    if len(type2_questions) < TYPE2_TARGET * 0.8:
        print(
            f"WARNING: only {len(type2_questions)} Type 2 questions generated "
            f"(target {TYPE2_TARGET}). Consider adding more tagged saves to your corpus."
        )

    # ── Write output ───────────────────────────────────────────────────────────
    questions = type1_questions + type2_questions
    random.shuffle(questions)

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus_size": len(all_saves),
        "type_1_count": len(type1_questions),
        "type_2_count": len(type2_questions),
        "corpus": corpus,
        "questions": questions,
    }

    OUTPUT_PATH.write_text(
        json.dumps(out, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"\nWrote {len(questions)} questions "
        f"({len(type1_questions)} type_1, {len(type2_questions)} type_2) "
        f"-> {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    asyncio.run(main())
