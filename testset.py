"""
Component 1: Test-set generator.

Fetches your full ReCall article corpus via the Supabase REST API (service key),
samples TESTSET_SAMPLE_SIZE items, generates 2 questions per item using Claude
Haiku, and writes data/testset.json.

Run once:
    uv run python testset.py

The file is kept on disk for reproducible evaluation runs — delete it to
regenerate from scratch.

Credentials required (in .env):
    SUPABASE_URL, SUPABASE_ANON_KEY, RECALL_REFRESH_TOKEN   — for auth
    SUPABASE_SERVICE_KEY                                     — DB read (this file only)
    ANTHROPIC_API_KEY                                        — question generation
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

SAMPLE_SIZE = int(os.getenv("TESTSET_SAMPLE_SIZE", "60"))
SNIPPET_LEN = 600          # must match /ask's content_text[:600] slice
MIN_CONTENT_LEN = 200      # skip saves with too little text to question
OUTPUT_PATH = Path("data/testset.json")

SUPABASE_URL = os.environ["SUPABASE_URL"]
SERVICE_KEY = os.environ["SUPABASE_SERVICE_KEY"]

_QUESTION_PROMPT = """\
You are building a test set for a RAG faithfulness evaluator.

Article title: {title}
Article excerpt (first {snippet_len} characters):
{snippet}

Generate exactly 2 specific factual questions that:
- Are answerable ONLY from the excerpt above (not from general knowledge)
- Probe a specific claim, number, name, or relationship stated in the text
- Are NOT yes/no questions

Return a JSON array of exactly 2 question strings, nothing else.
Example: ["What does X do?", "How many Y does Z have?"]"""


def _sb_headers() -> dict:
    """Supabase REST headers using the service key (bypasses RLS)."""
    return {
        "apikey": SERVICE_KEY,
        "Authorization": f"Bearer {SERVICE_KEY}",
        "Content-Type": "application/json",
    }


async def _fetch_all_saves(user_id: str) -> list[dict]:
    """Page through the saves table scoped to user_id, articles only."""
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


async def _generate_questions(
    client: anthropic.AsyncAnthropic,
    title: str,
    snippet: str,
) -> list[str]:
    """Ask Claude Haiku for 2 questions answerable from the snippet."""
    prompt = _QUESTION_PROMPT.format(
        title=title,
        snippet_len=SNIPPET_LEN,
        snippet=snippet,
    )
    # Let API errors propagate so main() can log them
    msg = await client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )
    text = msg.content[0].text.strip()
    # Strip markdown fences if the model wrapped its output
    for fence in ("```json", "```"):
        if text.startswith(fence):
            text = text[len(fence):].strip()
    if text.endswith("```"):
        text = text[:-3].strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [q for q in parsed if isinstance(q, str)][:2]
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON parse failed — model returned: {text[:200]!r}") from e
    return []


async def main() -> None:
    OUTPUT_PATH.parent.mkdir(exist_ok=True)

    if OUTPUT_PATH.exists():
        existing = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
        q_count = len(existing.get("questions", []))
        print(
            f"data/testset.json already exists ({q_count} questions). "
            "Delete it to regenerate."
        )
        return

    print("Exchanging refresh token...")
    user_id = await auth.get_user_id()
    print(f"User ID: {user_id}")

    print("Fetching corpus from Supabase...")
    all_saves = await _fetch_all_saves(user_id)
    print(f"Total article saves: {len(all_saves)}")

    usable = [
        s for s in all_saves
        if len((s.get("content_text") or "").strip()) >= MIN_CONTENT_LEN
    ]
    print(f"Saves with sufficient content (>={MIN_CONTENT_LEN} chars): {len(usable)}")

    if len(usable) < 10:
        print("ERROR: fewer than 10 usable saves — corpus too small.", file=sys.stderr)
        sys.exit(1)

    sample = random.sample(usable, min(SAMPLE_SIZE, len(usable)))

    # Build a full corpus index keyed by save ID — run.py uses this for
    # truncation detection without needing the service key at eval time.
    corpus: dict[str, dict] = {
        s["id"]: {
            "title": s.get("title", ""),
            "content_snippet": (s.get("content_text") or "")[:SNIPPET_LEN].strip(),
            "full_content_text": (s.get("content_text") or "").strip(),
        }
        for s in all_saves
    }

    anthropic_client = anthropic.AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    questions: list[dict] = []

    for i, save in enumerate(sample, 1):
        title = save.get("title", "Untitled")
        snippet = (save.get("content_text") or "")[:SNIPPET_LEN].strip()
        print(f"[{i}/{len(sample)}] {title[:70]}")
        try:
            qs = await _generate_questions(anthropic_client, title, snippet)
        except Exception as e:
            print(f"  WARNING: generation failed — {e}")
            qs = []
        for q in qs:
            questions.append({
                "question": q,
                "source_id": save["id"],
                "source_title": title,
            })

    testset = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus_size": len(all_saves),
        "sample_size": len(sample),
        "corpus": corpus,
        "questions": questions,
    }

    OUTPUT_PATH.write_text(
        json.dumps(testset, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nWrote {len(questions)} questions from {len(sample)} sources → {OUTPUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
