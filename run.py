"""
Component 3: Run harness.

Loads a test-set JSON (default: data/testset.json), fires each question at
ReCall's /ask endpoint, captures the (question, retrieved_chunks, answer)
triple from the response, runs the faithfulness judge on each triple, and
writes results to data/results_<timestamp>.json.

Handles token refresh automatically on 401. A single question failing does
NOT abort the run — errors are logged and the next question proceeds.

Usage:
    uv run python run.py
    uv run python run.py --testset data/testset_hard.json

Credentials required (in .env):
    SUPABASE_URL, SUPABASE_ANON_KEY, RECALL_REFRESH_TOKEN  — for /ask auth
    ANTHROPIC_API_KEY / OPENAI_API_KEY / GOOGLE_API_KEY    — judge models
    (SUPABASE_SERVICE_KEY is NOT needed for eval runs)
"""

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv

import auth
from judge import judge

load_dotenv()

RECALL_BASE_URL = os.environ.get("RECALL_BASE_URL", "")
if not RECALL_BASE_URL:
    print("ERROR: RECALL_BASE_URL is not set. Add it to .env (see .env.example).", file=sys.stderr)
    sys.exit(1)
RESULTS_DIR = Path("data")

_parser = argparse.ArgumentParser(description="Run groundcheck evaluation.")
_parser.add_argument(
    "--testset",
    default="data/testset.json",
    help="Path to test-set JSON (default: data/testset.json)",
)
_args = _parser.parse_args()
TESTSET_PATH = Path(_args.testset)

# Pause between questions to stay inside /ask's 20/minute rate limit
_ASK_DELAY_S = 3.5


async def _call_ask(question: str, token: str) -> dict:
    """POST /ask with automatic 401 retry after token refresh."""
    async with httpx.AsyncClient(timeout=90) as client:
        payload = {"query": question, "token": token}
        r = await client.post(f"{RECALL_BASE_URL}/ask", json=payload)
        if r.status_code == 401:
            await auth.invalidate()
            token = await auth.get_access_token()
            payload["token"] = token
            r = await client.post(f"{RECALL_BASE_URL}/ask", json=payload)
        r.raise_for_status()
        return r.json()


async def _run_one(item: dict, corpus: dict[str, dict], token: str) -> dict:
    """Evaluate one test question. Never raises — captures errors into result."""
    question = item["question"]
    result: dict = {
        "question": question,
        "source_id": item.get("source_id"),
        "source_title": item.get("source_title", ""),
        "error": None,
        "ask_insufficient": False,
        "ask_relevant_count": None,
        "synthesis": None,
        "retrieved_source_ids": [],
        "judge_result": None,
    }

    try:
        resp = await _call_ask(question, token)
    except Exception as e:
        result["error"] = f"ask_failed: {e}"
        return result

    if resp.get("insufficient"):
        result["ask_insufficient"] = True
        result["ask_relevant_count"] = resp.get("relevant_count", 0)
        return result

    synthesis: str = resp.get("synthesis") or ""
    sources: list[dict] = resp.get("sources") or []

    result["synthesis"] = synthesis
    result["retrieved_source_ids"] = [s["id"] for s in sources]

    if not synthesis or not sources:
        result["error"] = "empty_synthesis_or_sources"
        return result

    # content_snippet is the exact 600-char slice the LLM was given (from our
    # backend change). Fall back to empty string if the staging change isn't
    # deployed yet so the run degrades gracefully.
    retrieved_chunks = [s.get("content_snippet", "") for s in sources]
    source_ids = [s["id"] for s in sources]

    # Look up full_content_text from the pre-built corpus index in testset.json.
    # This is what lets us detect truncation without a live Supabase call.
    full_texts = {
        sid: corpus[sid]["full_content_text"]
        for sid in source_ids
        if sid in corpus
    }

    try:
        jr = await judge(
            question=question,
            retrieved_chunks=retrieved_chunks,
            answer=synthesis,
            full_texts=full_texts,
            source_ids=source_ids,
        )
        result["judge_result"] = jr.to_dict()
    except Exception as e:
        result["error"] = f"judge_failed: {e}"

    return result


async def main() -> None:
    if not TESTSET_PATH.exists():
        print(f"ERROR: {TESTSET_PATH} not found. Run the appropriate testset generator first.", file=sys.stderr)
        sys.exit(1)

    testset = json.loads(TESTSET_PATH.read_text(encoding="utf-8"))
    questions: list[dict] = testset["questions"]
    corpus: dict[str, dict] = testset["corpus"]

    if not questions:
        print("ERROR: testset.json contains no questions.", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(questions)} questions from {TESTSET_PATH}.")
    print(f"Corpus index: {len(corpus)} saves available for truncation detection.\n")

    token = await auth.get_access_token()

    results: list[dict] = []
    failed = 0
    skipped = 0

    for i, item in enumerate(questions, 1):
        q = item["question"]
        print(f"[{i:3d}/{len(questions)}] {q[:75]}")

        r = await _run_one(item, corpus, token)
        results.append(r)

        if r["error"]:
            print(f"         ERROR: {r['error']}")
            failed += 1
        elif r["ask_insufficient"]:
            print(f"         SKIP: /ask returned insufficient (relevant_count={r['ask_relevant_count']})")
            skipped += 1
        else:
            jr = r.get("judge_result") or {}
            score = jr.get("faithfulness_score")
            h = jr.get("hallucination_count", 0)
            t = jr.get("truncation_count", 0)
            claims = jr.get("total_claims", 0)
            judges = len(jr.get("judges_used") or [])
            print(
                f"         faithfulness={score:.2f}  "
                f"claims={claims}  halluc={h}  trunc={t}  judges={judges}"
            )

        # Respect the /ask rate limit (20/minute)
        if i < len(questions):
            await asyncio.sleep(_ASK_DELAY_S)

    # Save results
    RESULTS_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"results_{timestamp}.json"
    out_path.write_text(
        json.dumps(
            {
                "run_at": datetime.now(timezone.utc).isoformat(),
                "testset_generated_at": testset.get("generated_at"),
                "recall_base_url": RECALL_BASE_URL,
                "questions_total": len(questions),
                "questions_failed": failed,
                "questions_skipped_insufficient": skipped,
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    scored = len(questions) - failed - skipped
    print(f"\nDone. Scored: {scored}  Skipped: {skipped}  Failed: {failed}")
    print(f"Results -> {out_path}")
    print(f"Report  -> uv run python report.py {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
