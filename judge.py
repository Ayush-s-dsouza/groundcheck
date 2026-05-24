"""
Component 2: Faithfulness judge.

Decomposes a RAG answer into atomic claims and verifies each claim against the
retrieved source chunks using up to three independent LLM judges:
  - Claude Haiku   (ANTHROPIC_API_KEY)
  - GPT-4o-mini    (OPENAI_API_KEY)
  - Gemini 2.0 Flash Lite (GOOGLE_API_KEY)

For each claim where the majority verdict is not_supported, groundcheck also
checks whether the claim appears in the full source text (past the 600-char
snippet window). This separates two distinct failure modes:
  - truncation: the info existed in the article but was outside the LLM's window
  - hallucination: the info does not exist in the source at all

Public interface: judge() — takes one (question, chunks, answer) triple,
returns a JudgeResult dataclass with a to_dict() method.
"""

import asyncio
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Literal

from dotenv import load_dotenv

load_dotenv()

Verdict = Literal["supported", "partial", "not_supported"]

_VERDICT_VALUES: dict[Verdict, float] = {
    "supported": 1.0,
    "partial": 0.5,
    "not_supported": 0.0,
}


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class ClaimVerdict:
    claim: str
    verdicts: dict[str, Verdict]   # judge_name → verdict; {} for absence claims
    majority_verdict: Verdict
    evidence: str                  # supporting quote, or "" if not_supported
    in_full_text: bool | None      # None = full text not checked
    failure_type: str | None       # "hallucination" | "truncation" | "correct_refusal" | None
    is_absence_claim: bool = False # claim asserts absence of info rather than a positive fact


@dataclass
class JudgeResult:
    faithfulness_score: float      # weighted avg: supported=1, partial=0.5, not_supported=0
    total_claims: int
    supported_count: int
    partial_count: int
    not_supported_count: int
    hallucination_count: int       # not_supported AND not in full source text
    truncation_count: int          # not_supported BUT present in full source text
    correct_refusal_count: int     # model correctly declined; info absent from all retrieved sources
    inter_judge_agreement: float   # fraction of non-absence claims where all judges agreed
    judges_used: list[str]
    claims: list[ClaimVerdict] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["claims"] = [asdict(c) for c in self.claims]
        return d


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_available_judges() -> list[str]:
    judges = []
    if os.getenv("ANTHROPIC_API_KEY"):
        judges.append("claude")
    if os.getenv("OPENAI_API_KEY"):
        judges.append("openai")
    if os.getenv("GOOGLE_API_KEY"):
        judges.append("gemini")
    return judges


def _parse_json_output(text: str) -> dict:
    """Robust JSON parse that handles markdown fences and stray text."""
    text = text.strip()
    for fence in ("```json", "```"):
        if text.startswith(fence):
            text = text[len(fence):].strip()
    if text.endswith("```"):
        text = text[:-3].strip()
    # Find the first {...} block if LLM prefixed explanation text
    brace = text.find("{")
    if brace > 0:
        text = text[brace:]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Last resort: extract verdict keyword directly
        lower = text.lower()
        for v in ("supported", "partial", "not_supported"):
            if v in lower:
                return {"verdict": v, "evidence": ""}
        return {"verdict": "not_supported", "evidence": "parse_error"}


def _majority(verdicts: list[Verdict]) -> Verdict:
    counts: dict[Verdict, int] = {"supported": 0, "partial": 0, "not_supported": 0}
    for v in verdicts:
        counts[v] += 1
    return max(counts, key=lambda k: counts[k])


# ── LLM wrappers ──────────────────────────────────────────────────────────────

_VERIFY_PROMPT = """\
You are a faithfulness judge for a retrieval-augmented generation system.

Retrieved context (exactly what the LLM was given):
---
{context}
---

Claim to verify: "{claim}"

Verdict definitions:
- supported    the context explicitly states or clearly implies this claim
- partial      the context partially supports but does not fully confirm this claim
- not_supported the context does not contain information that supports this claim

Return a single JSON object with no markdown fences:
{{"verdict": "supported"|"partial"|"not_supported", "evidence": "brief supporting quote, or none"}}"""


async def _call_claude(prompt: str, max_tokens: int = 256) -> str:
    import anthropic
    client = anthropic.AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    msg = await client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text.strip()


async def _call_openai(prompt: str, max_tokens: int = 256) -> str:
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    r = await client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    return (r.choices[0].message.content or "").strip()


async def _call_gemini(prompt: str, max_tokens: int = 256) -> str:
    from google import genai
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    response = await asyncio.to_thread(
        client.models.generate_content,
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text.strip()


_CALLERS = {
    "claude": _call_claude,
    "openai": _call_openai,
    "gemini": _call_gemini,
}


async def _run_prompt(prompt: str, max_tokens: int = 512) -> str:
    """Run a prompt with the first available model. Used for decomposition and
    full-text checks (not the multi-judge verdict step)."""
    available = _get_available_judges()
    for name in ("claude", "openai", "gemini"):
        if name in available:
            return await _CALLERS[name](prompt, max_tokens)
    raise RuntimeError(
        "No judge API keys found. Set at least one of: "
        "ANTHROPIC_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY"
    )


# ── Core judge steps ──────────────────────────────────────────────────────────

_DECOMPOSE_PROMPT = """\
Decompose this answer into atomic, independently-verifiable factual claims.
Rules:
- Each claim must be a single, self-contained statement of fact
- Omit hedging phrases ("may", "might", "could") — extract the underlying claim
- Omit meta-statements ("the article says", "according to the text")
- Keep it to concrete assertions about the world

Return a JSON array of claim strings, nothing else.

Answer:
{answer}"""


async def _decompose_claims(answer: str) -> list[str]:
    text = await _run_prompt(_DECOMPOSE_PROMPT.format(answer=answer), max_tokens=512)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [c for c in parsed if isinstance(c, str) and c.strip()]
    except json.JSONDecodeError:
        pass
    # Fallback: treat entire answer as one claim
    return [answer[:500]]


_FULL_TEXT_PROMPT = """\
Full article text:
---
{full_text}
---

Claim: "{claim}"

Does the FULL article text (not just an excerpt) support this claim?
Return JSON only: {{"in_full_text": true}} or {{"in_full_text": false}}"""


async def _check_in_full_text(claim: str, full_text: str) -> bool:
    """Check whether an unsupported claim appears beyond the 600-char snippet."""
    prompt = _FULL_TEXT_PROMPT.format(
        full_text=full_text[:4000],  # cap to keep cost down
        claim=claim,
    )
    text = await _run_prompt(prompt, max_tokens=64)
    try:
        data = _parse_json_output(text)
        return bool(data.get("in_full_text", False))
    except Exception:
        return False


# ── Absence-claim detection ───────────────────────────────────────────────────

# Phrases that signal the LLM is asserting the absence of information rather
# than making a positive factual claim.  Kept deliberately specific to avoid
# false-positives on normal claims that happen to use negation.
_ABSENCE_KEYWORDS: tuple[str, ...] = (
    "do not contain information",
    "does not contain information",
    "don't contain information",
    "doesn't contain information",
    "do not mention",
    "does not mention",
    "don't mention",
    "doesn't mention",
    "not mentioned in the",
    "no information about",
    "no specific information",
    "not discussed in the",
    "not found in the",
    "cannot be determined from",
    "cannot be found in",
    "not available in the",
    "i don't have information",
    "i do not have information",
    "there is no information",
    "there are no details",
    "not provided in the",
    "does not include information",
    "do not include information",
    "no details about",
)


def _is_absence_claim(text: str) -> bool:
    """Return True when the text asserts absence of information rather than a fact."""
    lower = text.lower()
    return any(k in lower for k in _ABSENCE_KEYWORDS)


_QUESTION_ANSWERABLE_PROMPT = """\
Full article text:
---
{full_text}
---

Question: "{question}"

Does the FULL article text contain specific information that directly answers this question?
(Judge the complete text above, not an excerpt.)
Return JSON only: {{"answerable": true}} or {{"answerable": false}}"""


async def _check_question_answerable(question: str, full_text: str) -> bool:
    """Return True if the question is answerable from the full source text.

    Used for absence claims: if True, the model failed due to truncation (the
    answer existed but was past the 600-char snippet window).  If False, the
    model was correct to decline (the info genuinely isn't in the source).
    """
    prompt = _QUESTION_ANSWERABLE_PROMPT.format(
        full_text=full_text[:4000],
        question=question,
    )
    text = await _run_prompt(prompt, max_tokens=64)
    try:
        data = _parse_json_output(text)
        return bool(data.get("answerable", False))
    except Exception:
        return False


async def _verify_claim(
    claim: str,
    context: str,
    available_judges: list[str],
) -> tuple[dict[str, Verdict], str]:
    """Run all available judges on one claim concurrently. Returns (verdicts, evidence)."""
    prompt = _VERIFY_PROMPT.format(context=context, claim=claim)

    async def call_one(name: str) -> tuple[str, Verdict, str]:
        try:
            raw = await _CALLERS[name](prompt, max_tokens=128)
            data = _parse_json_output(raw)
            verdict: Verdict = data.get("verdict", "not_supported")
            if verdict not in _VERDICT_VALUES:
                verdict = "not_supported"
            evidence = data.get("evidence") or ""
            return name, verdict, evidence
        except Exception as e:
            return name, "not_supported", f"judge_error: {e}"

    results = await asyncio.gather(*[call_one(n) for n in available_judges])

    verdicts: dict[str, Verdict] = {}
    evidence = ""
    for name, v, ev in results:
        verdicts[name] = v
        if ev and ev not in ("none", "") and not ev.startswith("judge_error"):
            evidence = ev

    return verdicts, evidence


# ── Public entrypoint ─────────────────────────────────────────────────────────

async def judge(
    question: str,
    retrieved_chunks: list[str],   # content_snippet per source from /ask response
    answer: str,
    full_texts: dict[str, str],    # source_id → full_content_text (from testset corpus)
    source_ids: list[str],         # parallel to retrieved_chunks
) -> JudgeResult:
    """
    Evaluate faithfulness of `answer` against `retrieved_chunks`.

    `full_texts` is used only for unsupported claims to distinguish truncation
    (info existed in article past the snippet window) from hallucination (info
    doesn't exist in the article at all). It comes from data/testset.json, so
    no Supabase call is needed at eval time.
    """
    available = _get_available_judges()
    if not available:
        raise RuntimeError(
            "No judge API keys set. Add at least one of: "
            "ANTHROPIC_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY"
        )

    # Build the context string the LLM was given — same format used by /ask
    context_parts = [
        f"[Source: {sid}]\n{chunk}"
        for sid, chunk in zip(source_ids, retrieved_chunks)
        if chunk.strip()
    ]
    context = "\n\n---\n\n".join(context_parts)

    full_text_combined = "\n\n".join(
        full_texts[sid]
        for sid in source_ids
        if sid in full_texts and full_texts[sid]
    )

    claims = await _decompose_claims(answer)
    if not claims:
        return JudgeResult(
            faithfulness_score=0.0, total_claims=0, supported_count=0,
            partial_count=0, not_supported_count=0, hallucination_count=0,
            truncation_count=0, correct_refusal_count=0, inter_judge_agreement=1.0,
            judges_used=available,
        )

    claim_results: list[ClaimVerdict] = []

    for claim in claims:
        # ── Absence-claim path ────────────────────────────────────────────────
        # If the claim asserts that information is absent (i.e. the LLM declined
        # to answer), skip the multi-judge panel and check the full source text
        # instead.  This correctly classifies "honest I-don't-know" responses as
        # either a truncation failure or a correct refusal, not a hallucination.
        if _is_absence_claim(claim):
            in_full: bool | None = None
            failure_type: str | None = None
            majority: Verdict = "supported"  # assume correct until proven otherwise

            if full_text_combined:
                try:
                    answerable = await _check_question_answerable(
                        question, full_text_combined
                    )
                    if answerable:
                        # The answer was in the full text but past the 600-char
                        # snippet window — this is a truncation failure.
                        in_full = True
                        failure_type = "truncation"
                        majority = "not_supported"
                    else:
                        # Info is genuinely absent from all retrieved sources —
                        # the model was right to decline.
                        in_full = False
                        failure_type = "correct_refusal"
                        majority = "supported"
                except Exception:
                    # Conservative fallback: treat unknown as correct refusal.
                    failure_type = "correct_refusal"
                    majority = "supported"
            else:
                # No full text available to check against.
                failure_type = "correct_refusal"
                majority = "supported"

            claim_results.append(ClaimVerdict(
                claim=claim,
                verdicts={},          # no judge panel run for absence claims
                majority_verdict=majority,
                evidence="",
                in_full_text=in_full,
                failure_type=failure_type,
                is_absence_claim=True,
            ))
            continue

        # ── Normal claim path ─────────────────────────────────────────────────
        verdicts, evidence = await _verify_claim(claim, context, available)
        if not verdicts:
            continue

        majority = _majority(list(verdicts.values()))

        in_full = None
        failure_type = None

        if majority == "not_supported" and full_text_combined:
            try:
                in_full = await _check_in_full_text(claim, full_text_combined)
                failure_type = "truncation" if in_full else "hallucination"
            except Exception:
                failure_type = "hallucination"

        claim_results.append(ClaimVerdict(
            claim=claim,
            verdicts=verdicts,
            majority_verdict=majority,
            evidence=evidence,
            in_full_text=in_full,
            failure_type=failure_type,
            is_absence_claim=False,
        ))

    if not claim_results:
        return JudgeResult(
            faithfulness_score=0.0, total_claims=0, supported_count=0,
            partial_count=0, not_supported_count=0, hallucination_count=0,
            truncation_count=0, correct_refusal_count=0, inter_judge_agreement=1.0,
            judges_used=available,
        )

    total = len(claim_results)

    # Correct refusals are excluded from the faithfulness denominator — the
    # model behaved correctly, so they should not penalise the score.
    graded = [c for c in claim_results if c.failure_type != "correct_refusal"]
    graded_total = len(graded)

    supported = sum(1 for c in graded if c.majority_verdict == "supported")
    partial   = sum(1 for c in graded if c.majority_verdict == "partial")
    not_sup   = sum(1 for c in graded if c.majority_verdict == "not_supported")
    hallucinations   = sum(1 for c in claim_results if c.failure_type == "hallucination")
    truncations      = sum(1 for c in claim_results if c.failure_type == "truncation")
    correct_refusals = sum(1 for c in claim_results if c.failure_type == "correct_refusal")

    if graded_total > 0:
        score = sum(_VERDICT_VALUES[c.majority_verdict] for c in graded) / graded_total
    else:
        score = 1.0  # nothing to penalise; every claim was a correct refusal

    # Inter-judge agreement: only non-absence claims ran through the panel.
    judge_graded = [c for c in claim_results if not c.is_absence_claim]
    agreed = sum(
        1 for c in judge_graded
        if len(set(c.verdicts.values())) == 1
    )
    agreement = agreed / len(judge_graded) if judge_graded else 1.0

    return JudgeResult(
        faithfulness_score=round(score, 4),
        total_claims=total,
        supported_count=supported,
        partial_count=partial,
        not_supported_count=not_sup,
        hallucination_count=hallucinations,
        truncation_count=truncations,
        correct_refusal_count=correct_refusals,
        inter_judge_agreement=round(agreement, 4),
        judges_used=available,
        claims=claim_results,
    )
