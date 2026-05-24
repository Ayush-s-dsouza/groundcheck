"""
Component 4: Report generator.

Aggregates a results JSON file into:
  - A CLI summary printed to stdout
  - A Markdown report saved to data/report_<timestamp>.md

The markdown report is the artifact for diagnosing failure patterns.
It surfaces the faithfulness rate, a score distribution histogram,
the hallucination vs. truncation breakdown, and the five worst answers.

Usage:
    uv run python report.py data/results_20260523T120000Z.json
"""

import json
import sys
from pathlib import Path


# ── Aggregation ───────────────────────────────────────────────────────────────

def _aggregate(results: list[dict]) -> dict:
    scored = [r for r in results if r.get("judge_result") and not r.get("error")]
    insufficient = sum(1 for r in results if r.get("ask_insufficient"))
    failed = sum(1 for r in results if r.get("error") and not r.get("ask_insufficient"))

    if not scored:
        return {
            "total": len(results), "scored": 0,
            "insufficient": insufficient, "failed": failed,
            "faithfulness_mean": None, "faithfulness_scores": [],
            "hallucination_total": 0, "truncation_total": 0, "correct_refusal_total": 0,
            "claims_total": 0, "supported_total": 0, "partial_total": 0,
            "inter_judge_agreement_mean": None,
            "judges_used": [], "worst": [],
        }

    scores = [r["judge_result"]["faithfulness_score"] for r in scored]
    agreements = [r["judge_result"]["inter_judge_agreement"] for r in scored]
    hallucinations   = sum(r["judge_result"]["hallucination_count"] for r in scored)
    truncations      = sum(r["judge_result"]["truncation_count"] for r in scored)
    correct_refusals = sum(r["judge_result"].get("correct_refusal_count", 0) for r in scored)
    claims_total   = sum(r["judge_result"]["total_claims"] for r in scored)
    supported_total = sum(r["judge_result"]["supported_count"] for r in scored)
    partial_total   = sum(r["judge_result"]["partial_count"] for r in scored)
    judges_used: list[str] = scored[0]["judge_result"].get("judges_used", []) if scored else []

    worst = sorted(scored, key=lambda r: r["judge_result"]["faithfulness_score"])[:5]

    return {
        "total": len(results),
        "scored": len(scored),
        "insufficient": insufficient,
        "failed": failed,
        "faithfulness_mean": round(sum(scores) / len(scores), 4),
        "faithfulness_scores": scores,
        "hallucination_total": hallucinations,
        "truncation_total": truncations,
        "correct_refusal_total": correct_refusals,
        "claims_total": claims_total,
        "supported_total": supported_total,
        "partial_total": partial_total,
        "inter_judge_agreement_mean": round(sum(agreements) / len(agreements), 4),
        "judges_used": judges_used,
        "worst": worst,
    }


# ── Histogram ─────────────────────────────────────────────────────────────────

def _histogram(scores: list[float]) -> str:
    buckets = [0] * 10  # 0.0–0.1, 0.1–0.2, …, 0.9–1.0
    for s in scores:
        buckets[min(int(s * 10), 9)] += 1
    lines = []
    for i, count in enumerate(buckets):
        label = f"{i/10:.1f}–{(i+1)/10:.1f}"
        bar = "█" * count
        lines.append(f"  {label}  {bar} ({count})")
    return "\n".join(lines)


# ── Markdown renderer ─────────────────────────────────────────────────────────

def _render_md(run_meta: dict, agg: dict) -> str:
    judges = ", ".join(agg["judges_used"]) if agg["judges_used"] else "unknown"
    fm = agg["faithfulness_mean"]
    am = agg["inter_judge_agreement_mean"]

    lines = [
        "# groundcheck Faithfulness Report",
        "",
        f"**Run at:** {run_meta.get('run_at', '—')}  ",
        f"**Test set generated:** {run_meta.get('testset_generated_at', '—')}  ",
        f"**ReCall endpoint:** {run_meta.get('recall_base_url', '—')}  ",
        f"**Judges:** {judges}  ",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Questions in test set | {agg['total']} |",
        f"| Questions scored | {agg['scored']} |",
        f"| Skipped (insufficient sources) | {agg['insufficient']} |",
        f"| Errors | {agg['failed']} |",
        f"| **Overall faithfulness rate** | **{fm:.1%}** |" if fm is not None else "| Overall faithfulness rate | N/A |",
        f"| Total claims evaluated | {agg['claims_total']} |",
        f"| Supported claims | {agg['supported_total']} |",
        f"| Partially supported | {agg['partial_total']} |",
        f"| Not supported | {agg['claims_total'] - agg['supported_total'] - agg['partial_total']} |",
        f"| └─ Genuine hallucinations | {agg['hallucination_total']} |",
        f"| └─ Truncation-induced failures | {agg['truncation_total']} |",
        f"| Correct refusals (excluded from score) | {agg['correct_refusal_total']} |",
        f"| Inter-judge agreement | {am:.1%} |" if am is not None else "| Inter-judge agreement | N/A |",
        "",
    ]

    if agg["faithfulness_scores"]:
        lines += [
            "## Score Distribution",
            "",
            "```",
            _histogram(agg["faithfulness_scores"]),
            "```",
            "",
        ]

    if agg["claims_total"] > 0:
        graded_total = agg["claims_total"] - agg["correct_refusal_total"]
        not_sup = agg["claims_total"] - agg["supported_total"] - agg["partial_total"] - agg["correct_refusal_total"]
        denom = graded_total if graded_total > 0 else 1
        h_pct = agg["hallucination_total"] / denom
        t_pct = agg["truncation_total"] / denom
        lines += [
            "## Failure Breakdown",
            "",
            f"Of **{agg['claims_total']}** total claims across all scored answers:",
            "",
            f"- **{agg['correct_refusal_total']} correct refusals** — model declined to answer; info absent from all retrieved sources. _Excluded from faithfulness score._",
            f"- Of the remaining **{graded_total} graded claims**:",
            f"  - **{agg['supported_total']} supported** — retrieved chunks contained the claimed information.",
            f"  - **{agg['partial_total']} partially supported** — chunks hinted at but didn't fully confirm the claim.",
            f"  - **{not_sup} not supported**, of which:",
            f"    - **{agg['hallucination_total']} ({h_pct:.1%} of graded) are genuine hallucinations** — claim not in full source article.",
            f"    - **{agg['truncation_total']} ({t_pct:.1%} of graded) are truncation-induced** — info exists past the 600-char snippet window.",
            "",
            "> **Truncation failures** → fix by increasing the snippet size in `/ask`.",
            "> **Genuine hallucinations** → the LLM invented information not present in any retrieved source.",
            "> **Correct refusals** → the model correctly declined to answer; no fix needed.",
            "",
        ]

    if agg["worst"]:
        lines += ["## Worst-Performing Answers", ""]
        for i, r in enumerate(agg["worst"], 1):
            jr = r["judge_result"]
            score = jr["faithfulness_score"]
            title = r.get("source_title") or r.get("source_id") or "?"
            synthesis = (r.get("synthesis") or "").strip()

            lines += [
                f"### {i}. {r['question'][:90]}",
                "",
                f"**Faithfulness:** {score:.1%} &nbsp;|&nbsp; "
                f"**Claims:** {jr['total_claims']} &nbsp;|&nbsp; "
                f"**Hallucinations:** {jr['hallucination_count']} &nbsp;|&nbsp; "
                f"**Truncations:** {jr['truncation_count']}  ",
                f"**Source:** {title[:90]}  ",
                "",
                "**Answer (excerpt):**",
                f"> {synthesis[:500]}{'…' if len(synthesis) > 500 else ''}",
                "",
            ]

            unsupported = [c for c in jr.get("claims", []) if c["majority_verdict"] == "not_supported"]
            if unsupported:
                lines.append("**Unsupported claims:**")
                for c in unsupported[:6]:
                    ftype = c.get("failure_type") or "unknown"
                    agreement_note = ""
                    if len(set(c.get("verdicts", {}).values())) > 1:
                        agreement_note = " _(judges disagreed)_"
                    lines.append(f"- `[{ftype}]` {c['claim']}{agreement_note}")
                lines.append("")

            partial = [c for c in jr.get("claims", []) if c["majority_verdict"] == "partial"]
            if partial:
                lines.append("**Partially supported:**")
                for c in partial[:3]:
                    lines.append(f"- {c['claim']}")
                lines.append("")

            lines.append("---")
            lines.append("")

    return "\n".join(lines)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    sys.stdout.reconfigure(encoding='utf-8')
    if len(sys.argv) < 2:
        print("Usage: uv run python report.py data/results_<timestamp>.json")
        sys.exit(1)

    results_path = Path(sys.argv[1])
    if not results_path.exists():
        print(f"File not found: {results_path}", file=sys.stderr)
        sys.exit(1)

    data = json.loads(results_path.read_text(encoding="utf-8"))
    results = data.get("results", [])
    agg = _aggregate(results)

    # CLI summary
    fm = agg["faithfulness_mean"]
    am = agg["inter_judge_agreement_mean"]
    print("\n═══ groundcheck Faithfulness Report ════════════════════════════")
    print(f"  Questions scored:        {agg['scored']} / {agg['total']}")
    print(f"  Skipped (insufficient):  {agg['insufficient']}")
    print(f"  Errors:                  {agg['failed']}")
    if fm is not None:
        print(f"  Faithfulness rate:       {fm:.1%}")
        print(f"  Total claims:            {agg['claims_total']}")
        print(f"  Genuine hallucinations:  {agg['hallucination_total']}")
        print(f"  Truncation failures:     {agg['truncation_total']}")
        print(f"  Correct refusals:        {agg['correct_refusal_total']}")
        print(f"  Inter-judge agreement:   {am:.1%}")
    print(f"  Judges used:             {', '.join(agg['judges_used'])}")
    print("═════════════════════════════════════════════════════════════════\n")

    md = _render_md(data, agg)
    stem = results_path.stem.replace("results_", "")
    report_path = results_path.parent / f"report_{stem}.md"
    report_path.write_text(md, encoding="utf-8")
    print(f"Markdown report → {report_path}")


if __name__ == "__main__":
    main()
