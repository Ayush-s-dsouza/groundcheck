# groundcheck

A claim-level RAG faithfulness evaluator with a three-judge panel, built to measure whether [ReCall](https://github.com/Ayush-s-dsouza)'s answers are grounded in the documents it retrieved.

## Why

For a personal knowledge tool, trust is the product. The failure mode isn't a crashing app — it's a confident wrong answer that gets copied into a document or a decision. "I haven't caught it hallucinating" is an absence of measurement, not a reliability claim. This is the measurement.

## What it does

Four components work in sequence:

| Component | File | What it does |
|---|---|---|
| Test-set generator | `testset.py` | Samples saved articles from the corpus, generates ~2 factual questions per article via Claude Haiku, stores full article text for truncation detection |
| Hard test-set generator | `testset_hard.py` | Generates adversarial questions: Type 1 targets answers that live past the first 600 chars of the source (truncation stress-test); Type 2 requires combining facts from 2–3 saves that share a tag |
| Faithfulness judge | `judge.py` | Decomposes each answer into atomic claims, verifies each claim independently against retrieved source snippets, returns a majority verdict |
| Run harness | `run.py` | Fires each question at the `/ask` endpoint, collects `(question, retrieved_chunks, answer)` triples, runs the judge, writes `data/results_<timestamp>.json` |
| Report generator | `report.py` | Aggregates a results file into a CLI summary and a Markdown report with score distribution, failure breakdown, and the worst-performing answers |

**Judge panel:** Claude Haiku 4.5 (Anthropic) · GPT-4o-mini (OpenAI) · Gemini 2.5 Flash (Google). Each judge votes independently on every claim (`supported` / `partial` / `not_supported`). Majority verdict is used; per-claim agreement is tracked and surfaced in the report.

**Truncation vs. hallucination:** When a claim is not supported by the retrieved snippet, groundcheck checks the claim against the *full* article text (pre-stored in the test-set corpus index). If the information exists but was cut off by the snippet window, it's classified as a truncation failure — a retrieval config problem, not a model problem. If the information doesn't exist in the full article either, it's a genuine hallucination.

**Correct refusals:** When the model answers "the articles don't contain information about X," groundcheck routes this through a separate path. If the information genuinely isn't in the full source text, the model was right to decline — this is classified as a correct refusal and excluded from the faithfulness denominator. If the information was there but truncated, it's classified as a truncation failure.

## Install

```bash
# Requires Python 3.11+ and uv (https://docs.astral.sh/uv/)
git clone https://github.com/Ayush-s-dsouza/groundcheck
cd groundcheck
uv sync
cp .env.example .env
# Fill in .env — see the section below
```

## Configuration

Copy `.env.example` to `.env` and fill in:

| Variable | Used by | Notes |
|---|---|---|
| `SUPABASE_URL` | all | Your Supabase project URL |
| `SUPABASE_ANON_KEY` | `run.py`, `auth.py` | Public anon key — used for JWT refresh only |
| `RECALL_REFRESH_TOKEN` | `run.py`, `auth.py` | Your Supabase session refresh token |
| `RECALL_BASE_URL` | `run.py` | Your `/ask` endpoint (required) |
| `SUPABASE_SERVICE_KEY` | `testset.py`, `testset_hard.py` only | Bypasses RLS to read your corpus; never used in eval runs |
| `ANTHROPIC_API_KEY` | `judge.py` | Claude Haiku judge |
| `OPENAI_API_KEY` | `judge.py` | GPT-4o-mini judge |
| `GOOGLE_API_KEY` | `judge.py` | Gemini 2.5 Flash judge |

At least one judge API key is required. Three gives majority voting; fewer gives unanimous-or-nothing.

## Usage

```bash
# Step 1: generate a test set (requires SUPABASE_SERVICE_KEY)
uv run python testset.py                       # ~120 questions, baseline
uv run python testset_hard.py                  # ~100 adversarial questions

# Step 2: run the evaluation
uv run python run.py                           # uses data/testset.json
uv run python run.py --testset data/testset_hard.json

# Step 3: generate a report
uv run python report.py data/results_<timestamp>.json
```

The run harness pauses 3.5 s between questions to stay inside a 20/minute rate limit. A single question erroring does not abort the run.

## Findings

These numbers are from runs against a ReCall instance with ~81 saved articles.

### Favorable baseline

120 questions generated from the same 600-char snippets that ReCall answers from. The model sees exactly what it was tested on — this is an upper bound.

**Result: 99.1% faithfulness** (115 scored, 4 skipped as insufficient, 1 error). 1 genuine hallucination across 115 answers.

Inter-judge agreement on this set: 57.4% overall. Stripping Gemini and computing Claude/GPT two-way agreement gives 86.1% — all 16 disagreements were `supported` vs `partial` severity splits, zero genuine factual disputes. The low three-way figure pointed to the Gemini judge, not the methodology.

### Judge reliability issue found and fixed

Gemini 2.5 Flash Lite (the initial model) had a ~31% false-negative rate on clearly-supported claims on multi-source questions — it was marking supported claims as `not_supported` at a rate the other two judges didn't approach. The fix was swapping to full Gemini 2.5 Flash. Re-running Gemini alone on the 32 affected claims: 0% false-negative rate on the same inputs.

### Hard test set

62 adversarial questions (17 Type 1 truncation-biased, 45 Type 2 multi-source synthesis). The corpus had only 17 articles long enough to produce Type 1 questions — most saves are short social media posts.

**Result: 88.3% faithfulness** (60 scored, 2 errors from transient backend 500s).

| Metric | Count |
|---|---|
| Genuine hallucinations | 1 |
| Truncation failures | 0 |
| Correct refusals | 10 |
| Inter-judge agreement | 50.0% |

The 50% agreement on hard questions reflects genuine uncertainty on multi-source synthesis claims — whether a claim drawn from two sources is `supported` or `partial` is genuinely a judgment call. The panel isn't broken; the questions are hard.

### Truncation finding

0 truncation failures across both test sets. The 600-char snippet window was not causing the model to miss answers that exist in full articles. No change was made to the retrieval config — the data didn't justify it.

### Classifier fix

The original judge code misclassified honest "I don't have information about X" responses as hallucinations: the claim decomposer extracted the absence statement as a positive claim, the judges marked it `not_supported`, and the full-text check found the topic in the article, triggering a hallucination label. This was backwards — the model was declining to answer, not inventing facts.

Fix: absence claims are detected by keyword pattern before reaching the judge panel and routed separately. If the info exists in the full text → truncation failure. If not → correct refusal (excluded from denominator). This reclassified 3 apparent hallucinations on the hard test as 1 genuine hallucination + 10 correct refusals, raising the faithfulness score from 85.5% to 88.3%.

## Adapting to your own RAG system

groundcheck is not tightly coupled to ReCall's API shape. To use it with a different system:

1. **Auth** (`auth.py`): Replace with whatever your system uses. The run harness calls `auth.get_access_token()` and passes the result as a bearer token. If your system doesn't use tokens, return a constant string.

2. **Endpoint** (`run.py`, `_call_ask`): The harness POSTs `{"query": question, "token": token}` to `RECALL_BASE_URL/ask` and expects a response with:
   - `synthesis` (str): the generated answer
   - `sources` (list): each source has `id` (str) and optionally `content_snippet` (str, the exact text the LLM was given)
   - `insufficient` (bool, optional): set if the system declined to answer

   Adjust `_call_ask` and `_run_one` to match your response shape.

3. **Test-set generator** (`testset.py`, `testset_hard.py`): Fetch your corpus however makes sense. The output format is a JSON file with `questions` (list) and `corpus` (dict mapping source ID to `{title, content_snippet, full_content_text}`). The corpus index is what enables truncation detection — `full_content_text` is the complete article, `content_snippet` is what the LLM was shown.

4. **Test data stays local**: generated testsets contain full text from your corpus. They're in `.gitignore`; generate your own and don't commit them.

## Limitations

- **LLM-generated questions**: Test questions are generated by Claude Haiku from corpus content. They're realistic factual questions, but not identical to organic user queries. A human-curated test set would be a stronger signal.
- **Small corpus**: 81 articles is a shallow corpus for a production eval. The hard test set was sized to what the corpus supported (17 Type 1 candidates), not a round number.
- **Faithfulness, not factual accuracy**: The judge measures whether answers are grounded in retrieved documents — not whether those documents are correct. A wrong article faithfully summarized scores 100%.
- **Retrieval not measured**: groundcheck evaluates the generation step. It doesn't measure whether the right documents were retrieved in the first place (recall/precision of the retrieval stage).
- **Rate limits**: The run harness is tuned to a 20/minute rate limit on `/ask`. Adjust `_ASK_DELAY_S` in `run.py` for your system.

## Related work

[RAGAS](https://github.com/explodinggradients/ragas), [TruLens](https://github.com/truera/trulens), and [DeepEval](https://github.com/confident-ai/deepeval) are established RAG evaluation frameworks with broader scope. groundcheck differs in a few ways: it's claim-level (one judge call per atomic claim, not one call per answer), it distinguishes truncation failures from hallucinations using a pre-built corpus index, it surfaces per-claim inter-judge agreement as a signal, and it's minimal — a few hundred lines of Python with no framework dependency.

## License

MIT — see [LICENSE](LICENSE).
