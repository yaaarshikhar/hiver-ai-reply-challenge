# Hiver AI Suggested-Reply Challenge

An end-to-end system that (1) builds a support-email dataset, (2) generates a
suggested reply to a new email using retrieval-augmented LLM prompting, and
(3) scores how good that suggested reply actually is, with per-response and
overall accuracy.

## TL;DR — run it

```bash
pip install -r requirements.txt

python generate_dataset.py     # builds data/emails_dataset.json (45) + data/test_set.json (15)

export ANTHROPIC_API_KEY=sk-...   # optional — see "Modes" below
python run.py                     # generates + evaluates all 15 held-out test emails
                                   # -> prints per-response scores + overall score
                                   # -> writes reports/evaluation_report.json

python validate_metric.py         # sanity-checks the accuracy metric against
                                   # hand-labeled human ratings on 8 examples
                                   # -> reports/validation.json
```

No API key needed to see the whole pipeline run (see **Modes** below) — but
the real signal (Claude generating replies + Claude judging them) needs
`ANTHROPIC_API_KEY`.

## Modes: `api` vs `mock`

Every script auto-detects `ANTHROPIC_API_KEY` and picks a mode, or you can
force one with `--mode api` / `--mode mock`.

- **`api`** (real thing): the generator prompts Claude with retrieved
  examples to write the reply; the evaluator prompts Claude again as an
  independent judge.
- **`mock`** (offline fallback): a lightweight heuristic stands in for both,
  so the *pipeline plumbing* — dataset → retrieval → generation → scoring →
  report — is fully runnable and verifiable without any credentials or
  network access. Every mock output is explicitly labeled `"mode": "mock"`
  in the report so it's never confused with a real result. All the numbers
  in this README are from a mock run since this sandbox has no API key.

---

## 1. The dataset

`generate_dataset.py` produces 60 (email, reply-that-was-sent) pairs across
10 support categories relevant to a shared-inbox tool: billing/refunds,
plan upgrades, shipping delays, account access, bug reports, cancellations,
feature requests, escalations, integrations questions, and data exports.
45 go into the retrieval corpus (`data/emails_dataset.json`), 15 are held
out for evaluation (`data/test_set.json`).

**Why templated-synthetic instead of a real corpus?** A real Zendesk/Gmail
export can't be published (PII, customer data, ToS), so a public repo needs
something else. Fully hand-written examples don't scale enough to make
retrieval or evaluation meaningful. A parameterized template generator gives
full transparency about what "good" looks like, is reproducible (anyone
re-running the script gets the same data), and has enough variation — product,
customer name, order id, dollar amount, dates, team size — that retrieval has
to actually work rather than memorize. It's representative of what a
shared-inbox product triages daily; it is *not* a claim that real customer
emails are this clean (see **Limitations**).

Each row also carries `tags`: the concrete facts (order id, amount, date,
deadline, seat count) that a correct reply needs to reference. These drive
the fact-coverage metric below without depending on exact wording.

## 2. The generator (Gen-AI, not classical ML)

`src/generator.py` + `src/retriever.py`: given a new email, TF-IDF/cosine
retrieval (`Retriever`) finds the top-3 most similar past emails from the
45-row corpus, and those (subject + email + reply that was sent) are fed to
Claude as few-shot, in-context examples, followed by the new email and an
instruction to write one reply.

**Why RAG + few-shot over fine-tuning:** 45 rows is nowhere near enough to
fine-tune an LLM without overfitting to template artifacts. Retrieval grounds
each generation in the *most relevant* precedent instead of a random sample —
closer to how an agent actually works ("what did we say last time this
happened?") — and it's instantly updatable: add one resolved ticket to the
dataset and the very next generation can use it, no retraining. The
trade-off is that generation quality is capped by retrieval quality; if the
top-k matches are a poor fit, the model has less to ground on. We partially
offset this by always passing the category label and by keeping k small (3)
so irrelevant examples don't dilute the prompt.

**Why not a classifier:** a classifier could only pick from a fixed set of
canned replies. The requirement is a generated reply for an *arbitrary* new
email, which needs an LLM.

## 3. The accuracy/evaluation system — the core of this project

`src/evaluator.py`. Exact-match, BLEU, and ROUGE were rejected outright:
there's no single correct reply to a support email — two agents can write
differently-worded replies that are equally good — so word-overlap metrics
would punish good paraphrases and reward boilerplate ("Hi, Best, Support
Team") that copies surface form without resolving anything.

Instead, "accurate" is decomposed into three complementary signals, each
answering a different question:

| Signal | Question it answers | Weight | Method |
|---|---|---|---|
| **Fact coverage** | Did the reply get the *specifics* right — order id, amount, date, deadline, seat count? | 0.2 | Regex/substring check of the new email's known facts against the generated reply. Wording-independent. |
| **Semantic similarity** | Does the reply cover the same topics/resolution as the human agent's actual reply? | 0.3 | TF-IDF cosine similarity, generated vs. reference reply. |
| **LLM-as-judge** | Holistically, would a manager approve sending this? | 0.5 | Claude scores 1–5 on relevance, correctness, tone, completeness, actionability, with a short written rationale. |

`composite = 0.5·llm_judge + 0.3·semantic_similarity + 0.2·fact_coverage`,
normalized to 0–1.

**Why weighted this way:** the LLM judge is the most holistic signal and the
closest proxy to real human review, so it gets the most weight — but it can
be fooled (fluent + on-topic but factually wrong, or lenient about a missing
detail), so fact coverage and semantic similarity are kept as cheap,
deterministic checks that anchor the score even when the judge is biased,
inconsistent, or (in mock mode) unavailable.

### Validating the metric — `validate_metric.py`

A metric is only useful if it tracks real quality. We hand-labeled 8
examples spanning the quality spectrum — a genuinely good reply, a
plausible-but-factually-wrong reply (right tone/structure, wrong order
id/amount), an off-topic generic reply, a rude/dismissive reply, and a reply
that just restates the question without resolving it — with human 1–5
ratings, then compared them to the composite score.

Result on this sandbox's mock-mode run: **Spearman ρ = 0.945** (p = 0.0004,
n=8) — the composite score ranks the good and bad replies in the same order
a human would. Full numbers in `reports/validation.json`.

This is a sanity check, not a large-scale validation: n=8, one rater (me),
not blinded. With more time we'd want: a bigger gold set (50+), multiple
independent human raters with inter-rater agreement (Cohen's κ), and the
gold set drawn from *actual* model outputs across many runs rather than
hand-written candidates, to catch failure modes the metric author didn't
anticipate.

### Reporting

`run.py` → `reports/evaluation_report.json` contains:
- **Per-response**: the incoming email, reference reply, generated reply,
  which past examples were retrieved, and all four scores (fact coverage,
  semantic similarity, LLM judge breakdown + reasoning, composite).
- **Overall**: mean/min/max/stdev of the composite score across all 15 test
  emails, plus a per-category breakdown (e.g. escalations tend to score
  lower than routine billing questions — a real, useful signal for where
  the system needs the most human review).

## Repository layout

```
generate_dataset.py     # builds data/emails_dataset.json + data/test_set.json
validate_metric.py      # correlates the metric against hand-labeled human scores
run.py                  # main entry point: generate + evaluate the test set
data/
  emails_dataset.json   # 45-row retrieval corpus
  test_set.json         # 15 held-out emails for evaluation
src/
  retriever.py           # TF-IDF retrieval + similarity
  generator.py           # RAG few-shot prompting -> Claude (or mock)
  evaluator.py            # fact coverage + semantic similarity + LLM judge -> composite
  pipeline.py             # wires it all together, writes the report
reports/
  evaluation_report.json  # written by run.py
  validation.json         # written by validate_metric.py
```

## Limitations & what I'd do with more time

- **Dataset is synthetic-templated**, not real customer data. It's
  reproducible and honest about that, but a production system needs to be
  validated against real (anonymized) tickets, which will be messier —
  typos, multi-issue emails, attachments, thread history.
- **TF-IDF retrieval/similarity** is a lightweight, dependency-light choice
  (no model download needed in a locked-down network); a neural embedding
  model (e.g. `text-embedding-3` or an open sentence-transformer) would
  likely retrieve and score semantic closeness more robustly, especially
  for paraphrases that share no vocabulary.
- **LLM judge bias**: using the same model family to generate and to judge
  risks self-preference bias. A stronger setup would use a different model
  (or ensemble of models) as judge, and/or periodically audit judge
  reasoning against human raters (which `validate_metric.py` starts to do).
- **Fact coverage is regex/substring-based** — fine for structured tags
  like order ids and dates, but wouldn't catch a paraphrased fact (e.g.
  "next Monday" instead of an explicit date). A slot-extraction step (ask
  the LLM to extract facts as structured JSON from both replies, then
  compare) would be more robust.
- **Category-level breakdown** in the report is a first step toward
  knowing *where* the system is weakest (e.g. escalations/complaints
  scored lowest in test runs) — a real deployment would use this to decide
  which categories need a human-in-the-loop review before sending.

## How I used AI tools

Built with Claude (Anthropic) as a pair-programmer for scaffolding the
retrieval/generation/evaluation pipeline, drafting the templated dataset
generator, and writing this README — all reviewed and adjusted by hand,
and the evaluation design (which metrics, why, and how to validate them)
is the part I spent the most time reasoning through myself since it's what
this challenge weights heaviest.
