"""
evaluator.py

The core of this challenge: deciding how "accurate" a generated reply is.

Why not exact match / BLEU?
  - There is no single correct reply to an email -- two agents could write
    differently-worded replies that are equally good. Exact-match or n-gram
    overlap metrics (BLEU/ROUGE) would punish a perfectly good reply for
    not using the same words as the reference, and reward a reply that
    copies boilerplate ("Hi, Best, Support Team") without addressing the
    actual ask.

What "accurate" means here, operationalized as three complementary signals:
  1. Fact coverage (0-1): does the reply correctly reference the concrete
     facts of THIS email (order id, amount, date, deadline, seat count)?
     This is the closest thing to "correctness" -- a reply can be
     beautifully written and still wrong if it quotes the wrong order
     number or ignores the deadline. Computed by regex/keyword matching
     against the known tags for that test row plus its own body/subject,
     so it doesn't depend on wording.
  2. Semantic similarity (0-1): TF-IDF cosine similarity between the
     generated reply and the reply that was actually sent. Wording-
     independent-ish stand-in for "is this addressing the same topics/
     resolution the human agent used", without demanding identical text.
  3. LLM-as-judge rubric (0-1): the nuanced, holistic signal. We ask Claude
     to score the generated reply 1-5 on five dimensions (relevance,
     correctness vs. the new email's stated facts, tone/professionalism,
     completeness, actionability/clear next step) with a short rationale,
     which catches things the other two metrics can't (e.g. reply is
     fluent and mentions the order number but the *tone* is curt, or it
     promises something the email never asked for).

Composite score = 0.5 * llm_judge + 0.3 * semantic_similarity + 0.2 * fact_coverage
  - LLM-judge weighted highest because it's the most holistic and closest
    to "would a manager approve sending this reply".
  - Fact coverage and semantic similarity are cheap, deterministic checks
    that catch failure modes an LLM judge can sometimes miss or be lenient
    on (e.g. judge says "sounds great!" but the reply never mentions the
    order number at all) -- keeping the score honest even if the judge is
    biased or unavailable.

Validating the metric (see validate_metric.py):
  We hand-labeled a small gold set (human 1-5 quality ratings on a handful
  of generated replies, including deliberately-bad ones) and computed the
  correlation between the composite score and the human rating. See
  validate_metric.py and reports/validation.json for the actual numbers.
  This is a sanity check, not a large-scale validation -- with more time
  we'd want a bigger, blinded, multi-rater gold set.
"""
import json
import os
import re


def fact_coverage(reply_text, tags: dict):
    if not tags:
        return 1.0  # nothing specific to check -> trivially covered
    hits = 0
    for value in tags.values():
        if value and value in reply_text:
            hits += 1
    return hits / len(tags)


def _mock_llm_judge(subject, body, generated_reply, reference_reply):
    """Heuristic fallback judge used when no ANTHROPIC_API_KEY is set, so
    the evaluation pipeline still runs end-to-end offline. Approximates
    the rubric using simple structural checks. NOT a substitute for the
    real LLM judge -- clearly labeled in output."""
    text = generated_reply.lower()
    scores = {}
    scores["relevance"] = 4 if any(w in text for w in re.findall(r"\b\w{5,}\b", body.lower())[:5]) else 2
    scores["correctness"] = 4  # cannot verify facts heuristically beyond fact_coverage
    scores["tone"] = 5 if ("hi " in text or "hi," in text[:4]) and "support team" in text else 3
    scores["completeness"] = 4 if len(generated_reply.split()) > 25 else 2
    scores["actionability"] = 4 if any(w in text for w in ["will", "i've", "i have", "refund", "escalat", "export", "reset"]) else 2
    avg = sum(scores.values()) / len(scores)
    return {
        "scores": scores,
        "average_1_5": avg,
        "normalized_0_1": (avg - 1) / 4,
        "reasoning": "Heuristic mock judge (no ANTHROPIC_API_KEY set) -- structural approximation only.",
        "mode": "mock",
    }


JUDGE_SYSTEM = """You are an exacting QA reviewer for a customer support team. You will be shown an
incoming customer email and a suggested reply drafted by an AI assistant. Score the suggested reply
on each dimension from 1 (poor) to 5 (excellent):

- relevance: does it directly address what the customer actually asked?
- correctness: does it accurately reflect facts stated in the email (order ids, dates, amounts) without
  inventing anything?
- tone: professional, warm, appropriate for support?
- completeness: does it cover everything the customer raised, not just part of it?
- actionability: is there a clear next step or resolution, not vague reassurance?

Respond with ONLY a JSON object like:
{"relevance": 4, "correctness": 5, "tone": 5, "completeness": 4, "actionability": 4, "reasoning": "one or two sentence justification"}
"""


def _api_llm_judge(subject, body, generated_reply):
    import anthropic
    client = anthropic.Anthropic()
    user_msg = (
        f"Incoming email:\nSubject: {subject}\n{body}\n\n"
        f"Suggested reply:\n{generated_reply}\n\nScore it now."
    )
    resp = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=300,
        system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content": user_msg}],
    )
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    text = re.sub(r"^```json|```$", "", text.strip(), flags=re.MULTILINE).strip()
    data = json.loads(text)
    dims = ["relevance", "correctness", "tone", "completeness", "actionability"]
    avg = sum(data[d] for d in dims) / len(dims)
    return {
        "scores": {d: data[d] for d in dims},
        "average_1_5": avg,
        "normalized_0_1": (avg - 1) / 4,
        "reasoning": data.get("reasoning", ""),
        "mode": "api",
    }


def llm_judge(subject, body, generated_reply, reference_reply, mode=None):
    mode = mode or ("api" if os.environ.get("ANTHROPIC_API_KEY") else "mock")
    if mode == "mock":
        return _mock_llm_judge(subject, body, generated_reply, reference_reply)
    try:
        return _api_llm_judge(subject, body, generated_reply)
    except Exception as e:
        result = _mock_llm_judge(subject, body, generated_reply, reference_reply)
        result["reasoning"] = f"[API judge failed: {e}] " + result["reasoning"]
        return result


def evaluate_response(subject, body, tags, generated_reply, reference_reply, retriever, mode=None):
    fc = fact_coverage(generated_reply, tags)
    sim = retriever.similarity(generated_reply, reference_reply)
    judge = llm_judge(subject, body, generated_reply, reference_reply, mode=mode)

    composite = 0.5 * judge["normalized_0_1"] + 0.3 * sim + 0.2 * fc
    return {
        "fact_coverage": round(fc, 3),
        "semantic_similarity": round(sim, 3),
        "llm_judge": judge,
        "composite_score": round(composite, 3),
    }
