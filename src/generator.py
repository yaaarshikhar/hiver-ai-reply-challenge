"""
generator.py

Given a new incoming email, produces a suggested reply using a generative
LLM (Claude), grounded in the dataset via retrieval-augmented few-shot
prompting.

Why RAG + few-shot instead of fine-tuning?
  - Dataset is small (60 examples) -- nowhere near enough to fine-tune an
    LLM safely; fine-tuning on 60 rows would overfit to template artifacts.
  - Few-shot + retrieval lets us ground every generation in the *most
    relevant* past tickets (not a random sample), which mirrors how an
    agent actually writes a reply: "what did we say last time this
    happened?"
  - It's instantly updatable -- add one row to the dataset and every future
    generation can use it, no retraining needed. This matches a real
    shared-inbox product where new resolved tickets accumulate daily.
  - Trade-off: quality is capped by retrieval quality and prompt length: if
    the top-k retrieved examples are a bad match, the LLM has less to
    ground on. We mitigate by retrieving k=3 and always including the
    category label to help the model orient even on an imperfect match.

Two modes:
  - "api": calls the Anthropic Messages API (requires ANTHROPIC_API_KEY).
  - "mock": no network/key needed. Adapts the single nearest-neighbor
    reply with light templating so the whole pipeline still runs
    end-to-end for grading/demo purposes without a key. Clearly logged as
    mock output.
"""
import os
import re


SYSTEM_PROMPT = """You are a customer-support agent for Hiver, a shared-inbox tool built on Gmail.
You will be shown several past emails and the replies that were actually sent for similar tickets,
followed by a brand-new incoming email. Write ONE reply to the new email.

Rules:
- Match the tone and structure of the example replies (professional, warm, concise).
- Address every concrete thing the customer asked (order numbers, dates, amounts, deadlines, etc.)
  using the details actually present in the NEW email, not the examples.
- Do not invent facts (e.g. do not make up a refund amount not stated in the new email).
- Sign off as "Support Team".
- Output ONLY the reply text, no preamble, no explanation."""


def build_prompt(new_subject, new_body, examples):
    blocks = []
    for i, (ex, sim) in enumerate(examples, 1):
        blocks.append(
            f"--- Example {i} (category: {ex['category']}) ---\n"
            f"Subject: {ex['subject']}\nEmail:\n{ex['body']}\n\nReply that was sent:\n{ex['reply']}\n"
        )
    examples_block = "\n".join(blocks)
    user_msg = (
        f"{examples_block}\n"
        f"--- New incoming email ---\n"
        f"Subject: {new_subject}\nEmail:\n{new_body}\n\n"
        f"Write the reply now."
    )
    return user_msg


def _mock_generate(new_subject, new_body, examples):
    """Offline fallback: adapt the nearest example's reply by swapping in
    details detected in the new email (name after 'Hi'/sign-off, order ids,
    dollar amounts, dates). Clearly a heuristic, not a real generation --
    used only so the pipeline runs without an API key."""
    best_reply = examples[0][0]["reply"]
    # try to find a name at the end of the new email
    name_match = re.search(r"\n\s*([A-Z][a-z]+)\s*$", new_body.strip())
    new_name = name_match.group(1) if name_match else "there"
    adapted = re.sub(r"^Hi \w+,", f"Hi {new_name},", best_reply)

    for pattern in [r"\bHV-\d{5}\b", r"\$\d+\b", r"\b20\d{2}-\d{2}-\d{1,2}\b"]:
        new_matches = re.findall(pattern, new_body)
        old_matches = re.findall(pattern, adapted)
        for old, new in zip(old_matches, new_matches):
            adapted = adapted.replace(old, new, 1)
    return adapted


def generate_reply(new_subject, new_body, retriever, k=3, mode=None):
    """Returns (reply_text, mode_used, retrieved_examples)."""
    examples = retriever.top_k(new_subject, new_body, k=k)
    mode = mode or ("api" if os.environ.get("ANTHROPIC_API_KEY") else "mock")

    if mode == "mock":
        return _mock_generate(new_subject, new_body, examples), "mock", examples

    # API mode
    import anthropic
    client = anthropic.Anthropic()
    user_msg = build_prompt(new_subject, new_body, examples)
    resp = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=500,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    )
    text = "".join(block.text for block in resp.content if block.type == "text").strip()
    return text, "api", examples
