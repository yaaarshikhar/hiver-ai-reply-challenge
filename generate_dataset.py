"""
generate_dataset.py

Builds the dataset of (incoming email -> reply that was actually sent) pairs
used by the reply generator and evaluator.

Why synthetic-templated instead of scraped?
- Real support-ticket corpora (e.g. Zendesk/Gmail exports) are not publicly
  shareable due to PII, so a public repo can't legally ship them.
- Fully hand-written examples don't scale to a size that lets retrieval (RAG)
  and evaluation be meaningfully tested.
- A templated generator gives us: (a) full control & transparency over what
  "good" looks like, (b) reproducibility (anyone can re-run this script and
  get the same dataset), (c) enough volume + variation (product, customer
  name, order id, tone) to make retrieval non-trivial, while (d) staying
  representative of what a shared-inbox tool like Hiver actually triages:
  billing, shipping, account access, bugs, cancellations, escalations,
  feature requests, and general questions.

Each row = {id, category, subject, body, reply, tags}
`tags` lists key facts (order id, deadline, amount, policy) the reply must
address -- used later by the evaluator's fact-coverage metric.

Run:  python generate_dataset.py
Output: data/emails_dataset.json (train split) and data/test_set.json (held out)
"""
import json
import random
from pathlib import Path

random.seed(7)

PRODUCTS = ["Hiver Shared Inbox", "Hiver Analytics", "Hiver Automations", "Hiver Chat"]
NAMES = ["Priya", "Daniel", "Wei", "Fatima", "Marco", "Aisha", "Tom", "Sofia", "Raj", "Elena"]
ORDER_PREFIX = "HV"

def oid():
    return f"{ORDER_PREFIX}-{random.randint(10000, 99999)}"

# Each template: category, subject template, body template, reply template, tag fields used
TEMPLATES = [
    dict(
        category="billing_refund",
        subject="Refund request for {product} - Order {order}",
        body=(
            "Hi team,\n\nI was charged twice for my {product} subscription this month "
            "(order {order}). Could you please refund the duplicate charge of ${amount}? "
            "I've attached my bank statement showing both charges on {date}.\n\nThanks,\n{name}"
        ),
        reply=(
            "Hi {name},\n\nThanks for flagging this, and sorry for the trouble. I checked "
            "order {order} and can confirm you were double-billed ${amount} on {date}. "
            "I've refunded the duplicate charge -- it should show up on your statement in "
            "3-5 business days. Let me know if it doesn't land by then.\n\nBest,\nSupport Team"
        ),
        tags=["order", "amount", "date", "refund"],
    ),
    dict(
        category="billing_upgrade",
        subject="Question about upgrading my {product} plan",
        body=(
            "Hello,\n\nWe're currently on the Pro plan for {product} and want to move to "
            "Enterprise for our team of {seats} people. What's the price difference and can "
            "we prorate the current billing cycle?\n\nRegards,\n{name}"
        ),
        reply=(
            "Hi {name},\n\nHappy to help you move to Enterprise. For {seats} seats, Enterprise "
            "is billed per seat/month and any upgrade is prorated automatically -- you'll only "
            "pay the difference for the remaining days in this cycle. I've sent a plan "
            "comparison to your inbox; reply here once you're ready and I'll process the "
            "upgrade same day.\n\nBest,\nSupport Team"
        ),
        tags=["seats", "prorate", "upgrade"],
    ),
    dict(
        category="shipping_delivery",
        subject="Where is my order {order}?",
        body=(
            "Hi,\n\nI ordered {product} hardware kit on {date} (order {order}) and it was "
            "supposed to arrive by {deadline}. It's been 3 days past that and I haven't "
            "received any update.\n\n{name}"
        ),
        reply=(
            "Hi {name},\n\nApologies for the delay on order {order}. I checked with our "
            "logistics partner and there was a regional delay -- your package is now "
            "scheduled to arrive by {deadline_new}. I've also added a $10 credit to your "
            "account for the inconvenience. You'll get a tracking update by email today.\n\n"
            "Best,\nSupport Team"
        ),
        tags=["order", "deadline", "date"],
    ),
    dict(
        category="account_access",
        subject="Can't log in to my {product} account",
        body=(
            "Hello,\n\nI keep getting an 'invalid credentials' error when logging into "
            "{product}, even after resetting my password twice today. My email on file is "
            "{name_lower}@company.com. Can someone help?\n\nThanks,\n{name}"
        ),
        reply=(
            "Hi {name},\n\nSorry for the login trouble. I see the resets went through on our "
            "end, so this looks like a caching issue on {product}'s side. Could you try "
            "logging in from an incognito window? If that still fails, I'll manually reset "
            "the account flag and send you a fresh temporary password within the hour.\n\n"
            "Best,\nSupport Team"
        ),
        tags=["login", "reset", "email"],
    ),
    dict(
        category="bug_report",
        subject="{product} automation rule stopped working",
        body=(
            "Hi team,\n\nOur auto-assignment rule in {product} was working fine until "
            "yesterday, but since {date} incoming emails aren't being routed to the right "
            "agent anymore. This is affecting our whole {seats}-person team.\n\n{name}"
        ),
        reply=(
            "Hi {name},\n\nThanks for the detailed report -- I can confirm there was a brief "
            "issue with the automation engine starting {date} that affected rule routing for "
            "some accounts, including yours. Our engineering team has since fixed it and "
            "confirmed your rules are routing correctly again. Could you double check on your "
            "end and let us know if anything's still off for your {seats}-person team?\n\n"
            "Best,\nSupport Team"
        ),
        tags=["date", "seats", "automation"],
    ),
    dict(
        category="cancellation",
        subject="I want to cancel my {product} subscription",
        body=(
            "Hi,\n\nWe've decided to cancel our {product} subscription (order {order}) "
            "effective end of this billing cycle. Please confirm cancellation and let me "
            "know if there's anything else I need to do.\n\nRegards,\n{name}"
        ),
        reply=(
            "Hi {name},\n\nSorry to see you go. I've scheduled the cancellation for order "
            "{order} to take effect at the end of your current billing cycle, so you'll "
            "keep access until then and won't be charged again. If you change your mind "
            "before then, just reply here and I can reverse it. Would you mind sharing why "
            "you're leaving, so we can improve?\n\nBest,\nSupport Team"
        ),
        tags=["order", "cancellation"],
    ),
    dict(
        category="feature_request",
        subject="Feature request: {feature} in {product}",
        body=(
            "Hello,\n\nOur team of {seats} would really benefit from {feature} in "
            "{product} -- right now we have to do this manually which is slowing us down. "
            "Is this on your roadmap?\n\nThanks,\n{name}"
        ),
        reply=(
            "Hi {name},\n\nThanks for the suggestion -- {feature} comes up often and I've "
            "logged your request with our product team, referencing your {seats}-person "
            "team's use case. It's not on the immediate roadmap, but I'll email you directly "
            "if it ships. In the meantime, a workaround some customers use is combining "
            "existing automation rules to approximate this.\n\nBest,\nSupport Team"
        ),
        tags=["feature", "seats", "roadmap"],
    ),
    dict(
        category="escalation_complaint",
        subject="Very unhappy with {product} support response time",
        body=(
            "Hi,\n\nThis is the third time I'm writing in about the same issue with "
            "{product} and it's been {days} days without resolution. This is affecting our "
            "{seats}-person team's daily work. I need this escalated immediately.\n\n{name}"
        ),
        reply=(
            "Hi {name},\n\nI'm sorry -- {days} days without resolution isn't acceptable, and "
            "I understand the impact on your {seats}-person team. I've escalated this to our "
            "senior support lead, who will personally follow up within 4 hours with a fix or a "
            "clear timeline. I'm also flagging the delay internally so this doesn't happen "
            "again.\n\nBest,\nSupport Team"
        ),
        tags=["days", "seats", "escalation"],
    ),
    dict(
        category="general_inquiry",
        subject="Question about {product} integrations",
        body=(
            "Hi,\n\nDoes {product} integrate with Slack and Salesforce? We're evaluating "
            "tools for our {seats}-person support team and this is a key requirement.\n\n"
            "Thanks,\n{name}"
        ),
        reply=(
            "Hi {name},\n\nYes -- {product} has native integrations for both Slack and "
            "Salesforce, so your {seats}-person team can get ticket alerts in Slack and sync "
            "customer records with Salesforce automatically. I'd be happy to set up a quick "
            "demo of both if that helps with your evaluation.\n\nBest,\nSupport Team"
        ),
        tags=["seats", "integration"],
    ),
    dict(
        category="data_export",
        subject="Need to export all {product} data before {deadline}",
        body=(
            "Hello,\n\nWe need a full export of our email threads and analytics from "
            "{product} before {deadline} for an internal audit. What's the process and how "
            "long does it take?\n\n{name}"
        ),
        reply=(
            "Hi {name},\n\nI've started a full data export for your account covering email "
            "threads and analytics. It typically takes 24-48 hours to generate, well within "
            "your {deadline} deadline, and I'll email you a secure download link as soon as "
            "it's ready.\n\nBest,\nSupport Team"
        ),
        tags=["deadline", "export"],
    ),
]

FEATURES = ["bulk email scheduling", "AI-suggested tags", "custom SLA timers", "dark mode", "shared drafts"]

def fill(t):
    name = random.choice(NAMES)
    ctx = dict(
        product=random.choice(PRODUCTS),
        name=name,
        name_lower=name.lower(),
        order=oid(),
        amount=random.choice([19, 29, 49, 99, 149]),
        date=f"2026-0{random.randint(1,6)}-{random.randint(10,28)}",
        deadline=f"2026-0{random.randint(1,6)}-{random.randint(1,9)}",
        deadline_new=f"2026-0{random.randint(1,6)}-{random.randint(10,20)}",
        seats=random.choice([5, 12, 20, 35, 50]),
        days=random.choice([4, 5, 7, 10]),
        feature=random.choice(FEATURES),
    )
    return {
        "category": t["category"],
        "subject": t["subject"].format(**ctx),
        "body": t["body"].format(**ctx),
        "reply": t["reply"].format(**ctx),
        "tags": {k: str(ctx[k]) for k in t["tags"] if k in ctx},
    }

def build(n_per_template=6):
    rows = []
    rid = 1
    for t in TEMPLATES:
        for _ in range(n_per_template):
            row = fill(t)
            row["id"] = f"E{rid:03d}"
            rid += 1
            rows.append(row)
    random.shuffle(rows)
    return rows

if __name__ == "__main__":
    rows = build(n_per_template=6)  # 10 templates * 6 = 60 emails
    n_test = 15
    test_rows = rows[:n_test]
    train_rows = rows[n_test:]

    Path("data").mkdir(exist_ok=True)
    with open("data/emails_dataset.json", "w") as f:
        json.dump(train_rows, f, indent=2)
    with open("data/test_set.json", "w") as f:
        json.dump(test_rows, f, indent=2)

    print(f"Wrote {len(train_rows)} training/retrieval emails -> data/emails_dataset.json")
    print(f"Wrote {len(test_rows)} held-out test emails -> data/test_set.json")
