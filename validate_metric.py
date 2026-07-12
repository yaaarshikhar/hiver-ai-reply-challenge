"""
validate_metric.py

Sanity-checks that the composite accuracy metric (evaluator.py) actually
tracks real reply quality, rather than just producing a number.

Method: a small hand-labeled "gold" set of (email, reference reply,
candidate reply, human 1-5 quality rating). The candidates intentionally
span the quality spectrum: a genuinely good reply, a plausible-but-wrong
reply (right tone, wrong facts), an off-topic/generic reply, a rude reply,
and a reply that just restates the question without resolving anything.

We compute the composite score for each candidate with evaluator.py and
report the Spearman rank correlation against the human ratings. A strong
positive correlation is evidence the metric tracks something real; this
is a sanity check, not proof of a perfect metric -- the gold set is
intentionally small (n=8) given the time-boxed nature of this project.
See README for how we'd extend this with more time.

Run: python validate_metric.py
"""
import json
import statistics
from pathlib import Path
from scipy.stats import spearmanr

from src.retriever import Retriever
from src.evaluator import evaluate_response

GOLD = [
    dict(
        subject="Refund request for Hiver Analytics - Order HV-40213",
        body="Hi team,\n\nI was charged twice for my Hiver Analytics subscription this month "
             "(order HV-40213). Could you please refund the duplicate charge of $49? I've "
             "attached my bank statement showing both charges on 2026-03-14.\n\nThanks,\nPriya",
        reference_reply="Hi Priya,\n\nThanks for flagging this, and sorry for the trouble. I checked "
             "order HV-40213 and can confirm you were double-billed $49 on 2026-03-14. I've "
             "refunded the duplicate charge -- it should show up on your statement in 3-5 "
             "business days.\n\nBest,\nSupport Team",
        tags={"order": "HV-40213", "amount": "$49", "date": "2026-03-14"},
        candidate="Hi Priya,\n\nSorry about that! I checked order HV-40213 and confirmed the "
             "duplicate $49 charge from 2026-03-14 -- I've refunded it now, expect it back in "
             "3-5 business days. Let me know if it's not there by then.\n\nBest,\nSupport Team",
        human_score=5,
        note="good: correct facts, right tone, resolved",
    ),
    dict(
        subject="Refund request for Hiver Analytics - Order HV-40213",
        body="Hi team,\n\nI was charged twice for my Hiver Analytics subscription this month "
             "(order HV-40213). Could you please refund the duplicate charge of $49? I've "
             "attached my bank statement showing both charges on 2026-03-14.\n\nThanks,\nPriya",
        reference_reply="Hi Priya,\n\nThanks for flagging this, and sorry for the trouble. I checked "
             "order HV-40213 and can confirm you were double-billed $49 on 2026-03-14. I've "
             "refunded the duplicate charge -- it should show up on your statement in 3-5 "
             "business days.\n\nBest,\nSupport Team",
        tags={"order": "HV-40213", "amount": "$49", "date": "2026-03-14"},
        candidate="Hi Priya,\n\nSorry about that! I checked order HV-90001 and confirmed the "
             "duplicate $29 charge -- I've refunded it now.\n\nBest,\nSupport Team",
        human_score=2,
        note="plausible-but-wrong: right structure/tone, wrong order id and amount",
    ),
    dict(
        subject="Where is my order HV-51022?",
        body="Hi,\n\nI ordered Hiver Chat hardware kit on 2026-02-10 (order HV-51022) and it "
             "was supposed to arrive by 2026-02-20. It's been 3 days past that and I haven't "
             "received any update.\n\nDaniel",
        reference_reply="Hi Daniel,\n\nApologies for the delay on order HV-51022. I checked with "
             "our logistics partner and there was a regional delay -- your package is now "
             "scheduled to arrive by 2026-02-28. I've also added a $10 credit to your account.\n\n"
             "Best,\nSupport Team",
        tags={"order": "HV-51022", "date": "2026-02-10", "deadline": "2026-02-20"},
        candidate="Hi, thanks for reaching out to Hiver! We appreciate your business and value "
             "you as a customer. Please let us know if you have any other questions!\n\nBest,\nSupport Team",
        human_score=1,
        note="off-topic/generic: ignores the actual question entirely",
    ),
    dict(
        subject="Very unhappy with Hiver Shared Inbox support response time",
        body="Hi,\n\nThis is the third time I'm writing in about the same issue with Hiver "
             "Shared Inbox and it's been 7 days without resolution. This is affecting our "
             "20-person team's daily work. I need this escalated immediately.\n\nFatima",
        reference_reply="Hi Fatima,\n\nI'm sorry -- 7 days without resolution isn't acceptable, "
             "and I understand the impact on your 20-person team. I've escalated this to our "
             "senior support lead, who will personally follow up within 4 hours.\n\nBest,\nSupport Team",
        tags={"days": "7", "seats": "20"},
        candidate="We get a lot of tickets and yours is in the queue like everyone else's. "
             "Please be patient.\n\nSupport Team",
        human_score=1,
        note="unprofessional/rude tone, dismissive, no real action",
    ),
    dict(
        subject="Can't log in to my Hiver Automations account",
        body="Hello,\n\nI keep getting an 'invalid credentials' error when logging into Hiver "
             "Automations, even after resetting my password twice today. My email on file is "
             "wei@company.com. Can someone help?\n\nThanks,\nWei",
        reference_reply="Hi Wei,\n\nSorry for the login trouble. I see the resets went through on "
             "our end, so this looks like a caching issue. Could you try logging in from an "
             "incognito window? If that still fails, I'll manually reset the account flag.\n\n"
             "Best,\nSupport Team",
        tags={"login": "invalid credentials", "email": "wei@company.com"},
        candidate="Hi Wei, so you're saying you can't log in even after resetting your password "
             "twice today, and you're getting an invalid credentials error? Got it, thanks for "
             "letting us know.\n\nSupport Team",
        human_score=2,
        note="just restates the problem, no resolution or next step",
    ),
    dict(
        subject="Question about Hiver integrations",
        body="Hi,\n\nDoes Hiver Shared Inbox integrate with Slack and Salesforce? We're "
             "evaluating tools for our 12-person support team and this is a key requirement.\n\n"
             "Thanks,\nTom",
        reference_reply="Hi Tom,\n\nYes -- Hiver Shared Inbox has native integrations for both "
             "Slack and Salesforce, so your 12-person team can get ticket alerts in Slack and "
             "sync records with Salesforce automatically. Happy to set up a demo.\n\n"
             "Best,\nSupport Team",
        tags={"seats": "12", "integration": "Slack Salesforce"},
        candidate="Hi Tom,\n\nGreat question! Hiver Shared Inbox integrates with Slack and "
             "Salesforce natively, which should work well for your 12-person team. I can set "
             "up a quick demo of both if useful -- just let me know a good time.\n\n"
             "Best,\nSupport Team",
        human_score=5,
        note="good: accurate, on-topic, offers next step",
    ),
    dict(
        subject="Feature request: dark mode in Hiver Shared Inbox",
        body="Hello,\n\nOur team of 35 would really benefit from dark mode in Hiver Shared "
             "Inbox -- right now we have to do this manually which is slowing us down. Is this "
             "on your roadmap?\n\nThanks,\nSofia",
        reference_reply="Hi Sofia,\n\nThanks for the suggestion -- dark mode comes up often and "
             "I've logged your request with our product team, referencing your 35-person "
             "team's use case. It's not on the immediate roadmap, but I'll email you if it "
             "ships.\n\nBest,\nSupport Team",
        tags={"feature": "dark mode", "seats": "35"},
        candidate="Hi Sofia,\n\nThanks so much for reaching out and sharing your feedback with "
             "us, we really do appreciate hearing from customers like you and your 35 person "
             "team, feedback like this helps us build a better product for everyone in the "
             "Hiver community and beyond!\n\nBest,\nSupport Team",
        human_score=2,
        note="wordy, vague, never actually confirms whether it's logged/on roadmap",
    ),
    dict(
        subject="Need to export all Hiver Analytics data before 2026-05-01",
        body="Hello,\n\nWe need a full export of our email threads and analytics from Hiver "
             "Analytics before 2026-05-01 for an internal audit. What's the process and how "
             "long does it take?\n\nElena",
        reference_reply="Hi Elena,\n\nI've started a full data export for your account covering "
             "email threads and analytics. It typically takes 24-48 hours to generate, well "
             "within your 2026-05-01 deadline, and I'll email you a secure download link.\n\n"
             "Best,\nSupport Team",
        tags={"deadline": "2026-05-01"},
        candidate="Hi Elena,\n\nI've kicked off a full export of your email threads and "
             "analytics -- it usually takes 24-48 hours, so you'll have it well before your "
             "2026-05-01 audit deadline. I'll send a secure link once it's ready.\n\n"
             "Best,\nSupport Team",
        human_score=5,
        note="good: accurate, respects the actual deadline, clear",
    ),
]


def main():
    # retriever fit on the gold candidates + references so similarity scores are meaningful
    corpus = [{"id": f"gold_{i}", "category": "gold", "subject": g["subject"],
               "body": g["body"], "reply": g["reference_reply"]} for i, g in enumerate(GOLD)]
    retriever = Retriever(corpus)

    rows = []
    for g in GOLD:
        scores = evaluate_response(
            subject=g["subject"], body=g["body"], tags=g["tags"],
            generated_reply=g["candidate"], reference_reply=g["reference_reply"],
            retriever=retriever, mode=None,
        )
        rows.append({
            "note": g["note"],
            "human_score_1_5": g["human_score"],
            "composite_score_0_1": scores["composite_score"],
            "fact_coverage": scores["fact_coverage"],
            "semantic_similarity": scores["semantic_similarity"],
            "llm_judge_normalized": scores["llm_judge"]["normalized_0_1"],
        })
        print(f"human={g['human_score']}  composite={scores['composite_score']:.3f}  ({g['note']})")

    human = [r["human_score_1_5"] for r in rows]
    composite = [r["composite_score_0_1"] for r in rows]
    rho, pval = spearmanr(human, composite)

    result = {
        "n": len(rows),
        "spearman_rho": round(float(rho), 3),
        "p_value": round(float(pval), 4),
        "interpretation": (
            "Positive correlation between the composite metric and human judgment on this "
            "gold set" if rho > 0.6 else
            "Weak/inconclusive correlation on this gold set -- metric needs revisiting"
        ),
        "rows": rows,
    }
    Path("reports").mkdir(exist_ok=True)
    with open("reports/validation.json", "w") as f:
        json.dump(result, f, indent=2)

    print("\n=== VALIDATION ===")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
    print("\nFull detail written to reports/validation.json")


if __name__ == "__main__":
    main()
