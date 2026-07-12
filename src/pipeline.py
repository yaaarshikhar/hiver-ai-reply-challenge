"""
pipeline.py

End-to-end run: load dataset -> build retriever -> for each held-out test
email, generate a suggested reply -> evaluate it -> write a per-response +
overall report.
"""
import json
import statistics
from pathlib import Path

from src.retriever import Retriever
from src.generator import generate_reply
from src.evaluator import evaluate_response


def load(path):
    with open(path) as f:
        return json.load(f)


def run(train_path="data/emails_dataset.json", test_path="data/test_set.json",
        out_path="reports/evaluation_report.json", mode=None):
    train = load(train_path)
    test = load(test_path)
    retriever = Retriever(train)

    per_response = []
    for row in test:
        reply, used_mode, retrieved = generate_reply(
            row["subject"], row["body"], retriever, k=3, mode=mode
        )
        scores = evaluate_response(
            subject=row["subject"],
            body=row["body"],
            tags=row.get("tags", {}),
            generated_reply=reply,
            reference_reply=row["reply"],
            retriever=retriever,
            mode=mode,
        )
        per_response.append({
            "id": row["id"],
            "category": row["category"],
            "subject": row["subject"],
            "incoming_email": row["body"],
            "reference_reply": row["reply"],
            "generated_reply": reply,
            "generation_mode": used_mode,
            "retrieved_example_ids": [ex["id"] for ex, _ in retrieved],
            **scores,
        })
        print(f"[{row['id']}] {row['category']:<20} composite={scores['composite_score']:.3f} "
              f"(judge={scores['llm_judge']['normalized_0_1']:.2f}, "
              f"sim={scores['semantic_similarity']:.2f}, "
              f"facts={scores['fact_coverage']:.2f})")

    composites = [r["composite_score"] for r in per_response]
    by_category = {}
    for r in per_response:
        by_category.setdefault(r["category"], []).append(r["composite_score"])
    category_avgs = {c: round(statistics.mean(v), 3) for c, v in by_category.items()}

    overall = {
        "n_responses": len(per_response),
        "overall_composite_score": round(statistics.mean(composites), 3),
        "min_score": round(min(composites), 3),
        "max_score": round(max(composites), 3),
        "stdev": round(statistics.pstdev(composites), 3) if len(composites) > 1 else 0.0,
        "category_averages": category_avgs,
        "generation_mode": per_response[0]["generation_mode"] if per_response else None,
    }

    report = {"overall": overall, "per_response": per_response}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== OVERALL ===")
    print(json.dumps(overall, indent=2))
    print(f"\nFull report written to {out_path}")
    return report


if __name__ == "__main__":
    run()
