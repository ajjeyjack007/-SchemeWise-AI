"""Evaluate top-k retrieval against manually verified expected scheme IDs."""
import sys
import pandas as pd
from .recommender import build_tfidf_index, load_schemes, recommend


def main(profile_file):
    schemes = load_schemes("data/real_schemes.csv")
    tfidf_index = build_tfidf_index(schemes)
    profiles = pd.read_csv(profile_file, comment="#").fillna("")
    if profiles.empty:
        print("No evaluation profiles found.")
        return

    hits_5 = 0
    hits_10 = 0
    total_expected = 0
    reciprocal_ranks = []

    for _, row in profiles.iterrows():
        p = {
            k: row.get(k, "")
            for k in ["age", "state", "annual_income", "gender", "caste_category", "occupation", "education"]
        }
        for k in ["age", "annual_income"]:
            p[k] = float(p[k]) if str(p[k]).strip() else 0
        query = str(row.get("query", ""))
        results = recommend(schemes, p, query=query, tfidf_index=tfidf_index)
        expected = {x.strip() for x in str(row.get("expected_scheme_ids", "")).split("|") if x.strip()}
        total_expected += len(expected)
        ranked = results.scheme_id.astype(str).tolist() if not results.empty else []

        hits_5 += len([x for x in ranked[:5] if x in expected])
        hits_10 += len([x for x in ranked[:10] if x in expected])
        ranks = [ranked.index(x) + 1 for x in expected if x in ranked]
        reciprocal_ranks.append(1 / min(ranks) if ranks else 0)

    precision_at_5 = hits_5 / max(1, min(total_expected, 5 * len(profiles)))
    recall_at_5 = hits_5 / max(1, total_expected)
    recall_at_10 = hits_10 / max(1, total_expected)
    mrr = sum(reciprocal_ranks) / max(1, len(reciprocal_ranks))

    print(f"Profiles evaluated: {len(profiles)}")
    print(f"Precision@5 (micro-style): {precision_at_5:.3f}")
    print(f"Recall@5: {recall_at_5:.3f}")
    print(f"Recall@10: {recall_at_10:.3f}")
    print(f"Mean Reciprocal Rank: {mrr:.3f}")
    print("Use only manually verified real scheme labels. These are retrieval metrics, not classifier accuracy.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/evaluation_profiles.csv")
