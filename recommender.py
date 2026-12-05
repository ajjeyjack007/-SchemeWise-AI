from pathlib import Path
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .schema import REQUIRED_COLUMNS, NUMERIC_COLUMNS


def load_schemes(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p} does not exist. See README.md to create the real dataset.")
    df = pd.read_csv(p).fillna("")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    for c in NUMERIC_COLUMNS:
        df[c] = pd.to_numeric(df[c].replace("", pd.NA), errors="coerce")
    for c in ["scheme_type", "state"]:
        df[c] = df[c].astype(str).str.strip()
    return df.reset_index(drop=True)


def _corpus_series(df: pd.DataFrame) -> pd.Series:
    tags = df["tags"].fillna("") if "tags" in df.columns else ""
    return (
        df["scheme_name"].fillna("").astype(str)
        + " "
        + df["scheme_name"].fillna("").astype(str)
        + " "
        + pd.Series(tags, index=df.index).astype(str)
        + " "
        + df["category"].fillna("").astype(str)
        + " "
        + df["eligibility_text"].fillna("").astype(str)
        + " "
        + df["benefits"].fillna("").astype(str)
    )


def build_tfidf_index(df: pd.DataFrame):
    """Pre-fit TF-IDF matrix over the dataset for fast interactive recommendations."""
    if df.empty:
        return None
    corpus = _corpus_series(df).tolist()
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=12000)
    matrix = vec.fit_transform(corpus)
    return vec, matrix


def _tokens(value):
    if value is None:
        return []
    s = str(value).strip()
    if not s or s.lower() in {"any", "all", "not specified", "prefer not to say"}:
        return []
    return [x.strip().lower() for x in re.split(r"[|,;/]", s) if x.strip()]


def _criterion(value, allowed):
    vals = _tokens(value)
    if not vals:
        return "unknown"
    if "any" in vals or "all" in vals:
        return "match"
    return "match" if str(allowed).strip().lower() in vals else "mismatch"


def recommend(
    df,
    profile,
    scheme_type="Both",
    query="",
    category="All",
    application_mode="All",
    tfidf_index=None,
):
    if df.empty:
        return pd.DataFrame()

    work = df.copy()
    if scheme_type != "Both":
        work = work[work["scheme_type"].str.lower() == scheme_type.lower()]

    if category and category != "All":
        work = work[work["category"].astype(str).str.lower() == category.lower()]

    if application_mode and application_mode != "All" and "application_mode" in work.columns:
        work = work[work["application_mode"].astype(str).str.contains(application_mode, case=False, na=False)]

    # State schemes apply only to their named state; Central schemes are national.
    applicable = (work["scheme_type"].str.lower() == "central") | (
        work["state"].str.lower().isin([str(profile["state"]).lower(), "all india", "all states"])
    )
    work = work[applicable].copy()
    if work.empty:
        return pd.DataFrame()

    profile_parts = [
        str(profile.get(k, ""))
        for k in ["occupation", "education", "state", "gender", "caste_category"]
        if str(profile.get(k, "")).lower() not in {"", "prefer not to say", "not specified"}
    ]
    clean_query = str(query or "").strip()
    if clean_query:
        # Repeat query terms so explicit search intent carries strong weight in TF-IDF
        profile_parts.extend([clean_query] * 3)

    profile_text = " ".join(profile_parts).strip()

    if not profile_text:
        sims = [0.0] * len(work)
    elif tfidf_index is not None:
        vec, full_matrix = tfidf_index
        try:
            q_vec = vec.transform([profile_text])
            sub_matrix = full_matrix[work.index.to_numpy()]
            sims = cosine_similarity(q_vec, sub_matrix).flatten()
        except ValueError:
            sims = [0.0] * len(work)
    else:
        corpus = _corpus_series(work).tolist()
        try:
            vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=12000)
            matrix = vec.fit_transform(corpus + [profile_text])
            sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
        except ValueError:
            sims = [0.0] * len(work)

    # Optional keyword substring filter/boost when user enters a search query
    query_tokens = [t.lower() for t in re.findall(r"\w+", clean_query) if len(t) >= 2]

    rows = []
    for (_, r), sim in zip(work.iterrows(), sims):
        checks = {}
        has_min = pd.notna(r.min_age)
        has_max = pd.notna(r.max_age)
        if has_min or has_max:
            ok_min = (not has_min) or (profile["age"] >= r.min_age)
            ok_max = (not has_max) or (profile["age"] <= r.max_age)
            checks["Age"] = "match" if (ok_min and ok_max) else "mismatch"
        else:
            checks["Age"] = "unknown"

        if pd.notna(r.income_limit):
            checks["Income"] = "match" if profile["annual_income"] <= r.income_limit else "mismatch"
        else:
            checks["Income"] = "unknown"

        for field, pkey in [
            ("Gender", "gender"),
            ("Category", "caste_category"),
            ("Occupation", "occupation"),
            ("Education", "education"),
        ]:
            pval = profile.get(pkey, "")
            if str(pval).lower() in {"", "prefer not to say", "not specified"}:
                checks[field] = "unknown"
            else:
                checks[field] = _criterion(r.get(pkey, ""), pval)

        matched = [k for k, v in checks.items() if v == "match"]
        mismatched = [k for k, v in checks.items() if v == "mismatch"]
        unknown = [k for k, v in checks.items() if v == "unknown"]

        keyword_bonus = 0.0
        if query_tokens:
            hay = f"{r.get('scheme_name', '')} {r.get('tags', '')} {r.get('category', '')} {r.get('eligibility_text', '')}".lower()
            hit_ratio = sum(1 for t in query_tokens if t in hay) / len(query_tokens)
            keyword_bonus = hit_ratio * 20.0

        # A hard contradiction makes the scheme a low-ranked result, never a claim of ineligibility.
        base = (len(matched) / max(1, len(checks))) * 70
        score = max(0.0, min(100.0, base + float(sim) * 30.0 + keyword_bonus - len(mismatched) * 18))

        status = (
            "Potential match — verify official rules"
            if not mismatched and not unknown
            else ("Needs verification" if not mismatched else "Possible mismatch — review conditions")
        )
        rows.append(
            {
                **r.to_dict(),
                "match_score": round(score, 1),
                "text_similarity": round(float(sim), 3),
                "status": status,
                "matched": ", ".join(matched),
                "not_matched": ", ".join(mismatched),
                "unknown": ", ".join(unknown),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["match_score", "text_similarity"], ascending=[False, False])
        .reset_index(drop=True)
    )
