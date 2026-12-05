"""Ingest gov_myscheme_data.csv into SchemeWise AI's normalized real_schemes.csv."""
import re
import sys
from datetime import date
from pathlib import Path
import pandas as pd

from .extract_eligibility import clean_myscheme_text, extract_structured_fields
from .schema import REQUIRED_COLUMNS

CATEGORY_RULES = [
    ("Agriculture & Rural", r"\b(?:agricultur|farm|farmer|kisan|crop|irrigation|dairy|fisheries|livestock|animal\s+husbandry|rural|seed|fertilizer)\b"),
    ("Education & Scholarships", r"\b(?:scholarship|fellowship|student|education|school|college|university|tuition|matric|phd|research\s+grant)\b"),
    ("Women & Child", r"\b(?:women|woman|girl|mahila|widow|maternity|pregnant|child|anganwadi|bride|marriage\s+assistance)\b"),
    ("Health & Wellness", r"\b(?:health|medical|hospital|treatment|disease|arogya|ayushman|nutrition|disability|disabled|handicapped|divyang)\b"),
    ("Business & Entrepreneurship", r"\b(?:msme|entrepreneur|startup|enterprise|industry|industrial|business|capital\s+investment|handloom|khadi|artisan|weaver|export)\b"),
    ("Skills & Employment", r"\b(?:skill|training|employment|unemployed|apprentice|livelihood|placement|vocational|worker|labour|construction|shramik)\b"),
    ("Housing & Infrastructure", r"\b(?:housing|awas|house|shelter|home\s+loan|sanitation|toilet|water\s+supply|solar|electricity)\b"),
    ("Social Welfare & Pension", r"\b(?:pension|senior\s+citizen|old\s+age|social\s+security|bpl|destitute|welfare|ration|food\s+security|scheduled\s+caste|scheduled\s+tribe)\b"),
    ("Science & Innovation", r"\b(?:science|technology|innovation|patent|r&d|research\s+and\s+development|aicte|dst|biotech)\b"),
    ("Banking & Financial", r"\b(?:insurance|bima|credit|interest\s+subvention|microfinance|bank|mudra|subsidy|loan)\b"),
]


def classify_category(name: str, tags: str, desc: str) -> str:
    haystack = f"{tags} {name} {desc[:300]}".lower()
    for cat, pat in CATEGORY_RULES:
        if re.search(pat, haystack, re.I):
            return cat
    return "General Welfare"


def clean_url(url: str) -> str:
    s = str(url or "").strip()
    if not s:
        return ""
    s = s.split()[0]
    return s


def ingest(input_csv: Path, output_csv: Path, verified_date: str | None = None) -> pd.DataFrame:
    raw = pd.read_csv(input_csv).fillna("")
    vdate = verified_date or date.today().isoformat()

    records = []
    for _, row in raw.iterrows():
        level = str(row.get("Level", "")).strip()
        is_central = level.lower().startswith("central")
        scheme_type = "Central" if is_central else "State"
        nodal = str(row.get("State / UT / Ministry", "")).strip()
        state = "All India" if is_central else nodal
        ministry = nodal if is_central else f"Government of {nodal}"

        name = clean_myscheme_text(row.get("Scheme Name", ""))
        tags = clean_myscheme_text(row.get("Tags / Categories", ""))
        desc = clean_myscheme_text(row.get("Description", ""))
        elig_raw = row.get("Eligibility Criteria", "") or row.get("Eligibility (General)", "")
        elig_text = clean_myscheme_text(elig_raw)
        benefits = clean_myscheme_text(row.get("Benefits", ""))
        exclusions = clean_myscheme_text(row.get("Exclusions / Ineligibility", ""))
        documents = clean_myscheme_text(row.get("Documents Required", ""))
        app_process = clean_myscheme_text(row.get("Application Process", ""))
        app_mode = str(row.get("Application Mode", "")).strip()

        extracted = extract_structured_fields(elig_text, name, tags)
        category = classify_category(name, tags, desc)

        rec = {
            "scheme_id": str(row.get("Scheme Slug", "")).strip(),
            "scheme_name": name,
            "scheme_type": scheme_type,
            "state": state,
            "category": category,
            "ministry": ministry,
            "benefits": benefits,
            "eligibility_text": elig_text,
            "min_age": extracted["min_age"],
            "max_age": extracted["max_age"],
            "income_limit": extracted["income_limit"],
            "gender": extracted["gender"],
            "caste_category": extracted["caste_category"],
            "occupation": extracted["occupation"],
            "education": extracted["education"],
            "official_url": clean_url(row.get("Official Link", "")),
            "source_url": clean_url(row.get("MyScheme URL", "")),
            "last_verified": vdate,
            # Enriched metadata columns preserved for the UI
            "tags": tags,
            "application_mode": app_mode,
            "description": desc,
            "exclusions": exclusions,
            "documents_required": documents,
            "application_process": app_process,
        }
        records.append(rec)

    out_df = pd.DataFrame(records)
    # Ensure required columns come first
    extra_cols = [c for c in out_df.columns if c not in REQUIRED_COLUMNS]
    out_df = out_df[REQUIRED_COLUMNS + extra_cols]
    out_df = out_df.drop_duplicates(subset=["scheme_id"]).reset_index(drop=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    return out_df


def main():
    in_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/gov_myscheme_data.csv")
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/real_schemes.csv")
    df = ingest(in_path, out_path, verified_date="2026-12-01")
    print(f"Ingested {len(df)} schemes -> {out_path}")
    print("Scheme types:", df["scheme_type"].value_counts().to_dict())
    print("Categories:", df["category"].value_counts().to_dict())
    for col in ["min_age", "max_age", "income_limit", "gender", "caste_category", "occupation", "education"]:
        non_empty = int((df[col].astype(str).str.strip() != "").sum())
        print(f"  {col}: {non_empty}/{len(df)} populated ({non_empty / len(df) * 100:.1f}%)")


if __name__ == "__main__":
    main()
