"""Transparent baseline extractor for eligibility criteria.

Regex and keyword rules produce structured suggestions for ranking and manual
verification; blank values mean unknown/not extracted rather than unrestricted.
"""
import re
import sys
import pandas as pd

NO_AGE_LIMIT_RE = re.compile(
    r"\bno\s+age\s+limit\b|\birrespective\s+of\b[^.]{0,40}\bage\b", re.I
)
NO_INCOME_LIMIT_RE = re.compile(
    r"\bno\s+income\s+limit\b|\birrespective\s+of\b[^.]{0,50}\bincome\b", re.I
)

AGE_RANGE_PATTERNS = [
    re.compile(
        r"(?:age(?:d)?(?:\s+limit)?(?:\s+of|\s+is|\s+must\s+be|\s+should\s+be)?|"
        r"between(?:\s+the)?\s+ages?(?:\s+of)?|age\s+group(?:\s+of)?)\s*:?\s*"
        r"(\d{1,2})\s*(?:to|-|–|and)\s*(\d{1,2})\s*(?:years)?",
        re.I,
    ),
    re.compile(r"\b(\d{1,2})\s*(?:to|-|–)\s*(\d{1,2})\s*years\s*(?:of\s+age|old)\b", re.I),
]

MIN_AGE_PATTERNS = [
    re.compile(r"(?:minimum|min\.?)\s+age\b[^.;\n]{0,35}?\b(\d{1,2})\s*(?:years)?\b", re.I),
    re.compile(
        r"\bage\b[^.;\n]{0,70}?(?:at\s*least|attained(?:\s+the)?\s+age\s+of|above|completed|not\s+less\s+than)\s*(\d{1,2})\s*years?\b",
        re.I,
    ),
    re.compile(
        r"(?:at\s*least|attained(?:\s+the)?\s+age\s+of|above(?:\s+the)?\s+age\s+of)\s*(\d{1,2})\s*years\s*(?:of\s+age|old)\b",
        re.I,
    ),
    re.compile(r"\b(\d{1,2})\s*years\s*(?:of\s+age|old)\s*(?:and|or)\s*(?:above|more|older)\b", re.I),
    re.compile(r"\bage\b[^.;\n]{0,35}?\b(\d{1,2})\s*years?\s*(?:and|or)\s*(?:above|more|older)\b", re.I),
    re.compile(r"\bage(?:d)?\s*(\d{1,2})\s*\+\s*(?:years)?", re.I),
]

MAX_AGE_PATTERNS = [
    re.compile(r"(?:maximum|max\.?|upper)\s+(?:age\b)?[^.;\n]{0,30}?\b(\d{1,2})\s*years\b", re.I),
    re.compile(r"(?:maximum|max\.?|upper)\s+age\s*(?:limit)?\s*(?:of|is|:)?\s*(\d{1,2})\b", re.I),
    re.compile(
        r"age\s*(?:limit|of\s+the\s+applicant)?\s*(?:should\s+|must\s+)?(?:not\s+exceed|not\s+be\s+more\s+than|will\s+be|is\s+up\s*to)\s*(\d{1,2})\s*years",
        re.I,
    ),
    re.compile(r"\b(?:below|under|up\s*to)\s*(?:the\s+age\s+of\s*)?(\d{1,2})\s*years(?:\s+of\s+age|\s+old)\b", re.I),
]

INCOME_CLAUSE_RE = re.compile(
    r"(?:annual|family|household|parent(?:s|al)?|total|combined)?\s*income[^.;\n]{0,80}?"
    r"(?:not\s+exceed(?:ing)?|less\s+than(?:\s+or\s+equal\s+to)?|below|under|up\s*to|max(?:imum)?|limit(?:\s+of|\s+is)?|should\s+be|must\s+be|is)\s*"
    r"(?:₹|rs\.?|inr)?\s*([\d,]+(?:\.\d+)?)\s*(lakhs?|lacs?|crores?|cr|thousands?|k)?",
    re.I,
)
INCOME_REVERSE_RE = re.compile(
    r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)\s*(lakhs?|lacs?|crores?|cr|thousands?|k)?\s*"
    r"(?:per\s+annum|annually|p\.?\s*a\.?|annual\s+income|per\s+month|monthly)",
    re.I,
)


def clean_myscheme_text(text: str) -> str:
    """Repair PDF/bullet line-break artifacts (e.g. '₹24,0\\n• 00') and normalize spaces."""
    if not text:
        return ""
    s = str(text)
    # Rejoin numbers split across bullet artifacts like '₹24,0\n• 00' or '1-4-2\n• 005'
    s = re.sub(r"([,\d-])\s*\n\s*[•●]\s*(\d)", r"\1\2", s)
    # Rejoin inline numbers preceded by a space + word/punctuation (not a numbered list item)
    s = re.sub(r"(?<=[a-zA-Z,(])\s*\n\s*[•●]\s*(\d{2,4}(?!\s*[.)]))", r" \1", s)
    # Replace remaining bullet newlines with clean separator
    s = re.sub(r"\s*\n\s*[•●]\s*", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _parse_amount(num_str: str, unit: str | None, context: str) -> int | None:
    try:
        val = float(num_str.replace(",", ""))
    except ValueError:
        return None
    u = (unit or "").lower().strip()
    if u.startswith(("lakh", "lac")):
        val *= 100_000
    elif u.startswith(("crore", "cr")):
        val *= 10_000_000
    elif u.startswith(("thousand", "k")):
        val *= 1_000
    if re.search(r"\b(?:per\s+month|monthly|p\.?\s*m\.?)\b", context, re.I) and not re.search(
        r"\b(?:per\s+annum|annually|annual|p\.?\s*a\.?)\b", context, re.I
    ):
        val *= 12
    amount = int(round(val))
    if 5_000 <= amount <= 50_000_000:
        return amount
    return None


def extract_age_bounds(text: str) -> tuple[int | None, int | None]:
    if not text or NO_AGE_LIMIT_RE.search(text):
        return None, None
    min_age = None
    max_age = None
    for pat in AGE_RANGE_PATTERNS:
        m = pat.search(text)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if 0 <= a <= b <= 100:
                return a, b
    for pat in MIN_AGE_PATTERNS:
        m = pat.search(text)
        if m:
            a = int(m.group(1))
            if 0 <= a <= 100:
                min_age = a
                break
    for pat in MAX_AGE_PATTERNS:
        m = pat.search(text)
        if m:
            b = int(m.group(1))
            if 1 <= b <= 100:
                max_age = b
                break
    if min_age is not None and max_age is not None and min_age > max_age:
        return min_age, None
    return min_age, max_age


def extract_income_limit(text: str) -> int | None:
    if not text or NO_INCOME_LIMIT_RE.search(text):
        return None
    for pat in (INCOME_CLAUSE_RE, INCOME_REVERSE_RE):
        for m in pat.finditer(text):
            # Avoid picking up grant/loan/investment amounts when not tied to income
            span_start = max(0, m.start() - 40)
            span_end = min(len(text), m.end() + 40)
            window = text[span_start:span_end]
            if pat is INCOME_REVERSE_RE and "income" not in window.lower():
                continue
            if re.search(r"\b(?:loan|subsidy|grant|investment|project\s+cost|turnover)\b", window, re.I) and "income" not in m.group(0).lower():
                continue
            amount = _parse_amount(m.group(1), m.group(2), window)
            if amount is not None:
                return amount
    return None


def extract_gender(eligibility_text: str, name: str = "", tags: str = "") -> str:
    combined_elig = eligibility_text.lower()
    title_tags = f"{name} {tags}".lower()
    if re.search(r"\birrespective\s+of\s+gender\b|\ball\s+genders\b|\bboth\s+male\s+and\s+female\b|\bboys\s+and\s+girls\b", combined_elig):
        return "Any"
    genders = []
    female_re = re.compile(
        r"\b(?:only\s+(?:for\s+)?women|woman\s+applicant|female\s+(?:applicant|candidate|student|entrepreneur|beneficiary)|"
        r"applicant\s+should\s+be\s+a\s+(?:woman|female|girl|widow)|girl\s+child|girl\s+student|widows?\b|mahila\b|pregnant\s+women|"
        r"lactating\s+mothers?)\b",
        re.I,
    )
    male_re = re.compile(
        r"\b(?:only\s+(?:for\s+)?men|male\s+(?:applicant|candidate|student)|applicant\s+should\s+be\s+a\s+(?:man|male))\b",
        re.I,
    )
    trans_re = re.compile(r"\btransgender\b", re.I)

    if female_re.search(combined_elig) or re.search(r"\b(?:mahila|widow|girl\s+child|women\s+empowerment)\b", title_tags):
        genders.append("Female")
    if male_re.search(combined_elig):
        genders.append("Male")
    if trans_re.search(combined_elig) or "transgender" in title_tags:
        genders.append("Other")
    return "|".join(dict.fromkeys(genders))


def extract_caste_category(eligibility_text: str, name: str = "", tags: str = "") -> str:
    text = f"{eligibility_text} {name}"
    cats = []
    if re.search(r"\b(?:scheduled\s+castes?|sc\s+category|sc\s+community|sc\s+students?|sc/st|sc\s*/\s*st)\b", text, re.I):
        cats.append("SC")
    if re.search(r"\b(?:scheduled\s+tribes?|st\s+category|st\s+community|st\s+students?|tribal|sc/st|sc\s*/\s*st)\b", text, re.I):
        cats.append("ST")
    if re.search(r"\b(?:other\s+backward\s+class(?:es)?|obc|backward\s+class(?:es)?|sebc|mbc)\b", text, re.I):
        cats.append("OBC")
    if re.search(r"\b(?:economically\s+weaker\s+section|ews)\b", text, re.I):
        cats.append("EWS")
    if re.search(r"\b(?:general\s+category)\b", text, re.I):
        cats.append("General")
    if re.search(r"\b(?:minority\s+communit|minorities)\b", text, re.I):
        cats.append("Minority")
    if re.search(r"\ball\s+categories\b|\birrespective\s+of\s+caste\b", eligibility_text, re.I):
        return "Any"
    return "|".join(dict.fromkeys(cats))


def extract_occupation(eligibility_text: str, name: str = "", tags: str = "") -> str:
    text = f"{eligibility_text} {name} {tags}"
    occs = []
    rules = [
        ("Student", r"\b(?:students?|studying\s+in|enrolled\s+in\s+(?:school|college|university)|scholarship|fellowship)\b"),
        ("Farmer", r"\b(?:farmers?|agriculturist|agricultural\s+labour|kisan|cultivator|fishermen|fisherfolk|dairy\s+farmer)\b"),
        ("Worker", r"\b(?:construction\s+worker|building\s+worker|registered\s+worker|artisan|weaver|handloom|shramik|unorganised\s+worker|labourer|manual\s+labour)\b"),
        ("Business owner", r"\b(?:entrepreneurs?|msme|micro\s+and\s+small\s+enterprise|small-scale\s+industrial|startup|business\s+unit|proprietorship)\b"),
        ("Self-employed", r"\b(?:self-employed|self\s+employment|street\s+vendor|hawker)\b"),
        ("Unemployed", r"\b(?:unemployed\s+youth|educated\s+unemployed|job\s+seeker|registered\s+in\s+employment\s+exchange)\b"),
        ("Salaried", r"\b(?:salaried|government\s+employee|regular\s+employee|industrial\s+employee)\b"),
    ]
    for label, pattern in rules:
        if re.search(pattern, text, re.I):
            occs.append(label)
    return "|".join(dict.fromkeys(occs))


def _positive_eligibility_part(text: str) -> str:
    """Strip explicit 'Exclusions / Ineligibility' trailing sections before positive extraction."""
    parts = re.split(r"\bExclusions\b(?:\s*/\s*Ineligibility)?\s*:?", text, maxsplit=1, flags=re.I)
    return parts[0]


def extract_education(eligibility_text: str, name: str = "", tags: str = "") -> str:
    text = f"{eligibility_text} {name}"
    edus = []
    if re.search(r"\bpost-?matric\b", text, re.I):
        edus.extend(["School", "Undergraduate", "Postgraduate", "Vocational"])
    rules = [
        ("School", r"\b(?:studying\s+in\s+(?:class|standard)|(?:class|standard)\s+(?:[1-9]|1[0-2]|i{1,3}|v|vi{0,3}|ix|x|xi|xii)\b(?!\s*(?:officer|employee|service|post))|pre-?matric|hslc|sslc|high\s+school|secondary\s+school|higher\s+secondary|10th|12th)\b"),
        ("Undergraduate", r"\b(?:undergraduate|under-graduate|graduation|graduate|bachelor|b\.tech|b\.e\.|mbbs|degree\s+course|college\s+student)\b"),
        ("Postgraduate", r"\b(?:postgraduate|post-graduate|post\s+graduation|master'?s|m\.phil|ph\.?\s*d|doctoral|research\s+scholar)\b"),
        ("Vocational", r"\b(?:vocational|iti\b|polytechnic|diploma|skill\s+training|apprentice|tailoring\s+training)\b"),
    ]
    for label, pattern in rules:
        if re.search(pattern, text, re.I):
            edus.append(label)
    return "|".join(dict.fromkeys(edus))


def extract(text):
    cleaned = _positive_eligibility_part(clean_myscheme_text(text))
    min_age, max_age = extract_age_bounds(cleaned)
    income_limit = extract_income_limit(cleaned)
    notes = []
    if min_age is not None or max_age is not None:
        notes.append("Age pattern detected; manually verify.")
    if income_limit is not None:
        notes.append("Income pattern detected; manually verify amount and period.")
    return {
        "extracted_min_age": min_age,
        "extracted_max_age": max_age,
        "extracted_income_limit": income_limit,
        "extraction_notes": " ".join(notes) if notes else "No supported pattern detected; unknown is not unrestricted.",
    }


def extract_structured_fields(eligibility_text: str, name: str = "", tags: str = "") -> dict:
    cleaned = _positive_eligibility_part(clean_myscheme_text(eligibility_text))
    min_age, max_age = extract_age_bounds(cleaned)
    income_limit = extract_income_limit(cleaned)
    return {
        "min_age": min_age if min_age is not None else "",
        "max_age": max_age if max_age is not None else "",
        "income_limit": income_limit if income_limit is not None else "",
        "gender": extract_gender(cleaned, name, tags),
        "caste_category": extract_caste_category(cleaned, name, tags),
        "occupation": extract_occupation(cleaned, name, tags),
        "education": extract_education(cleaned, name, tags),
    }


def main(path):
    df = pd.read_csv(path).fillna("")
    extracted = pd.DataFrame([extract(x) for x in df["eligibility_text"]])
    out = pd.concat([df, extracted], axis=1)
    out.to_csv("data/extracted_eligibility.csv", index=False)
    print(f"Saved data/extracted_eligibility.csv ({len(out)} rows)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/real_schemes.csv")
