import sys
import pandas as pd
from .schema import REQUIRED_COLUMNS


def main(path):
    df = pd.read_csv(path, dtype=str).fillna("")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    if missing:
        print("MISSING COLUMNS:", missing)
    else:
        print("All required columns are present.")
    if "scheme_id" in df:
        print("Duplicate scheme IDs:", int(df.scheme_id.duplicated().sum()))
    if "scheme_type" in df:
        print("Scheme types:", df.scheme_type.value_counts(dropna=False).to_dict())
        bad = ~df.scheme_type.str.lower().isin(["central", "state"])
        print("Rows with invalid scheme_type:", int(bad.sum()))
    if "state" in df:
        print("States/UTs represented:", int(df.state.nunique()))
        print("Rows without state:", int((df.state.str.strip() == "").sum()))
    if "official_url" in df:
        print("Rows without official_url:", int((df.official_url.str.strip() == "").sum()))
    if "source_url" in df:
        print("Rows without source_url:", int((df.source_url.str.strip() == "").sum()))
    if "eligibility_text" in df:
        print("Rows without eligibility_text:", int((df.eligibility_text.str.strip() == "").sum()))
    if missing:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m src.validate_dataset data/real_schemes.csv")
    main(sys.argv[1])
