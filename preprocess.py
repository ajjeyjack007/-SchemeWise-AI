import sys
from pathlib import Path
import pandas as pd
from .schema import REQUIRED_COLUMNS, NUMERIC_COLUMNS

def main(input_path):
    df = pd.read_csv(input_path).fillna("")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit("Missing columns: " + ", ".join(missing))
    df = df.drop_duplicates(subset=["scheme_id"])
    df["scheme_name"] = df["scheme_name"].astype(str).str.strip()
    df["eligibility_text"] = df["eligibility_text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    for c in NUMERIC_COLUMNS:
        df[c] = pd.to_numeric(df[c].replace("", pd.NA), errors="coerce")
    out = Path("data/processed_schemes.csv")
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} records to {out}")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/real_schemes.csv")
