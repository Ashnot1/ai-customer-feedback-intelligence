
import pandas as pd
import re
import unicodedata
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

reviews = pd.read_csv(
    BASE_DIR / "data/processed/sentiment_reviews.csv"
)

aspects = pd.read_csv(
    BASE_DIR / "data/processed/topic_aspects.csv"
)

# Normalize formatting without changing meaning
def normalize(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    text = re.sub(r"\s+", " ", text)
    return text.strip().casefold()

# Join aspects to original reviews
audit = aspects.merge(
    reviews[["review_id", "text"]],
    on="review_id",
    how="left",
    validate="many_to_one"
)

# Identify exact and normalized matches
def validate_evidence(row):

    if pd.isna(row["evidence"]) or pd.isna(row["text"]):
        return "Requires review"

    evidence = str(row["evidence"]).strip()
    original = str(row["text"])

    if evidence and evidence in original:
        return "Exact match"

    normalized = normalize(evidence)

    if normalized and normalized in normalize(original):
        return "Normalized match"

    return "Requires review"

audit["validation_status"] = audit.apply(
    validate_evidence,
    axis=1
)

print("\n--- EVIDENCE AUDIT ---")
print(audit["validation_status"].value_counts())

# Display originally unverified evidence
failed = audit[audit["evidence_verified"] == False]

for _, row in failed.iterrows():

    print("\n" + "=" * 60)
    print(f"Review ID: {row['review_id']}")
    print(f"Aspect: {row['aspect']}")
    print(f"Extracted evidence: {row['evidence']}")
    print(f"Validation: {row['validation_status']}")

    print("\nOriginal review:")
    print(row["text"])

# Export audit results
audit.to_csv(
    BASE_DIR / "reports/evidence_audit.csv",
    index=False
)

print("\nEvidence audit complete!")
