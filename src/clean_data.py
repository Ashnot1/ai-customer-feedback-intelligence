
import pandas as pd
from pathlib import Path

# File paths
BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = BASE_DIR / "data/raw/electronics_reviews.csv"
OUTPUT_PATH = BASE_DIR / "data/processed/cleaned_reviews.csv"

# Load raw dataset
df = pd.read_csv(INPUT_PATH)

print("Original dataset shape:", df.shape)

# Inspect data quality
print("\nMissing values:")
print(df.isnull().sum())

print("\nData types:")
print(df.dtypes)

# Remove unnecessary columns
df = df.drop(columns=["images", "user_id"], errors="ignore")

# Remove reviews with missing text
df = df.dropna(subset=["text"])

# Remove duplicate reviews
before = len(df)

df = df.drop_duplicates(
    subset=["asin", "timestamp", "text"]
)

print("\nDuplicates removed:", before - len(df))

# Clean review text
df["text"] = df["text"].astype(str).str.strip()

df["text"] = df["text"].str.replace(
    r"\[VIDEOID:[^\]]*\]",
    "",
    regex=True
).str.strip()

df = df[df["text"].str.len() > 0].copy()

# Handle missing review titles
df["title"] = df["title"].fillna("")

# Convert timestamp into readable dates
df["review_date"] = pd.to_datetime(
    df["timestamp"],
    unit="ms",
    errors="coerce"
)

# Feature engineering
df["review_year"] = df["review_date"].dt.year

df["review_length"] = df["text"].str.len()

df["word_count"] = df["text"].str.split().str.len()

# Validate ratings
df = df[df["rating"].isin([1, 2, 3, 4, 5])].copy()

# Create rating-based sentiment labels
def classify_rating(rating):
    if rating >= 4:
        return "Positive"
    elif rating == 3:
        return "Neutral"
    else:
        return "Negative"

df["rating_sentiment"] = df["rating"].apply(classify_rating)

# Create unique internal review IDs
df = df.reset_index(drop=True)
df.insert(0, "review_id", df.index + 1)

# Save cleaned dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

# Display results
print("\nCleaning complete!")
print("Final dataset shape:", df.shape)

print("\nRating-based sentiment distribution:")
print(df["rating_sentiment"].value_counts())

print("\nAverage rating:", round(df["rating"].mean(), 2))

print("\nAverage word count:", round(df["word_count"].mean(), 2))

print("\nUnique products:", df["parent_asin"].nunique())

print("\nVerified purchase percentage:")
print(round(df["verified_purchase"].mean() * 100, 2))

print("\nReviews by year:")
print(df["review_year"].value_counts().sort_index())

print(f"\nCleaned dataset saved to: {OUTPUT_PATH}")
