
import pandas as pd
import time
import argparse
from pathlib import Path
from transformers import pipeline

# Configuration
MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
BATCH_SIZE = 8
CHUNK_SIZE = 100
CONFIDENCE_THRESHOLD = 0.70

# Command-line arguments
parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None)
args = parser.parse_args()

# File paths
BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = BASE_DIR / "data/processed/cleaned_reviews.csv"

OUTPUT_PATH = BASE_DIR / "data/processed" / (
    "sentiment_pilot.csv" if args.limit is not None
    else "sentiment_reviews.csv"
)

# Load dataset
df = pd.read_csv(INPUT_PATH)

# Optional pilot sample
if args.limit is not None:
    df = df.sample(
        n=min(args.limit, len(df)),
        random_state=42
    ).reset_index(drop=True)

print(f"Reviews to analyze: {len(df):,}")

# Load pretrained model
print("\nLoading AI model...")

classifier = pipeline(
    "sentiment-analysis",
    model=MODEL_NAME,
    tokenizer=MODEL_NAME,
    device=-1
)

# Prepare review text
texts = df["text"].fillna("").astype(str).tolist()

predictions = []
start_time = time.time()

# Process reviews in chunks
print("\nStarting sentiment analysis...")

for start in range(0, len(texts), CHUNK_SIZE):

    chunk = texts[start:start + CHUNK_SIZE]

    results = classifier(
        chunk,
        batch_size=BATCH_SIZE,
        truncation=True,
        max_length=512
    )

    predictions.extend(results)

    elapsed = time.time() - start_time
    progress = len(predictions) / len(texts) * 100

    print(
        f"Processed {len(predictions):,}/{len(texts):,} "
        f"({progress:.1f}%) | "
        f"Elapsed: {elapsed / 60:.1f} minutes"
    )

# Add AI-generated features
df["ai_sentiment"] = [
    result["label"].capitalize()
    for result in predictions
]

df["sentiment_score"] = [
    result["score"]
    for result in predictions
]

# Compare rating-based and AI sentiment
df["sentiment_agreement"] = (
    df["rating_sentiment"] == df["ai_sentiment"]
)

df["low_confidence"] = (
    df["sentiment_score"] < CONFIDENCE_THRESHOLD
)

# Save results
df.to_csv(OUTPUT_PATH, index=False)

# Executive summary
print("\n--- AI SENTIMENT DISTRIBUTION ---")
print(df["ai_sentiment"].value_counts())

print("\n--- AI SENTIMENT PERCENTAGES ---")
print(
    df["ai_sentiment"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\n--- MODEL SUMMARY ---")

print(
    f"Average model score: "
    f"{df['sentiment_score'].mean():.2%}"
)

print(
    f"Rating and AI agreement: "
    f"{df['sentiment_agreement'].mean():.2%}"
)

print(
    f"Low-confidence predictions: "
    f"{df['low_confidence'].sum():,}"
)

# Compare both classification methods
print("\n--- RATING VS AI SENTIMENT ---")

comparison = pd.crosstab(
    df["rating_sentiment"],
    df["ai_sentiment"],
    margins=True
)

print(comparison)

# Display examples of disagreement
print("\n--- CONFLICTING SENTIMENT EXAMPLES ---")

conflicts = df[~df["sentiment_agreement"]]

for _, row in conflicts.head(5).iterrows():

    print(f"\nRating: {row['rating']}")
    print(f"Rating sentiment: {row['rating_sentiment']}")
    print(f"AI sentiment: {row['ai_sentiment']}")
    print(f"Model score: {row['sentiment_score']:.2%}")
    print(f"Review: {row['text'][:300]}")

print("\nSentiment analysis complete!")
print(f"Results saved to: {OUTPUT_PATH}")
