
from datasets import load_dataset
import pandas as pd
from pathlib import Path

# Configuration
SAMPLE_SIZE = 10000

OUTPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "data/raw/electronics_reviews.csv"
)

DATA_URL = (
    "https://huggingface.co/datasets/"
    "McAuley-Lab/Amazon-Reviews-2023/"
    "resolve/main/raw/review_categories/Electronics.jsonl"
)

# Connect directly to the raw JSONL file
print("Connecting to Hugging Face...")

dataset = load_dataset(
    "json",
    data_files=DATA_URL,
    split="train",
    streaming=True
)

# Shuffle and collect reviews
print("Collecting customer reviews...")

dataset = dataset.shuffle(seed=42, buffer_size=10000)

reviews = []

for review in dataset.take(SAMPLE_SIZE):
    reviews.append(review)

    if len(reviews) % 1000 == 0:
        print(f"Collected {len(reviews):,} reviews")

# Convert to DataFrame
df = pd.DataFrame(reviews)

# Save dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

# Inspect dataset
print("\nDownload complete!")
print(f"Total reviews: {len(df):,}")
print(f"Total columns: {len(df.columns)}")

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five reviews:")
print(df[["rating", "title", "text"]].head())

print("\nRating distribution:")
print(df["rating"].value_counts().sort_index())

print(f"\nDataset saved to: {OUTPUT_PATH}")
