
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# File paths
BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = BASE_DIR / "data/processed/cleaned_reviews.csv"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load cleaned data
df = pd.read_csv(INPUT_PATH)

# 1. Executive KPIs
print("\n--- EXECUTIVE KPIs ---")

print(f"Total reviews: {len(df):,}")
print(f"Average rating: {df['rating'].mean():.2f}")
print(f"Unique products: {df['parent_asin'].nunique():,}")

negative_rate = (df["rating"] <= 2).mean() * 100
positive_rate = (df["rating"] >= 4).mean() * 100

print(f"Unfavorable rating rate: {negative_rate:.2f}%")
print(f"Favorable rating rate: {positive_rate:.2f}%")

# 2. Review behavior by rating
print("\n--- CUSTOMER REVIEW BEHAVIOR ---")

rating_analysis = df.groupby("rating").agg(
    review_count=("review_id", "count"),
    average_word_count=("word_count", "mean"),
    average_helpful_votes=("helpful_vote", "mean")
).round(2)

print(rating_analysis)

# 3. Verified versus unverified purchases
print("\n--- PURCHASE VERIFICATION ---")

verified_analysis = df.groupby("verified_purchase").agg(
    review_count=("review_id", "count"),
    average_rating=("rating", "mean"),
    average_word_count=("word_count", "mean")
).round(2)

print(verified_analysis)

# 4. Historical customer satisfaction
print("\n--- HISTORICAL CUSTOMER SATISFACTION ---")

yearly_analysis = df.groupby("review_year").agg(
    review_count=("review_id", "count"),
    average_rating=("rating", "mean")
).round(2)

print(yearly_analysis)

# 5. Product performance
print("\n--- PRODUCT PERFORMANCE ---")

df["is_negative"] = df["rating"] <= 2

product_analysis = df.groupby("parent_asin").agg(
    review_count=("review_id", "count"),
    average_rating=("rating", "mean"),
    negative_reviews=("is_negative", "sum")
)

product_analysis["negative_rate"] = (
    product_analysis["negative_reviews"]
    / product_analysis["review_count"] * 100
)

# Minimum sample threshold
product_analysis = product_analysis[
    product_analysis["review_count"] >= 10
]

product_analysis = product_analysis.sort_values(
    "negative_rate",
    ascending=False
).round(2)

print(product_analysis.head(10))

# 6. Export analytical tables
rating_analysis.to_csv(REPORT_DIR / "rating_analysis.csv")
verified_analysis.to_csv(REPORT_DIR / "verified_analysis.csv")
yearly_analysis.to_csv(REPORT_DIR / "yearly_analysis.csv")
product_analysis.to_csv(REPORT_DIR / "product_analysis.csv")

# 7. Rating distribution visualization
df["rating"].value_counts().sort_index().plot(
    kind="bar",
    color="steelblue",
    figsize=(8, 5)
)

plt.title("Customer Rating Distribution")
plt.xlabel("Star Rating")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(REPORT_DIR / "rating_distribution.png")
plt.close()

# 8. Review length visualization
rating_analysis["average_word_count"].plot(
    kind="bar",
    color="steelblue",
    figsize=(8, 5)
)

plt.title("Average Review Length by Rating")
plt.xlabel("Star Rating")
plt.ylabel("Average Word Count")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(REPORT_DIR / "review_length.png")
plt.close()

# 9. Historical rating visualization
historical = yearly_analysis[
    yearly_analysis["review_count"] >= 30
]

historical["average_rating"].plot(
    kind="line",
    marker="o",
    figsize=(10, 5)
)

plt.title("Average Customer Rating Over Time")
plt.xlabel("Year")
plt.ylabel("Average Rating")
plt.ylim(1, 5)
plt.tight_layout()
plt.savefig(REPORT_DIR / "historical_ratings.png")
plt.close()

print("\nExploratory analysis complete!")
print(f"Reports saved to: {REPORT_DIR}")
