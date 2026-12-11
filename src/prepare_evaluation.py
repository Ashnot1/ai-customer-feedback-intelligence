
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = BASE_DIR / "data/processed/sentiment_reviews.csv"
REPORT_DIR = BASE_DIR / "reports"

SAMPLE_SIZE = 100

# Load AI-enriched reviews
df = pd.read_csv(INPUT_PATH)

# Randomly select 100 reviews
sample = df.sample(
    n=SAMPLE_SIZE,
    random_state=42
).copy()

# Save AI predictions separately
answer_key = sample[[
    "review_id",
    "rating",
    "rating_sentiment",
    "ai_sentiment",
    "sentiment_score"
]]

answer_key.to_csv(
    REPORT_DIR / "evaluation_answer_key.csv",
    index=False
)

# Create blind human evaluation dataset
evaluation = sample[[
    "review_id",
    "text"
]].copy()

evaluation["human_sentiment"] = ""
evaluation["mixed_sentiment"] = ""
evaluation["notes"] = ""

evaluation.to_csv(
    REPORT_DIR / "human_evaluation.csv",
    index=False
)

print("Evaluation dataset created!")
print(f"Reviews to evaluate: {len(evaluation)}")

print("\nFiles created:")
print("reports/human_evaluation.csv")
print("reports/evaluation_answer_key.csv")
