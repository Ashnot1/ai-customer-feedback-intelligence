
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)

# Configuration
BASE_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = BASE_DIR / "reports"

LABELS = ["Negative", "Neutral", "Positive"]

# Load human annotations and model predictions
human = pd.read_csv(
    REPORT_DIR / "human_evaluation.csv"
)

predictions = pd.read_csv(
    REPORT_DIR / "evaluation_answer_key.csv"
)

# Standardize human labels
human["human_sentiment"] = (
    human["human_sentiment"]
    .fillna("")
    .astype(str)
    .str.strip()
    .str.capitalize()
)

# Correct known annotation spelling errors
human["human_sentiment"] = (
    human["human_sentiment"].replace({
        "Postive": "Positive",
        "Positivee": "Positive"
    })
)

human["mixed_sentiment"] = (
    human["mixed_sentiment"]
    .fillna("")
    .astype(str)
    .str.strip()
    .str.capitalize()
)

# Join human labels with AI predictions
df = human.merge(
    predictions,
    on="review_id",
    how="inner",
    validate="one_to_one"
)

if len(df) != len(human):
    raise ValueError("Some review IDs could not be matched.")

# Inspect annotation quality
print("\n--- HUMAN ANNOTATIONS ---")
print(df["human_sentiment"].value_counts())

# Exclude uncertain or invalid annotations
valid = df[
    df["human_sentiment"].isin(LABELS)
].copy()

print(f"\nTotal sampled reviews: {len(df)}")
print(f"Valid human labels: {len(valid)}")
print(f"Excluded reviews: {len(df) - len(valid)}")

if valid.empty:
    raise ValueError("No valid human annotations found.")

# Define actual and predicted labels
y_true = valid["human_sentiment"]
y_ai = valid["ai_sentiment"]
y_rating = valid["rating_sentiment"]

# Calculate model performance
ai_accuracy = accuracy_score(y_true, y_ai)
rating_accuracy = accuracy_score(y_true, y_rating)

ai_f1 = f1_score(
    y_true, y_ai,
    labels=LABELS,
    average="macro",
    zero_division=0
)

rating_f1 = f1_score(
    y_true, y_rating,
    labels=LABELS,
    average="macro",
    zero_division=0
)

print("\n--- MODEL PERFORMANCE ---")
print(f"AI accuracy: {ai_accuracy:.2%}")
print(f"Rating baseline accuracy: {rating_accuracy:.2%}")
print(f"AI macro F1: {ai_f1:.4f}")
print(f"Rating baseline macro F1: {rating_f1:.4f}")

print(
    f"AI accuracy difference: "
    f"{(ai_accuracy - rating_accuracy) * 100:+.2f} "
    "percentage points"
)

# Classification report
print("\n--- AI CLASSIFICATION REPORT ---")

print(classification_report(
    y_true,
    y_ai,
    labels=LABELS,
    zero_division=0
))

print("\n--- RATING BASELINE REPORT ---")

print(classification_report(
    y_true,
    y_rating,
    labels=LABELS,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    y_true,
    y_ai,
    labels=LABELS
)

print("\n--- AI CONFUSION MATRIX ---")
print(pd.DataFrame(
    cm,
    index=LABELS,
    columns=LABELS
))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=LABELS
)

display.plot(cmap="Blues")
plt.title("Human vs AI Sentiment Classification")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "sentiment_confusion_matrix.png",
    dpi=150
)

plt.close()

# Identify correct and incorrect predictions
valid["ai_correct"] = (
    valid["human_sentiment"] == valid["ai_sentiment"]
)

valid["rating_correct"] = (
    valid["human_sentiment"] == valid["rating_sentiment"]
)

valid["confidence_group"] = valid["sentiment_score"].apply(
    lambda score: "High" if score >= 0.70 else "Low"
)

# Evaluate confidence threshold
print("\n--- ACCURACY BY CONFIDENCE ---")

confidence = valid.groupby("confidence_group").agg(
    review_count=("review_id", "count"),
    accuracy=("ai_correct", "mean")
)

print(confidence)

# Evaluate mixed sentiment
print("\n--- MIXED SENTIMENT PERFORMANCE ---")

mixed = valid[
    valid["mixed_sentiment"].isin(["Yes", "No"])
]

mixed_results = mixed.groupby("mixed_sentiment").agg(
    review_count=("review_id", "count"),
    accuracy=("ai_correct", "mean")
)

print(mixed_results)

# Export classification metrics
metrics = pd.DataFrame(classification_report(
    y_true,
    y_ai,
    labels=LABELS,
    output_dict=True,
    zero_division=0
)).transpose()

metrics.to_csv(
    REPORT_DIR / "model_evaluation_metrics.csv"
)

# Export overall model comparison
comparison = pd.DataFrame([
    {
        "method": "RoBERTa",
        "accuracy": ai_accuracy,
        "macro_f1": ai_f1,
        "sample_size": len(valid)
    },
    {
        "method": "Star rating baseline",
        "accuracy": rating_accuracy,
        "macro_f1": rating_f1,
        "sample_size": len(valid)
    }
])

comparison.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

# Export individual predictions and errors
valid.to_csv(
    REPORT_DIR / "evaluated_reviews.csv",
    index=False
)

valid[~valid["ai_correct"]].to_csv(
    REPORT_DIR / "classification_errors.csv",
    index=False
)

confidence.to_csv(
    REPORT_DIR / "confidence_analysis.csv"
)

mixed_results.to_csv(
    REPORT_DIR / "mixed_sentiment_analysis.csv"
)

print("\nModel evaluation complete!")
print(f"Results saved to: {REPORT_DIR}")
