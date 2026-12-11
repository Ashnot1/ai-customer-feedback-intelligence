
from transformers import pipeline

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

print("Loading sentiment analysis model...")

classifier = pipeline(
    "sentiment-analysis",
    model=MODEL_NAME,
    tokenizer=MODEL_NAME,
    device=-1
)

# Example customer reviews
reviews = [
    "This product is amazing. I highly recommend it.",
    "The product stopped working after two days.",
    "It arrived yesterday. I have not used it yet.",
    "The sound quality is great, but the battery life is terrible.",
    "Great, another product that broke after a week.",
    "It works as expected, nothing special."
]

print("\n--- AI SENTIMENT ANALYSIS ---")

for review in reviews:

    result = classifier(
        review,
        truncation=True,
        max_length=512
    )[0]

    print(f"\nReview: {review}")
    print(f"Sentiment: {result['label']}")
    print(f"Model score: {result['score']:.2%}")
