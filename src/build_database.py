
import sqlite3
import pandas as pd
from pathlib import Path

# Configuration
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data/processed"
REPORT_DIR = BASE_DIR / "reports"

DATABASE_PATH = BASE_DIR / "data/customer_feedback.db"

# Load datasets
reviews = pd.read_csv(
    DATA_DIR / "sentiment_reviews.csv"
)

aspects = pd.read_csv(
    REPORT_DIR / "evidence_audit.csv"
)

summaries = pd.read_csv(
    DATA_DIR / "topic_summaries.csv"
)

human = pd.read_csv(
    REPORT_DIR / "human_evaluation.csv"
)

# Remove redundant columns from aspects
aspects = aspects[[
    "review_id",
    "category",
    "aspect",
    "aspect_sentiment",
    "evidence",
    "evidence_verified",
    "validation_status"
]].copy()

# Create a unique aspect ID
aspects.insert(
    0, "aspect_id", range(1, len(aspects) + 1)
)

# Standardize human annotations
human["human_sentiment"] = (
    human["human_sentiment"]
    .fillna("")
    .str.strip()
    .str.capitalize()
    .replace({
        "Postive": "Positive",
        "Positivee": "Positive"
    })
)

human["mixed_sentiment"] = (
    human["mixed_sentiment"]
    .fillna("")
    .str.strip()
    .str.capitalize()
)

# Remove duplicated review text
human = human[[
    "review_id",
    "human_sentiment",
    "mixed_sentiment",
    "notes"
]]

# Validate unique keys
assert reviews["review_id"].is_unique
assert summaries["review_id"].is_unique
assert human["review_id"].is_unique

# Validate foreign keys
review_ids = set(reviews["review_id"])

for table in [aspects, summaries, human]:
    assert set(table["review_id"]).issubset(review_ids)

# Connect to SQLite
conn = sqlite3.connect(DATABASE_PATH)
conn.execute("PRAGMA foreign_keys = ON")

try:
    # Rebuild database tables
    conn.executescript("""
        DROP TABLE IF EXISTS human_evaluation;
        DROP TABLE IF EXISTS review_summaries;
        DROP TABLE IF EXISTS aspects;
        DROP TABLE IF EXISTS reviews;

        CREATE TABLE reviews (
            review_id INTEGER PRIMARY KEY,
            rating REAL,
            title TEXT,
            text TEXT,
            asin TEXT,
            parent_asin TEXT,
            timestamp INTEGER,
            helpful_vote INTEGER,
            verified_purchase INTEGER,
            review_date TEXT,
            review_year INTEGER,
            review_length INTEGER,
            word_count INTEGER,
            rating_sentiment TEXT,
            ai_sentiment TEXT,
            sentiment_score REAL,
            sentiment_agreement INTEGER,
            low_confidence INTEGER
        );

        CREATE TABLE aspects (
            aspect_id INTEGER PRIMARY KEY,
            review_id INTEGER NOT NULL,
            category TEXT,
            aspect TEXT,
            aspect_sentiment TEXT,
            evidence TEXT,
            evidence_verified INTEGER,
            validation_status TEXT,
            FOREIGN KEY (review_id)
                REFERENCES reviews(review_id)
        );

        CREATE TABLE review_summaries (
            review_id INTEGER PRIMARY KEY,
            summary TEXT,
            aspect_count INTEGER,
            FOREIGN KEY (review_id)
                REFERENCES reviews(review_id)
        );

        CREATE TABLE human_evaluation (
            review_id INTEGER PRIMARY KEY,
            human_sentiment TEXT,
            mixed_sentiment TEXT,
            notes TEXT,
            FOREIGN KEY (review_id)
                REFERENCES reviews(review_id)
        );
    """)

    # Populate tables
    reviews.to_sql(
        "reviews", conn,
        if_exists="append", index=False
    )

    aspects.to_sql(
        "aspects", conn,
        if_exists="append", index=False
    )

    summaries.to_sql(
        "review_summaries", conn,
        if_exists="append", index=False
    )

    human.to_sql(
        "human_evaluation", conn,
        if_exists="append", index=False
    )

    # Create indexes for efficient querying
    conn.executescript("""
        CREATE INDEX idx_reviews_sentiment
        ON reviews(ai_sentiment);

        CREATE INDEX idx_reviews_product
        ON reviews(parent_asin);

        CREATE INDEX idx_aspects_review
        ON aspects(review_id);

        CREATE INDEX idx_aspects_category
        ON aspects(category);

        CREATE INDEX idx_aspects_sentiment
        ON aspects(aspect_sentiment);
    """)

    # Create a view of evidence-backed complaints
    conn.execute("""
        CREATE VIEW IF NOT EXISTS verified_complaints AS
        SELECT
            a.aspect_id,
            a.review_id,
            r.parent_asin,
            r.rating,
            r.review_year,
            r.ai_sentiment,
            a.category,
            a.aspect,
            a.evidence,
            a.validation_status
        FROM aspects a
        JOIN reviews r
            ON a.review_id = r.review_id
        WHERE a.aspect_sentiment = 'Negative'
        AND a.validation_status IN (
            'Exact match',
            'Normalized match'
        )
    """)

    conn.commit()

    # Verify database records
    print("\n--- DATABASE TABLES ---")

    tables = [
        "reviews",
        "aspects",
        "review_summaries",
        "human_evaluation",
        "verified_complaints"
    ]

    for table in tables:
        count = conn.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        print(f"{table}: {count:,} records")

    # Check referential integrity
    violations = conn.execute(
        "PRAGMA foreign_key_check"
    ).fetchall()

    print("\n--- DATABASE VALIDATION ---")
    print(f"Foreign key violations: {len(violations)}")

    print("\n--- VERIFIED CUSTOMER COMPLAINTS ---")

    query = """
        SELECT
            category,
            COUNT(*) AS complaint_mentions,
            COUNT(DISTINCT review_id)
                AS unique_reviews
        FROM verified_complaints
        GROUP BY category
        ORDER BY complaint_mentions DESC
    """

    result = pd.read_sql_query(query, conn)

    print(result.to_string(index=False))

    print("\nDatabase creation complete!")
    print(f"Database saved to: {DATABASE_PATH}")

finally:
    conn.close()
