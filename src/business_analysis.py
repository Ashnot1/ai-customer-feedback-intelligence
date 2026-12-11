
import sqlite3
import pandas as pd
from pathlib import Path

# Configuration
BASE_DIR = Path(__file__).resolve().parents[1]

DATABASE_PATH = BASE_DIR / "data/customer_feedback.db"
OUTPUT_DIR = BASE_DIR / "data/processed/tableau"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

conn = sqlite3.connect(DATABASE_PATH)

def export_query(name, query):
    df = pd.read_sql_query(query, conn)

    df.to_csv(
        OUTPUT_DIR / f"{name}.csv",
        index=False
    )

    print(f"\n--- {name.upper()} ---")
    print(df.head(10).to_string(index=False))
    print(f"Exported {len(df):,} records")

    return df

# 1. Executive customer metrics
export_query("executive_kpis", """
    SELECT
        COUNT(*) AS total_reviews,
        COUNT(DISTINCT parent_asin) AS unique_products,
        ROUND(AVG(rating), 2) AS average_rating,

        SUM(CASE WHEN rating >= 4
            THEN 1 ELSE 0 END) AS favorable_reviews,

        SUM(CASE WHEN rating <= 2
            THEN 1 ELSE 0 END) AS unfavorable_reviews,

        SUM(CASE WHEN ai_sentiment = 'Negative'
            THEN 1 ELSE 0 END) AS ai_negative_reviews,

        SUM(CASE WHEN rating >= 4
            AND ai_sentiment = 'Negative'
            THEN 1 ELSE 0 END) AS hidden_negative_reviews,

        ROUND(AVG(sentiment_agreement) * 100, 2)
            AS agreement_pct,

        ROUND(AVG(low_confidence) * 100, 2)
            AS low_confidence_pct

    FROM reviews
""")

# 2. Rating and AI sentiment comparison
export_query("sentiment_comparison", """
    SELECT
        'Star Rating' AS method,
        rating_sentiment AS sentiment,
        COUNT(*) AS review_count
    FROM reviews
    GROUP BY rating_sentiment

    UNION ALL

    SELECT
        'RoBERTa' AS method,
        ai_sentiment AS sentiment,
        COUNT(*) AS review_count
    FROM reviews
    GROUP BY ai_sentiment
""")

# 3. Historical customer satisfaction
export_query("yearly_sentiment", """
    SELECT
        review_year,
        COUNT(*) AS review_count,
        ROUND(AVG(rating), 2) AS average_rating,

        ROUND(
            AVG(CASE WHEN ai_sentiment = 'Negative'
                THEN 1.0 ELSE 0.0 END) * 100,
            2
        ) AS ai_negative_pct

    FROM reviews
    WHERE review_year IS NOT NULL
    GROUP BY review_year
    ORDER BY review_year
""")

# 4. Complaint category analysis
complaints = export_query("complaint_categories", """
    SELECT
        category,
        COUNT(*) AS complaint_mentions,
        COUNT(DISTINCT review_id) AS unique_reviews,
        COUNT(DISTINCT parent_asin) AS affected_products,
        ROUND(AVG(rating), 2) AS average_rating
    FROM verified_complaints
    GROUP BY category
    ORDER BY complaint_mentions DESC
""")

# 5. Pareto analysis
complaints["complaint_share"] = (
    complaints["complaint_mentions"]
    / complaints["complaint_mentions"].sum()
)

complaints["cumulative_share"] = (
    complaints["complaint_share"].cumsum()
)

complaints["rank"] = range(1, len(complaints) + 1)

complaints.to_csv(
    OUTPUT_DIR / "complaint_pareto.csv",
    index=False
)

# 6. Potential hidden dissatisfaction
export_query("hidden_dissatisfaction", """
    SELECT
        r.review_id,
        r.rating,
        r.ai_sentiment,
        r.sentiment_score,
        r.review_year,
        r.text,
        s.summary
    FROM reviews r
    LEFT JOIN review_summaries s
        ON r.review_id = s.review_id
    WHERE r.rating >= 4
        AND r.ai_sentiment = 'Negative'
    ORDER BY r.sentiment_score DESC
""")

# 7. Detailed evidence-backed complaints
export_query("complaint_details", """
    SELECT *
    FROM verified_complaints
""")

# 8. Evidence quality
export_query("evidence_quality", """
    SELECT
        validation_status,
        COUNT(*) AS aspect_count
    FROM aspects
    GROUP BY validation_status
""")

# 9. Review-level Tableau dataset
export_query("review_dashboard_data", """
    SELECT
        review_id,
        rating,
        parent_asin,
        review_date,
        review_year,
        verified_purchase,
        helpful_vote,
        word_count,
        rating_sentiment,
        ai_sentiment,
        sentiment_score,
        sentiment_agreement,
        low_confidence,

        CASE
            WHEN rating >= 4
                AND ai_sentiment = 'Negative'
            THEN 1 ELSE 0
        END AS hidden_dissatisfaction

    FROM reviews
""")

# 10. Coverage of generative AI analysis
export_query("analysis_coverage", """
    SELECT
        COUNT(*) AS total_reviews,

        SUM(CASE WHEN s.review_id IS NOT NULL
            THEN 1 ELSE 0 END)
            AS gpt_analyzed_reviews

    FROM reviews r
    LEFT JOIN review_summaries s
        ON r.review_id = s.review_id
""")

conn.close()

print("\nBusiness analysis complete!")
print(f"Tableau datasets saved to: {OUTPUT_DIR}")
