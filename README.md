# AI Customer Feedback Intelligence

An end-to-end AI-powered business analytics project that transforms unstructured Amazon Electronics customer reviews into actionable customer experience and product improvement insights.

## Interactive Tableau Dashboards

[View the Interactive Tableau Dashboards](https://public.tableau.com/views/AICustomerFeedbackIntelligence/ExecutiveCustomerOverview)

## Business Problem

Businesses often rely on aggregated star ratings to measure customer satisfaction. However, numerical ratings alone may conceal negative customer experiences, recurring product defects, and specific opportunities for improvement.

This project investigates how natural language processing and generative AI can complement traditional customer satisfaction metrics and support evidence-based business decisions.

## Business Objectives

- Measure overall customer satisfaction.
- Compare star ratings with AI-based sentiment classification.
- Identify potential dissatisfaction within favorable reviews.
- Extract and categorize recurring customer complaints.
- Validate extracted complaints against original review text.
- Prioritize product and customer experience improvements.
- Communicate actionable insights through interactive dashboards.

## Technology Stack

| Technology | Application |
|---|---|
| Python | Data processing and analytical pipeline |
| pandas and NumPy | Data cleaning and transformation |
| SQL and SQLite | Database management and business analysis |
| RoBERTa | Sentiment classification |
| OpenAI GPT | Complaint and aspect extraction |
| Hugging Face Transformers | NLP model implementation |
| PyTorch | Model execution |
| scikit-learn | Model performance evaluation |
| Matplotlib and Seaborn | Exploratory data visualization |
| Tableau | Interactive business intelligence dashboards |
| Git and GitHub | Version control |

## Analytical Methodology

### 1. Data Preparation

Processed 9,997 Amazon Electronics customer reviews for customer satisfaction and sentiment analysis.

### 2. Exploratory Data Analysis

Examined customer rating distributions, historical rating trends, review characteristics, and customer satisfaction patterns.

### 3. Sentiment Analysis

Applied a pretrained RoBERTa model to classify customer review text into positive, neutral, and negative sentiment.

Compared AI-generated sentiment classifications against a traditional star-rating-based baseline.

### 4. Model Evaluation

Evaluated sentiment classification performance using 99 valid human-labeled reviews.

| Method | Classification Accuracy |
|---|---:|
| RoBERTa | 82.83% |
| Star Rating Baseline | 90.91% |

Although the star-rating baseline achieved higher overall accuracy, RoBERTa demonstrated higher negative sentiment recall in the evaluation sample.

The results support using AI sentiment analysis as a complementary tool rather than a replacement for traditional ratings.

### 5. AI-Powered Complaint Extraction

Used GPT to extract structured complaint aspects from 1,552 reviews classified as negative by RoBERTa.

Organized complaints into ten business-relevant categories to identify recurring customer pain points.

### 6. Evidence Validation

Compared AI-extracted evidence against original customer review text.

Classified evidence into:

- Exact match
- Normalized match
- Requires review

Achieved a 97.92% evidence matching rate and identified 3,893 evidence-matched complaint mentions.

Evidence matching measures textual grounding, not complaint classification accuracy.

### 7. Business Intelligence

Used SQLite, SQL, Python, and Tableau to analyze customer feedback, prioritize complaint categories, and present strategic recommendations.

## Key Findings

| Business Metric | Result |
|---|---:|
| Total Customer Reviews | 9,997 |
| Average Customer Rating | 4.30 / 5 |
| Favorable Star Ratings | 82.04% |
| AI Positive Sentiment | 71.46% |
| AI Negative Sentiment | 15.52% |
| Potential Hidden Dissatisfaction | 335 reviews |
| GPT Analyzed Reviews | 1,552 |
| Evidence-Matched Complaints | 3,893 |
| Evidence Matching Rate | 97.92% |

RoBERTa identified 335 four- and five-star reviews as negative. These represent potential hidden dissatisfaction requiring further investigation, rather than confirmed customer dissatisfaction.

## Complaint Prioritization

| Complaint Category | Mentions |
|---|---:|
| Product Performance | 1,079 |
| Product Quality and Durability | 831 |
| Compatibility | 438 |
| Ease of Use | 436 |
| Product Description and Expectations | 398 |
| Pricing and Value | 275 |
| Customer Service | 172 |
| Battery and Power | 147 |
| Other | 66 |
| Shipping and Delivery | 51 |
| **Total** | **3,893** |

Pareto analysis identified that:

- Product performance and durability account for 49.1% of complaint mentions.
- The five largest complaint categories account for 81.7% of complaint mentions.
- Compatibility, ease of use, and product description issues account for 1,272 mentions.

Complaint frequency provides a starting point for investigation but does not independently establish financial impact or issue severity.

## Tableau Dashboards

### Dashboard 1: Executive Customer Overview

- Customer satisfaction KPIs
- Customer rating distribution
- AI sentiment distribution
- Rating-based versus AI-based sentiment comparison
- Historical customer rating trends
- AI model performance comparison
- Executive business insights

### Dashboard 2: Customer Complaint Intelligence

- GPT analysis and evidence validation KPIs
- Complaint category distribution
- Dual-axis Pareto analysis
- Evidence quality distribution
- Interactive customer complaint explorer
- Product, category, rating, year, and validation filters
- Review-level metadata tooltips
- Strategic business recommendations

Both dashboards include navigation buttons for an integrated analytical experience.

## Strategic Business Recommendations

1. Prioritize investigation of product performance and durability issues.
2. Allocate investigative resources toward the most frequently reported complaint categories.
3. Improve product compatibility information, documentation, and customer expectations.
4. Implement recurring AI-assisted customer feedback monitoring.
5. Maintain human oversight of AI-generated classifications and recommendations.

## Analytical Limitations

- The human-labeled evaluation sample contains only 99 valid reviews.
- Human sentiment labels were produced by a single annotator.
- The evaluation sample contains no human-labeled neutral reviews.
- AI sentiment predictions may contain classification errors.
- Evidence matching does not establish semantic or classification accuracy.
- Complaint mentions do not represent unique customers or unique reviews.
- Complaint extraction focuses on reviews classified as negative by RoBERTa.
- Historical patterns do not establish causal relationships.
- Complaint frequency alone does not quantify financial impact.

## Repository Structure

    ai-customer-feedback-intelligence/
    |
    |-- src/
    |   |-- download_data.py
    |   |-- clean_data.py
    |   |-- exploratory_analysis.py
    |   |-- test_sentiment.py
    |   |-- sentiment_analysis.py
    |   |-- prepare_evaluation.py
    |   |-- evaluate_model.py
    |   |-- test_topic_classification.py
    |   |-- topic_classification.py
    |   |-- audit_evidence.py
    |   |-- build_database.py
    |   |-- business_analysis.py
    |
    |-- dashboards/
    |-- requirements.txt
    |-- .gitignore
    |-- README.md

Raw datasets, processed datasets, generated reports, local databases, and API credentials are excluded from version control.

## Environment Setup

The project was developed using Python 3.9.6.

Create a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install dependencies:

    python -m pip install -r requirements.txt

Create a local .env file containing your own OpenAI API key:

    OPENAI_API_KEY=your_api_key_here

Never commit API credentials to version control.

## Analytical Workflow

1. Download and clean the customer review dataset.
2. Perform exploratory data analysis.
3. Execute RoBERTa sentiment classification.
4. Prepare human evaluation samples and manually annotate them.
5. Evaluate model performance against human labels.
6. Extract complaint aspects using GPT.
7. Audit extracted evidence.
8. Build the SQLite database.
9. Conduct SQL-based business analysis.
10. Prepare analytical datasets for Tableau visualization.

Full reproduction requires access to the original dataset, human annotation inputs, and the relevant AI models. GPT API execution may incur charges, and generated outputs may vary between runs.

## Author

Ashton Mathew

Independent Business Analytics Portfolio Project

December 2026

## Dataset Source and Attribution

This project uses the Electronics category of the Amazon Reviews 2023 dataset collected by the McAuley Lab.

Dataset:
https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023

Research reference:
Hou et al. (2024), Bridging Language and Items for Retrieval and Recommendation.

The analysis uses a subset of the original dataset, containing 9,997 reviews after processing.

## AI Model Configuration

### Sentiment Classification

- Model: cardiffnlp/twitter-roberta-base-sentiment-latest
- Architecture: RoBERTa
- Framework: Hugging Face Transformers and PyTorch
- Classification: Positive, neutral, and negative sentiment
- Approach: Pretrained model inference

Model documentation:
https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest

The model was developed using Twitter data rather than specifically for e-commerce product reviews. This domain mismatch may affect classification performance.

### Generative AI Complaint Extraction

- Model: gpt-5.4-mini
- Provider: OpenAI
- Integration: Python API
- Application: Structured complaint extraction, categorization, and supporting evidence identification

AI-generated outputs require validation and human oversight.

