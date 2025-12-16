# SHL Assessment Recommendation Engine

## Problem Statement
Build a system that recommends the most suitable SHL assessment based on a user's hiring or job-related query.

## Dataset
The dataset is provided as an Excel file containing:
- Train-Set: Query and corresponding Assessment URL
- Test-Set: Query only

## Approach
- Convert text queries into numerical vectors using TF-IDF
- Measure similarity using cosine similarity
- Recommend the assessment with the highest similarity score

## Tech Stack
- Python
- Pandas
- Scikit-learn

## How to Run
1. Install dependencies:
   pip install -r requirements.txt

2. Run the script:
   python main.py

3. Output file:
   submission.csv

## Assumptions
- Similar job queries map to the same assessment
- Assessment URL uniquely identifies the assessment

## Future Improvements
- Sentence embeddings (BERT)
- Top-N recommendations
- Metadata-based ranking
