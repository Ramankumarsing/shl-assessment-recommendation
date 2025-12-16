import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load data
file_path = "Gen_AI Dataset (1).xlsx"
train_df = pd.read_excel(file_path, sheet_name="Train-Set")
test_df = pd.read_excel(file_path, sheet_name="Test-Set")

# Text vectorization
vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

X_train = vectorizer.fit_transform(train_df["Query"])

# Recommendation function
def recommend_assessment(query):
    query_vec = vectorizer.transform([query])
    similarity_scores = cosine_similarity(query_vec, X_train)
    best_match_index = similarity_scores.argmax()
    return train_df.iloc[best_match_index]["Assessment_url"]

# Apply to test set
test_df["Predicted_Assessment_url"] = test_df["Query"].apply(recommend_assessment)

# Save output
test_df.to_csv("submission.csv", index=False)

print("Submission file generated successfully: submission.csv")

