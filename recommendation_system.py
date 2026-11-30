
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "netflix_cleaned.csv"

# Load the cleaned dataset
df = pd.read_csv(DATA).fillna("Unknown")

# Select features for finding similar content
features = ["type", "director", "country", "listed_in"]

df["combined_features"] = df[features].astype(str).agg(" ".join, axis=1)

# Convert text features into numerical vectors
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(df["combined_features"])


def recommend(title, number=5):
    title = title.strip()

    if not title:
        raise ValueError("Please enter a Netflix title.")

    matches = df.index[
        df["title"].str.casefold() == title.casefold()
    ].tolist()

    if not matches:
        suggestions = (
            df[df["title"].str.contains(title, case=False, na=False)]
            ["title"]
            .drop_duplicates()
            .head(10)
            .tolist()
        )

        raise ValueError(
            f"Title not found. Similar titles: {suggestions}"
        )

    index = matches[0]

    # Calculate similarity with other titles
    scores = cosine_similarity(
        tfidf_matrix[index], tfidf_matrix
    ).flatten()

    ranked_indices = scores.argsort()[::-1]

    results = []
    seen_titles = set()

    for candidate in ranked_indices:

        if candidate == index:
            continue

        recommended_title = df.iloc[candidate]["title"]

        if recommended_title in seen_titles:
            continue

        seen_titles.add(recommended_title)

        results.append({
            "Title": recommended_title,
            "Type": df.iloc[candidate]["type"],
            "Categories": df.iloc[candidate]["listed_in"],
            "Similarity Score": round(float(scores[candidate]), 4)
        })

        if len(results) == number:
            break

    return pd.DataFrame(results)


if __name__ == "__main__":
    selected = input("Enter a Netflix title: ")

    try:
        recommendations = recommend(selected)

        print("\nRecommended titles:\n")
        print(recommendations.to_string(index=False))

    except ValueError as error:
        print(error)
