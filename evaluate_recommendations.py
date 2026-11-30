"""Proxy evaluation for the metadata-based Netflix recommender.

There are no viewer ratings, watch-history events, clicks, or relevance labels
in this catalogue. These are diagnostic proxy metrics, not ground-truth accuracy.
"""
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "netflix_cleaned.csv"
OUTPUT = ROOT / "outputs" / "recommendation_evaluation.csv"
df = pd.read_csv(DATA).fillna("Unknown")
features = ["type", "director", "country", "listed_in"]
combined = df[features].astype(str).agg(" ".join, axis=1)
matrix = TfidfVectorizer(stop_words="english").fit_transform(combined)

def genre_set(value):
    return {x.strip().casefold() for x in str(value).split(",") if x.strip() and x != "Unknown"}

def evaluate_title(title, k=5):
    matches = df.index[df["title"].astype(str).str.casefold() == title.casefold()].tolist()
    if not matches:
        return None
    idx = matches[0]
    sims = cosine_similarity(matrix[idx], matrix).flatten()
    ranked = sims.argsort()[::-1]
    chosen, seen = [], set()
    for candidate in ranked:
        if candidate == idx:
            continue
        name = str(df.iloc[candidate]["title"])
        if name in seen:
            continue
        seen.add(name)
        chosen.append(candidate)
        if len(chosen) == k:
            break
    if not chosen:
        return None
    base_genres = genre_set(df.iloc[idx]["listed_in"])
    overlaps = []
    for j in chosen:
        other = genre_set(df.iloc[j]["listed_in"])
        union = base_genres | other
        overlaps.append(len(base_genres & other) / len(union) if union else 0.0)
    unique_count = len({str(df.iloc[j]["title"]) for j in chosen})
    return {
        "Input Title": title,
        "Recommendations Evaluated": len(chosen),
        "Mean Cosine Similarity": round(float(sims[chosen].mean()), 4),
        "Mean Genre Jaccard Overlap": round(float(pd.Series(overlaps).mean()), 4),
        "Unique Recommended Titles": unique_count,
        "Unique Recommendation Ratio": round(unique_count / len(chosen), 4),
    }

sample_titles = ["Ganglands", "Stranger Things", "The Queen's Gambit", "Breaking Bad", "The Witcher"]
rows = [result for title in sample_titles if (result := evaluate_title(title)) is not None]
results = pd.DataFrame(rows)
if results.empty:
    print("No sample titles found. Edit sample_titles in this script.")
else:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT, index=False)
    print(results.to_string(index=False))
    print(f"\nSaved: {OUTPUT}")
    print("Proxy metrics describe metadata similarity/diversity only; they do not establish user relevance.")
