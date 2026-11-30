
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "netflix_cleaned.csv")

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# Create and save bar charts
def save_bar(series, title, xlabel, filename, horizontal=False):
    plt.figure(figsize=(10, 6))

    if horizontal:
        series.sort_values().plot(kind="barh")
    else:
        series.plot(kind="bar")

    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel(xlabel, fontsize=11)
    plt.ylabel("Number of Titles", fontsize=11)
    plt.grid(axis="x" if horizontal else "y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=200)
    plt.close()


# 1. Content type distribution
content_counts = df["type"].value_counts()

save_bar(
    content_counts,
    "Distribution of Movies and TV Shows on Netflix",
    "Content Type",
    "content_type_distribution.png"
)


# 2. Top 10 countries
countries = (
    df.loc[df["country"] != "Unknown", "country"]
    .str.split(", ")
    .explode()
    .value_counts()
    .head(10)
)

save_bar(
    countries,
    "Top 10 Countries Producing Netflix Content",
    "Number of Titles",
    "top_countries.png",
    horizontal=True
)


# 3. Top 10 categories
categories = (
    df.loc[df["listed_in"] != "Unknown", "listed_in"]
    .str.split(", ")
    .explode()
    .value_counts()
    .head(10)
)

save_bar(
    categories,
    "Most Popular Categories on Netflix",
    "Number of Titles",
    "top_genres.png",
    horizontal=True
)


# 4. Release year trend
yearly = df.groupby("release_year").size().sort_index()

plt.figure(figsize=(10, 6))
plt.plot(yearly.index, yearly.values, marker="o", markersize=3)

plt.title("Netflix Content Distribution by Release Year",
          fontsize=14, fontweight="bold")
plt.xlabel("Release Year", fontsize=11)
plt.ylabel("Number of Titles", fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "release_year_trend.png", dpi=200)
plt.close()

print("Exploratory Data Analysis completed successfully!")
print("Four charts saved in the outputs folder.")
