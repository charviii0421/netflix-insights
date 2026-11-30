
import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Project paths
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "netflix_cleaned.csv"

# Dashboard settings
st.set_page_config(
    page_title="Netflix Data Insights",
    page_icon="🎬",
    layout="wide"
)

# Load the cleaned dataset
@st.cache_data
def load_data():
    data = pd.read_csv(DATA)

    data["release_year"] = pd.to_numeric(
        data["release_year"], errors="coerce"
    )
    data["date_added"] = pd.to_datetime(data["date_added"], errors="coerce")
    data["date_added"] = pd.to_datetime(data["date_added"], errors="coerce")

    text_columns = data.select_dtypes(include=["object", "str"]).columns

    for column in text_columns:
        data[column] = data[column].fillna("Unknown")

    return data


df = load_data()

# Dashboard heading
st.title("🎬 Netflix Data Science Insights Dashboard")
st.write(
    "Explore Netflix content, discover trends and find similar titles "
    "using a content-based recommendation system."
)

st.divider()

# Sidebar filters
st.sidebar.header("Dashboard Filters")

type_options = sorted(df["type"].dropna().unique())

type_filter = st.sidebar.multiselect(
    "Select content type",
    type_options,
    default=type_options
)

year_min = int(df["release_year"].min())
year_max = int(df["release_year"].max())

year_range = st.sidebar.slider(
    "Select release year range",
    min_value=year_min,
    max_value=year_max,
    value=(year_min, year_max)
)

# Apply filters
filtered = df[
    df["type"].isin(type_filter)
    & df["release_year"].between(year_range[0], year_range[1])
].copy()

# Key performance indicators
st.subheader("📊 Netflix Catalogue Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Titles", f"{len(filtered):,}")
c2.metric(
    "Movies",
    f"{(filtered['type'] == 'Movie').sum():,}"
)
c3.metric(
    "TV Shows",
    f"{(filtered['type'] == 'TV Show').sum():,}"
)
c4.metric(
    "Release Years",
    f"{filtered['release_year'].nunique():,}"
)

st.divider()

if filtered.empty:
    st.warning("No titles match the selected filters.")
else:

    # Content analysis
    st.subheader("📈 Content Analysis")

    left, right = st.columns(2)

    with left:
        st.write("**Movies vs TV Shows**")

        content_counts = filtered["type"].value_counts()

        st.bar_chart(content_counts)

    with right:
        st.write("**Titles by Release Year**")

        yearly_counts = (
            filtered.groupby("release_year")
            .size()
            .sort_index()
        )

        st.line_chart(yearly_counts)

    st.divider()

    # Catalogue acquisition timeline
    st.subheader("🗓️ Netflix Catalogue Additions Over Time")
    dated_titles = filtered.dropna(subset=["date_added"]).copy()
    if not dated_titles.empty:
        dated_titles["added_year"] = dated_titles["date_added"].dt.year
        additions_by_year = dated_titles.groupby("added_year").size().sort_index()
        st.line_chart(additions_by_year)
        peak_year = int(additions_by_year.idxmax())
        peak_count = int(additions_by_year.max())
        st.info(
            f"**Catalogue-addition insight:** The largest number of titles in the "
            f"currently filtered dataset were added in **{peak_year}** "
            f"({peak_count:,} titles). This reflects the dataset snapshot, not live Netflix activity."
        )
    else:
        st.caption("No valid catalogue-addition dates are available for the selected filters.")

    st.divider()

    # Catalogue acquisition timeline
    st.subheader("🗓️ Netflix Catalogue Additions Over Time")
    dated_titles = filtered.dropna(subset=["date_added"]).copy()
    if not dated_titles.empty:
        dated_titles["added_year"] = dated_titles["date_added"].dt.year
        additions_by_year = dated_titles.groupby("added_year").size().sort_index()
        st.line_chart(additions_by_year)
        peak_year = int(additions_by_year.idxmax())
        peak_count = int(additions_by_year.max())
        st.info(
            f"**Catalogue-addition insight:** The largest number of titles in the "
            f"currently filtered dataset were added in **{peak_year}** "
            f"({peak_count:,} titles). This reflects the dataset snapshot, not live Netflix activity."
        )
    else:
        st.caption("No valid catalogue-addition dates are available for the selected filters.")

    st.divider()

    # Country and category analysis
    st.subheader("🌍 Country and Category Analysis")

    left, right = st.columns(2)

    with left:
        st.write("**Top 10 Content-Producing Countries**")

        country_counts = (
            filtered.loc[
                filtered["country"] != "Unknown", "country"
            ]
            .str.split(", ")
            .explode()
            .value_counts()
            .head(10)
        )

        st.bar_chart(country_counts)

    with right:
        st.write("**Top 10 Netflix Categories**")

        category_counts = (
            filtered.loc[
                filtered["listed_in"] != "Unknown", "listed_in"
            ]
            .str.split(", ")
            .explode()
            .value_counts()
            .head(10)
        )

        st.bar_chart(category_counts)

    st.divider()

    # Business insights
    st.subheader("💡 Business Insights")

    insight1, insight2 = st.columns(2)

    if not content_counts.empty:
        most_common_type = content_counts.idxmax()
        most_common_count = content_counts.max()

        insight1.info(
            f"**Dominant content type:** {most_common_type} "
            f"has the highest number of titles "
            f"({most_common_count:,})."
        )

    if not country_counts.empty:
        top_country = country_counts.index[0]

        insight2.info(
            f"**Leading country:** {top_country} "
            f"has the highest number of titles in the filtered catalogue."
        )

    if not category_counts.empty:
        top_category = category_counts.index[0]

        st.info(
            f"**Popular category:** {top_category} "
            f"is the most frequently listed category in the filtered catalogue."
        )

    st.caption(
        "Insights are calculated from the currently selected filters. "
        "Country and category counts include titles listed under multiple entries."
    )

# Recommendation system
st.divider()
st.subheader("🎯 Content-Based Recommendation System")

st.write(
    "Select a Netflix title to discover other titles with similar "
    "content characteristics."
)

# Build the recommendation model only once
@st.cache_resource
def build_recommendation_model():
    features = ["type", "director", "country", "listed_in"]

    feature_text = (
        df[features]
        .astype(str)
        .agg(" ".join, axis=1)
    )

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(feature_text)

    return matrix


tfidf_matrix = build_recommendation_model()


def recommend_titles(title, number=5):
    matches = df.index[
        df["title"].astype(str).str.casefold() == title.casefold()
    ].tolist()

    if not matches:
        return pd.DataFrame()

    index = matches[0]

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
            "Similarity Score": round(
                float(scores[candidate]), 4
            )
        })

        if len(results) == number:
            break

    return pd.DataFrame(results)


titles = sorted(df["title"].dropna().unique())

selected_title = st.selectbox(
    "Choose a Netflix title",
    titles
)

if st.button("Find Similar Titles", type="primary"):

    recommendations = recommend_titles(selected_title)

    if not recommendations.empty:
        st.success(f"Recommendations for: {selected_title}")
        st.dataframe(
            recommendations,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.warning("No recommendations found for this title.")

# Filtered catalogue
st.divider()
st.subheader("📁 Filtered Netflix Catalogue")

st.write(
    f"Showing {min(len(filtered), 500):,} of "
    f"{len(filtered):,} matching titles."
)

catalogue = filtered[
    [
        "title",
        "type",
        "director",
        "country",
        "release_year",
        "rating",
        "duration",
        "listed_in"
    ]
].head(500)

st.dataframe(
    catalogue,
    use_container_width=True,
    hide_index=True
)

# Download filtered dataset
csv_data = filtered.to_csv(index=False).encode("utf-8")

st.download_button(
    label="⬇️ Download Filtered Dataset",
    data=csv_data,
    file_name="netflix_filtered_data.csv",
    mime="text/csv"
)

st.caption(
    "Netflix Insights | "
    "Data Cleaning • EDA • Recommendation System • Business Insights"
)
