# Netflix Insights — Data Science and Content Recommendation Project

## 1. Project Overview
Netflix Insights is an end-to-end Data Science application that explores a Netflix titles catalogue, extracts descriptive insights, recommends similar titles using content metadata, and presents the results in an interactive dashboard.

## 2. Objectives
- Prepare the catalogue for analysis through data-quality checks and preprocessing.
- Explore patterns in content types, release years, countries, and categories.
- Develop a metadata-based content similarity recommender.
- Present analysis and recommendations through an interactive application.
- Inspect recommendation outputs using transparent proxy diagnostics.

## 3. Dataset Description
The supplied dataset contains **8,790 rows and 10 columns**: `show_id`, `type`, `title`, `director`, `country`, `date_added`, `release_year`, `rating`, `duration`, and `listed_in`. It represents a catalogue snapshot and does not contain user-level viewing history or feedback.

## 4. Data Preprocessing and Quality Checks
The data was loaded using Pandas. Text fields were normalized by trimming whitespace, blank strings were treated as missing values, `date_added` was parsed as a date, and exact duplicate rows were checked. Descriptive categorical fields were prepared to use an explicit `Unknown` label when needed.

The dataset inspection reported **zero missing values and zero exact duplicate rows** in the supplied dataset. Therefore, no records were removed and no missing values required imputation. The prepared data is stored in `data/netflix_cleaned.csv`.

## 5. Exploratory Data Analysis
The project explores and visualizes:
- Movies versus TV Shows
- Titles by release year
- Top countries represented in the catalogue
- Top content categories
- Catalogue additions by year using the `date_added` field

Charts are stored in the `outputs/` folder. Country and category values are multi-label fields; a title can contribute to more than one label count, so these counts are not mutually exclusive.

## 6. Content-Based Recommendation System
The recommender uses `type`, `director`, `country`, and `listed_in` as metadata features. The fields are combined into a text representation, TF-IDF converts the text into weighted vectors, and cosine similarity ranks titles by metadata similarity. The application returns up to five distinct title recommendations.

This is a content-based baseline. It does not use viewer behavior, ratings, clicks, or personalized user profiles.

## 7. Interactive Dashboard
The Streamlit dashboard provides:
- Content-type and release-year filters
- Catalogue summary metrics
- Content-type and release-year visualizations
- Country and category analysis
- Catalogue-addition timeline and a dynamically calculated insight
- Similar-title recommendations
- Filtered catalogue preview
- Downloadable filtered CSV data

Run the application with:

```bash
streamlit run app.py
```

## 8. Recommendation Diagnostics
The script `src/evaluate_recommendations.py` evaluates a small set of example titles using proxy diagnostics:
- Mean cosine similarity among the top recommendations
- Mean genre Jaccard overlap between the selected title and recommendations
- Number and ratio of unique recommended titles

These metrics describe metadata similarity and recommendation-list diversity. Since the dataset does not contain ground-truth relevance labels or user feedback, they should **not** be interpreted as recommendation accuracy or user satisfaction.

Run:

```bash
python src/evaluate_recommendations.py
```

The results are saved to `outputs/recommendation_evaluation.csv`.

## 9. Key Findings
- Total titles after preprocessing: **8,790**.
- Movies: **6,126**; TV Shows: **2,664**.
- Most frequent country label: **United States** (3,240 title-country occurrences).
- Most frequent category label: **International Movies** (2,752 title-category occurrences).
- Country and category counts are multi-label counts because individual records can contain more than one value.

## 10. Limitations
- The dataset is a static catalogue snapshot, not live Netflix data.
- It contains no user ratings, watch time, clicks, or preference data.
- Recommendations are based on metadata and may reflect incomplete or broad metadata matches.
- Proxy diagnostics do not establish actual relevance or user satisfaction.
- Exploratory trends are descriptive and should not be treated as causal or predictive conclusions.

## 11. Conclusion and Future Scope
Netflix Insights demonstrates a complete Data Science workflow, from preparing and exploring structured data to implementing a metadata-based recommender and communicating findings through an interactive dashboard. Future work could include user-feedback data, more rigorous relevance evaluation, richer recommendation features, and periodic dataset updates.
