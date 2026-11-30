# Netflix Insights 🎬

An end-to-end Data Science project that explores the Netflix content catalogue, uncovers content trends, and recommends similar titles using metadata-based similarity. The project presents its findings through an interactive Streamlit dashboard.

## Dashboard Preview

![Dashboard Overview](01_dashboard_overview.png)

![Country and Category Analysis](02_country_and_category_analysis.png)

![Business Insights and Recommender](03_business_insights_and_recommender.png)

![Filtered Catalogue and Download](04_filtered_catalogue_and_download.png)

![Recommendation Example](05_recommendation_results_ganglands.png)

## Features

- Data preprocessing and quality checks
- Exploratory data analysis of content types, release years, countries, and categories
- Analysis of Netflix catalogue additions over time
- Content-based recommendations using TF-IDF and cosine similarity
- Interactive dashboard with filters and summary metrics
- Dynamic business insights
- Catalogue preview and filtered CSV download
- Recommendation similarity and diversity evaluation

## Dataset

The project uses a Netflix titles dataset containing **8,790 records and 10 columns**.

The dataset includes information such as title, content type, director, country, release year, rating, duration, and genre/category.

This dataset represents a catalogue snapshot and does not contain user viewing history, ratings, or watch-time information.

## Project Workflow

**Data Preprocessing:** Cleaning and preparing the dataset, handling missing values, checking duplicates, and processing dates.

**Exploratory Data Analysis:** Analyzing content distribution, release-year trends, countries, and categories using visualizations.

**Content Recommendation:** Using metadata features and TF-IDF vectorization to calculate cosine similarity and recommend similar titles.

**Interactive Dashboard:** Presenting visualizations, insights, filters, catalogue information, and recommendations through Streamlit.

**Evaluation:** Examining recommendation similarity, genre overlap, and recommendation diversity using proxy metrics.

## Recommendation System

The recommendation system uses the following metadata:

- Content type
- Director
- Country
- Genre/category

TF-IDF converts the combined metadata into numerical feature vectors. Cosine similarity is then used to identify and rank titles with similar content characteristics.

Since the dataset does not contain ground-truth relevance labels or user feedback, the evaluation metrics are diagnostic measures rather than actual recommendation accuracy.

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/charviii0421/netflix-insights.git
cd netflix-insights
```

### 2. Create a virtual environment

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS/Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the dashboard

```bash
streamlit run app.py
```

## Technology Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit

## Limitations

- The dataset is a static catalogue snapshot.
- Recommendations are based on metadata rather than user preferences or viewing history.
- Evaluation metrics measure metadata similarity and diversity, not actual user satisfaction.
- The analysis is descriptive and does not predict future Netflix content trends.
