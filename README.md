# Netflix Insights 🎬

An end-to-end Data Science project exploring the Netflix catalogue, uncovering content patterns, and recommending similar titles using metadata. The results are presented in an interactive Streamlit dashboard.

## Dashboard Preview

![Dashboard overview](Screenshots/01_dashboard_overview.png)

![Country and category analysis](Screenshots/02_country_and_category_analysis.png)

![Business insights and recommender](Screenshots/03_business_insights_and_recommender.png)

![Filtered catalogue and download](Screenshots/04_filtered_catalogue_and_download.png)

![Recommendation example](Screenshots/05_recommendation_results_ganglands.png)

## Features
- Data preprocessing and data-quality checks
- Exploratory analysis of content type, release year, country, and category
- Catalogue-addition timeline based on `date_added`
- Content-based recommendations using TF-IDF and cosine similarity
- Interactive filters and summary metrics
- Dynamic descriptive business insights
- Catalogue preview and filtered CSV download
- Offline proxy evaluation of recommendation similarity and diversity

## Dataset
The project uses the supplied Netflix titles catalogue (`data/Dataset.csv`) and prepared dataset (`data/netflix_cleaned.csv`). The dataset contains **8,790 records and 10 columns**. It is a catalogue snapshot—not user viewing behavior, ratings, or watch-time data.

## Workflow
1. **Preprocessing:** normalize text, parse dates, check duplicates, and prepare descriptive fields.
2. **Exploratory Analysis:** examine content types, release years, country labels, and categories.
3. **Recommendation:** combine metadata fields (`type`, `director`, `country`, and `listed_in`), vectorize with TF-IDF, and rank titles using cosine similarity.
4. **Dashboard:** explore the catalogue, visualizations, insights, and recommendations through Streamlit.
5. **Evaluation:** run proxy diagnostics for average similarity, genre overlap, and recommendation uniqueness. Since the dataset has no ground-truth relevance labels, these are diagnostic metrics—not recommendation accuracy.

## Run Locally

```bash
python -m venv .venv
```

**Windows:**
```bash
.venv\\Scripts\\activate
```

**macOS/Linux:**
```bash
source .venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

Run the workflow scripts:
```bash
python src/data_preprocessing.py
python src/exploratory_analysis.py
python src/recommendation_system.py
python src/evaluate_recommendations.py
```

Launch the dashboard:
```bash
streamlit run app.py
```

## Recommendation Evaluation

```bash
python src/evaluate_recommendations.py
```

The evaluation writes `outputs/recommendation_evaluation.csv` and reports:
- Mean cosine similarity of the top recommendations
- Mean Jaccard overlap between input and recommended genres
- Number and ratio of unique recommended titles

These metrics help inspect the system's metadata similarity and output diversity. They cannot prove real user satisfaction or relevance without user feedback or labeled data.

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. Sign in to Streamlit Community Cloud with GitHub and create a new app.
3. Select the repository and branch.
4. Set the main file path to `app.py`.
5. Deploy. Keep the dataset files included in the repository so the app can read them.

See Streamlit's official deployment guide: https://docs.streamlit.io/deploy/streamlit-community-cloud

## Repository Structure

```text
Netflix_Data_Science_Internship/
├── app.py
├── requirements.txt
├── README.md
├── PROJECT_REPORT.md
├── data/
│   ├── Dataset.csv
│   └── netflix_cleaned.csv
├── src/
│   ├── data_preprocessing.py
│   ├── exploratory_analysis.py
│   ├── recommendation_system.py
│   └── evaluate_recommendations.py
├── outputs/
└── Screenshots/
```

## Technology Stack
Python · Pandas · NumPy · Matplotlib · Scikit-learn · Streamlit

## Limitations
- Catalogue data is a static snapshot and may not represent current Netflix availability.
- Recommendations use metadata only; no viewing history, ratings, clicks, or preferences are available.
- Proxy evaluation is not a substitute for user-based or ground-truth evaluation.
- Trends are descriptive and do not establish causation or predict future additions.
