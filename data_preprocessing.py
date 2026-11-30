
import pandas as pd
from pathlib import Path

# Set project paths
ROOT = Path(__file__).resolve().parents[1]
input_file = ROOT / "data" / "Dataset.csv"
output_file = ROOT / "data" / "netflix_cleaned.csv"

# Load the Netflix dataset
df = pd.read_csv(input_file)

print("Original dataset shape:", df.shape)

# Remove extra spaces from text columns
for column in df.select_dtypes(include=["object", "str"]).columns:
    df[column] = df[column].apply(
        lambda value: value.strip() if isinstance(value, str) else value
    )

# Convert date column
df["date_added"] = pd.to_datetime(
    df["date_added"], errors="coerce"
)

# Check and remove duplicate records
print("Duplicate records:", df.duplicated().sum())
df = df.drop_duplicates()

# Handle missing values in descriptive columns
columns_to_fill = [
    "director", "country", "rating", "duration", "listed_in"
]

for column in columns_to_fill:
    df[column] = df[column].fillna("Unknown")

# Save cleaned dataset
df.to_csv(output_file, index=False, date_format="%Y-%m-%d")

print("Cleaned dataset shape:", df.shape)
print("Missing values after cleaning:")
print(df.isnull().sum())

print("Cleaned dataset saved successfully!")
