import pandas as pd

from utils.preprocessing import preprocess_text
from utils.preprocessing import get_sentiment_label

print("Loading Dataset...")

df = pd.read_csv(
    'data/Amazon_Reviews.csv',
    engine='python',
    encoding='latin1',
    on_bad_lines='skip'
)

# Convert rating column to numeric
# Extract numeric rating from text

# Convert rating column

df['Rating'] = (
    df['Rating']
    .astype(str)
    .str.extract(r'(\d)')
    .astype(float)
)

# Remove invalid rows
df.dropna(subset=['Rating'], inplace=True)

# Select required columns
df = df[['Rating', 'Review Title', 'Review Text']]

# Remove null rows
df.dropna(inplace=True)

# Combine review title + text
df['Full_Review'] = (
    df['Review Title'].astype(str) + ' ' +
    df['Review Text'].astype(str)
)

# Generate sentiment labels
df['Sentiment'] = df['Rating'].apply(get_sentiment_label)

# Preprocess text
df['Cleaned_Text'] = df['Full_Review'].apply(preprocess_text)

# Save cleaned dataset
df.to_csv('data/cleaned_reviews.csv', index=False)

print("Dataset cleaned successfully!")
