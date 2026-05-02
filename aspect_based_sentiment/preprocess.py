import pandas as pd
import re
import numpy as np


def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+|www.\S+', '', text)
    text = re.sub(r'[^a-zA-Z0-9\s.,!?\']', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower()


def safe_float_convert(value):
    """
    Safely converts rating strings to floats, handling symbols like '|'.
    """
    try:
        # Remove any non-numeric characters except the decimal point
        clean_val = re.sub(r'[^0-9.]', '', str(value))
        if clean_val == "" or clean_val == ".":
            return 3.0  # Default to neutral for invalid data
        return float(clean_val)
    except ValueError:
        return 3.0


def extract_aspect_and_sentiment(row):
    """
    Refined logic: Uses the last part of the 'category' string as the Aspect
    to better align with the ABSA papers' methodology.
    """
    # 1. Extract Sentiment from Rating
    raw_rating = row['rating']
    rating = safe_float_convert(raw_rating)

    if rating <= 3.0:
        sentiment = 0  # Negative
    elif 3.0 < rating <= 4.0:
        sentiment = 1  # Neutral
    else:
        sentiment = 2  # Positive

    # 2. Extract Aspect from Category (e.g., 'Cables' from 'Accessories|Cables')
    category = str(row['category']) if 'category' in row else "General"
    # Take the most specific category part (the last one after '|')
    aspect = category.split('|')[-1] if '|' in category else category

    return pd.Series({'aspect': aspect.lower(), 'sentiment': sentiment})


def main():
    print("Loading raw amazon.csv dataset...")
    try:
        # Some Amazon CSVs use different encodings
        df = pd.read_csv('amazon.csv', encoding='utf-8')
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return

    # Identify the correct columns in your CSV
    text_col = 'review_content' if 'review_content' in df.columns else 'about_product'

    print("Cleaning text data...")
    df['cleaned_text'] = df[text_col].apply(clean_text)
    df = df[df['cleaned_text'] != ""].reset_index(drop=True)

    print("Formatting data for ABSA task (Safe Conversion)...")
    # Apply the fix for the rating conversion and aspect extraction
    extracted_features = df.apply(extract_aspect_and_sentiment, axis=1)
    df = pd.concat([df, extracted_features], axis=1)

    # Select only necessary columns
    final_df = df[['cleaned_text', 'aspect', 'sentiment']]
    final_df.columns = ['review', 'aspect', 'sentiment']

    output_file = 'amazon_cleaned.csv'
    final_df.to_csv(output_file, index=False)
    print(f"Preprocessing complete. Cleaned data saved to {output_file}")
    print(f"Sample of processed data:\n{final_df.head()}")


if __name__ == "__main__":
    main()