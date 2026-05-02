# MarketMind - Model 4: Competitive & Feature Analysis

This module performs Aspect-Based Sentiment Analysis (ABSA) on Amazon sales data to extract feature-level business intelligence.

## 📋 Methodology 
Following the research in *Aspect-Based Sentiment Analysis for Product Reviews using DistilBERT*, this model uses a **DistilBERT-base-uncased** architecture. It treats the problem as a sentence-pair classification task:
- **Input Format**: `[CLS] Review Content [SEP] Aspect Name [SEP]`
- **Objective**: Predict the sentiment score (Negative, Neutral, Positive) specifically for the given aspect.

## 🛠️ Components
1. **`preprocess.py`**: Cleans raw CSV data, handles corrupted rating formats (e.g., stripping '|' symbols), and extracts product aspects from category metadata.
2. **`model.py`**: Implements the custom PyTorch Dataset and the fine-tuning architecture for DistilBERT.
3. **`main.py`**: Handles the training pipeline and provides performance metrics (Precision, Recall, F1-Score).

## 🚀 Usage
1. Place your raw `amazon.csv` in the root folder.
2. Run data cleaning: `python preprocess.py`
3. Train and evaluate: `python main.py`