# Fake News Detection using Machine Learning

## Overview
This project builds a binary classifier to detect fake news articles using
TF-IDF vectorization and Logistic Regression.

## Dataset
Fake and Real News Dataset (Kaggle)
- Fake news labeled as 1
- Real news labeled as 0

## Model
- TF-IDF (max_df=0.7, stop_words=english)
- Logistic Regression

## Results
Accuracy: ~95%

## Limitations
- Model learns writing style, not factual truth
- Fails on satire and clickbait
- Cannot verify real-world facts
- English-only

## How to Run
1. Install dependencies:
   pip install -r requirements.txt

2. Train the model:
   python train.py

3. Predict:
   python predict.py "Your news text here"
