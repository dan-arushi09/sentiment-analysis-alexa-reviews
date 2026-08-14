# Amazon Alexa Reviews — Sentiment Analysis

A Python project that analyzes customer sentiment from real Amazon Alexa product reviews using VADER (Valence Aware Dictionary and sEntiment Reasoner), a lexicon-based sentiment analysis tool built for short, informal text like reviews and social media.

## What it does

- Loads the [Amazon Alexa Reviews dataset](https://www.kaggle.com/datasets/sid321axn/amazon-alexa-reviews) (3,150 real customer reviews)
- Draws a **stratified random sample of 1,000 reviews**, keeping the same star-rating mix as the original dataset
- Scores each review's sentiment using VADER, classifying it as **Positive**, **Neutral**, or **Negative**
- Compares VADER's predictions against the customer's actual star rating to check accuracy
- Generates visualizations: sentiment distribution (bar + pie chart), star rating spread, and VADER score distribution
- Exports the fully scored dataset as a CSV

## Why VADER

VADER doesn't need any model training — it understands negation ("not good"), intensity ("SO good!!!"), and punctuation out of the box, which makes it well suited to short customer reviews.

## Results

On the 1,000-review sample:
- **84% Positive**, **9% Neutral**, **7% Negative**
- **82.5% agreement** between VADER's predicted sentiment and the customer's actual star rating (4-5★ = Positive, 3★ = Neutral, 1-2★ = Negative)

## How to run

```bash
pip install pandas matplotlib vaderSentiment
python alexa_sentiment_analysis.py
```

Make sure `amazon_alexa.tsv` is in the same folder as the script.

## Files

| File | Description |
|---|---|
| `alexa_sentiment_analysis.py` | Main script — loads data, scores sentiment, generates charts |
| `alexa_reviews_1000_scored.csv` | Output — 1,000 reviews with sentiment scores and labels |
| `alexa_sentiment_analysis.png` | Output — sentiment distribution charts |

## Tech stack

- **pandas** — data loading and manipulation
- **matplotlib** — visualizations
- **vaderSentiment** — sentiment scoring
