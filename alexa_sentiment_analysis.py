"""
Customer Review Sentiment Analysis — Amazon Alexa Reviews
------------------------------------------------------------
Source data : Amazon Alexa Reviews (Kaggle), TSV format
Approach    : Sample 1000 rows (stratified by star rating, so the
              sample keeps the same rating mix as the full dataset),
              then score each review with VADER and compare the
              predicted sentiment against the actual star rating.

VADER (Valence Aware Dictionary and sEntiment Reasoner) is built for
short, informal text like reviews - it understands negation ("not
good"), intensity ("SO good!!!"), and punctuation, without needing
any model training.
"""

import pandas as pd
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

INPUT_FILE = "amazon_alexa.tsv"     # place this file in the same folder as the script
SAMPLE_SIZE = 1000
RANDOM_SEED = 42                     # fixed seed = same 1000 rows every time you run it

# ---------------------------------------------------------
# STEP 1: Load the full dataset
# ---------------------------------------------------------
df_full = pd.read_csv(INPUT_FILE, sep="\t", encoding="utf-8-sig")
df_full = df_full.dropna(subset=["verified_reviews"])
df_full = df_full[df_full["verified_reviews"].str.strip() != ""]

print(f"Full dataset loaded: {len(df_full)} reviews")
print("Rating distribution (full data):")
print(df_full["rating"].value_counts().sort_index())

# ---------------------------------------------------------
# STEP 2: Sample 1000 rows, stratified by rating
# ---------------------------------------------------------
# Stratified sampling keeps the same proportion of 1-star, 2-star,
# ... 5-star reviews in the sample as in the full dataset, instead
# of accidentally grabbing mostly 5-star reviews.
frac = SAMPLE_SIZE / len(df_full)
sampled_parts = [
    group.sample(frac=frac, random_state=RANDOM_SEED)
    for _, group in df_full.groupby("rating")
]
df = pd.concat(sampled_parts).reset_index(drop=True)

# Trim/pad to exactly SAMPLE_SIZE in case rounding left a few extra/short
if len(df) > SAMPLE_SIZE:
    df = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_SEED).reset_index(drop=True)
elif len(df) < SAMPLE_SIZE:
    remaining = df_full.drop(df.index.intersection(df_full.index))
    extra = df_full.sample(n=SAMPLE_SIZE - len(df), random_state=RANDOM_SEED)
    df = pd.concat([df, extra]).drop_duplicates().reset_index(drop=True)
    df = df.head(SAMPLE_SIZE)

print(f"\nSampled {len(df)} rows for analysis")
print("Rating distribution (sample):")
print(df["rating"].value_counts().sort_index())

# ---------------------------------------------------------
# STEP 3: Score each review with VADER
# ---------------------------------------------------------
analyzer = SentimentIntensityAnalyzer()


def get_sentiment(text):
    score = analyzer.polarity_scores(str(text))["compound"]
    if score >= 0.05:
        label = "Positive"
    elif score <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"
    return pd.Series([score, label])


df[["sentiment_score", "sentiment_label"]] = df["verified_reviews"].apply(get_sentiment)


# Map the actual star rating to a ground-truth label, so we can check
# how well VADER's guess lines up with what the customer actually rated.
def rating_to_truth(r):
    if r >= 4:
        return "Positive"
    elif r == 3:
        return "Neutral"
    else:
        return "Negative"


df["actual_label"] = df["rating"].apply(rating_to_truth)
df["match"] = df["sentiment_label"] == df["actual_label"]

# ---------------------------------------------------------
# STEP 4: Print summary
# ---------------------------------------------------------
print("\n" + "=" * 70)
print("SENTIMENT SUMMARY (VADER predictions on 1000 sampled reviews)")
print("=" * 70)
counts = df["sentiment_label"].value_counts()
total = len(df)
for label in ["Positive", "Neutral", "Negative"]:
    n = counts.get(label, 0)
    print(f"{label:>8}: {n} reviews ({n / total:.0%})")

accuracy = df["match"].mean()
print(f"\nAgreement with star-rating-based label: {accuracy:.1%}")
print("(VADER label vs. rating-derived label: 4-5 stars = Positive, "
      "3 = Neutral, 1-2 = Negative)")

print("\nSample of scored reviews:")
print(df[["rating", "sentiment_label", "sentiment_score", "verified_reviews"]].head(10).to_string(index=False))

# ---------------------------------------------------------
# STEP 5: Visualize
# ---------------------------------------------------------
colors = {"Positive": "#4CAF50", "Neutral": "#FFC107", "Negative": "#F44336"}
label_order = ["Positive", "Neutral", "Negative"]
counts = counts.reindex(label_order, fill_value=0)

fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# 1. Bar chart of predicted sentiment
axes[0, 0].bar(counts.index, counts.values, color=[colors[l] for l in counts.index])
axes[0, 0].set_title("Predicted Sentiment (VADER) — Count")
axes[0, 0].set_ylabel("Number of Reviews")
for i, v in enumerate(counts.values):
    axes[0, 0].text(i, v + 5, str(v), ha="center", fontweight="bold")

# 2. Pie chart of predicted sentiment
axes[0, 1].pie(
    counts.values, labels=counts.index, autopct="%1.0f%%",
    colors=[colors[l] for l in counts.index], startangle=90,
)
axes[0, 1].set_title("Predicted Sentiment Distribution")

# 3. Star rating distribution in the sample
rating_counts = df["rating"].value_counts().sort_index()
axes[1, 0].bar(rating_counts.index.astype(str), rating_counts.values, color="#2196F3")
axes[1, 0].set_title("Star Rating Distribution (Sample)")
axes[1, 0].set_xlabel("Star Rating")
axes[1, 0].set_ylabel("Number of Reviews")

# 4. VADER sentiment score distribution
axes[1, 1].hist(df["sentiment_score"], bins=30, color="#9C27B0", edgecolor="white")
axes[1, 1].axvline(0, color="black", linestyle="--", linewidth=1)
axes[1, 1].set_title("VADER Compound Score Distribution")
axes[1, 1].set_xlabel("Sentiment Score (-1 to +1)")
axes[1, 1].set_ylabel("Number of Reviews")

plt.tight_layout()
plt.savefig("alexa_sentiment_analysis.png", dpi=150)
print("\nCharts saved as alexa_sentiment_analysis.png")

# ---------------------------------------------------------
# STEP 6: Save the 1000-row scored dataset
# ---------------------------------------------------------
output_cols = ["rating", "date", "variation", "verified_reviews",
                "sentiment_score", "sentiment_label", "actual_label", "match"]
df[output_cols].to_csv("alexa_reviews_1000_scored.csv", index=False)
print("Scored 1000-row dataset saved as alexa_reviews_1000_scored.csv")
