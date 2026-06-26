import pandas as pd
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

# ---- Sample Amazon Book Reviews ----
reviews = [
    "This book is absolutely amazing! I loved every page of it.",
    "Terrible book. Complete waste of money. Very disappointed.",
    "It was okay. Nothing special but not bad either.",
    "One of the best books I have ever read! Highly recommend!",
    "Boring and too long. Could not finish it.",
    "Great story, wonderful characters. A must read!",
    "Not what I expected. The ending was very disappointing.",
    "Fantastic book! Changed my perspective on life.",
    "Average book. Some parts were good, some were dull.",
    "Absolutely loved it! Will read again and again.",
    "Worst book ever. Do not waste your time.",
    "Pretty good read. Enjoyed the storyline overall.",
    "Masterpiece! Every word was perfectly written.",
    "Too confusing and hard to follow. Not recommended.",
    "Decent book. Worth reading once."
]

# ---- Analyze Sentiment ----
analyzer = SentimentIntensityAnalyzer()

results = []
for review in reviews:
    # VADER scores
    scores = analyzer.polarity_scores(review)
    compound = scores["compound"]

    # Classify sentiment
    if compound >= 0.05:
        sentiment = "Positive"
    elif compound <= -0.05:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    # TextBlob subjectivity
    blob = TextBlob(review)
    subjectivity = blob.sentiment.subjectivity

    results.append({
        "Review": review[:50] + "...",
        "Compound Score": round(compound, 3),
        "Sentiment": sentiment,
        "Subjectivity": round(subjectivity, 3)
    })

# ---- Create DataFrame ----
df = pd.DataFrame(results)
print("=== Sentiment Analysis Results ===")
print(df.to_string(index=False))

# ---- Save to CSV ----
df.to_csv("sentiment_results.csv", index=False)
print("\nResults saved to sentiment_results.csv")

# ---- Chart 1: Sentiment Count ----
plt.figure(figsize=(8,5))
colors = {"Positive":"#2ecc71","Neutral":"#f39c12","Negative":"#e74c3c"}
sentiment_counts = df["Sentiment"].value_counts()
plt.bar(sentiment_counts.index,
        sentiment_counts.values,
        color=[colors[s] for s in sentiment_counts.index])
plt.title("Sentiment Distribution of Book Reviews", fontsize=14, fontweight="bold")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.savefig("sentiment_distribution.png", bbox_inches="tight")
plt.show()
print("Chart 1 saved!")

# ---- Chart 2: Compound Score per Review ----
plt.figure(figsize=(12,6))
bar_colors = ["#2ecc71" if s=="Positive"
              else "#e74c3c" if s=="Negative"
              else "#f39c12"
              for s in df["Sentiment"]]
plt.barh(range(len(df)), df["Compound Score"], color=bar_colors)
plt.yticks(range(len(df)), [r[:30]+"..." for r in reviews], fontsize=8)
plt.xlabel("Compound Sentiment Score")
plt.title("Sentiment Score for Each Review", fontsize=14, fontweight="bold")
plt.axvline(x=0, color="black", linestyle="--", linewidth=0.8)
plt.tight_layout()
plt.savefig("sentiment_scores.png", bbox_inches="tight")
plt.show()
print("Chart 2 saved!")

print("\nSentiment Analysis Complete!")
print(f"Positive reviews: {len(df[df['Sentiment']=='Positive'])}")
print(f"Neutral reviews:  {len(df[df['Sentiment']=='Neutral'])}")
print(f"Negative reviews: {len(df[df['Sentiment']=='Negative'])}")