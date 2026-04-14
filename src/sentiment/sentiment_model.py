import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk

nltk.download("vader_lexicon")


class SentimentModel:
    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()

    def compute_sentiment(self, reviews: pd.DataFrame) -> pd.DataFrame:
        """
        Compute sentiment score per movie
        """
        reviews = reviews.copy()

        reviews["sentiment"] = reviews["review"].apply(
            lambda x: self.analyzer.polarity_scores(str(x))["compound"]
        )

        # Aggregate per movie
        sentiment_scores = reviews.groupby("movieId")["sentiment"].mean().reset_index()

        return sentiment_scores