import pandas as pd
from sklearn.preprocessing import MinMaxScaler


class SentimentReranker:
    def __init__(self):
        self.scaler = MinMaxScaler()

    def rerank(self, hybrid_recs: pd.DataFrame, sentiment_df: pd.DataFrame, movies_df: pd.DataFrame):
        """
        Combine hybrid score with sentiment
        """

        # Map movieId
        merged = pd.merge(hybrid_recs, movies_df, on="title")
        merged = pd.merge(merged, sentiment_df, on="movieId", how="left")

        merged["sentiment"] = merged["sentiment"].fillna(0)

        # Normalize sentiment
        merged["sentiment"] = self.scaler.fit_transform(
            merged[["sentiment"]]
        )

        # Final score
        merged["final_score"] = (
            0.8 * merged["final_score"] +
            0.2 * merged["sentiment"]
        )

        return merged.sort_values(by="final_score", ascending=False)[
            ["title", "final_score"]
        ]