from src.data.load_data import DataLoader
from src.data.preprocess import Preprocessor
from src.features.build_features import FeatureBuilder
from src.models.content_based import ContentBasedRecommender
from src.models.collaborative import CollaborativeFiltering
from src.models.hybrid import HybridRecommender
from src.sentiment.sentiment_model import SentimentModel
from src.sentiment.reranker import SentimentReranker


def main():
    print("🚀 Starting CINEIQ Pipeline...")

    # Load data
    # Load data
    loader = DataLoader()
    movies, ratings, tags = loader.load_all()

    # Preprocess
    preprocessor = Preprocessor()
    movies = preprocessor.clean_movies(movies)
    ratings = preprocessor.clean_ratings(ratings)

    # Feature engineering
    feature_builder = FeatureBuilder()
    movies_features = feature_builder.create_content_features(movies, tags)

    # Model
    # ===== CONTENT-BASED MODEL =====
    print("\n🎬 Content-Based Recommendations for 'Toy Story':\n")
    recommender = ContentBasedRecommender()
    recommender.fit(movies_features)
    recs = recommender.recommend("toy story")
    print(recs.head(10))


    # ===== COLLABORATIVE FILTERING =====
    cf = CollaborativeFiltering()
    cf.fit(ratings)

    print("\n👤 Collaborative Recommendations for User 1:\n")
    cf_recs = cf.recommend(user_id=1)
    print(cf_recs.head(10))

    # ===== HYBRID MODEL =====
    hybrid = HybridRecommender(
        content_model=recommender,
        cf_model=cf,
        movies_df=movies
    )

    print("\n🔥 Hybrid Recommendations:\n")
    hybrid_recs = hybrid.recommend(title="toy story", user_id=1)
    print(hybrid_recs)

    # ===== SENTIMENT LAYER =====

    # Use tags as pseudo-reviews
    tags_reviews = tags.rename(columns={"tag": "review"})

    sent_model = SentimentModel()
    sentiment_scores = sent_model.compute_sentiment(tags_reviews)

    reranker = SentimentReranker()

    final_recs = reranker.rerank(
        hybrid_recs,
        sentiment_scores,
        movies
    )

    print("\n🧠 Final Recommendations (After Sentiment Re-Ranking):\n")
    print(final_recs)

if __name__ == "__main__":
    main()