import pandas as pd


class FeatureBuilder:
    def __init__(self):
        pass

    def create_content_features(self, movies: pd.DataFrame, tags: pd.DataFrame) -> pd.DataFrame:
        movies = movies.copy()

        # Clean genres
        movies["genres"] = movies["genres"].str.replace("|", " ")

        # Aggregate tags per movie
        tags_grouped = tags.groupby("movieId")["tag"].apply(lambda x: " ".join(x)).reset_index()

        # Merge tags with movies
        movies = pd.merge(movies, tags_grouped, on="movieId", how="left")

        # Fill missing tags
        movies["tag"] = movies["tag"].fillna("")

        # Combine everything into one text feature
        movies["content"] = movies["genres"] + " " + movies["tag"]

        # Lowercase
        movies["content"] = movies["content"].str.lower()
        movies["title"] = movies["title"].str.lower()

        return movies[["movieId", "title", "content"]]