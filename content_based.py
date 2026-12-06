
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentRecommender:

    def __init__(self):
        self.movies = pd.read_csv("dataset/movies.csv")
        tags = pd.read_csv("dataset/tags.csv")

        tags["tag"] = tags["tag"].fillna("").astype(str)

        tags = tags.groupby("movieId")["tag"].apply(
            lambda x: " ".join(x)
        ).reset_index()

        self.movies = self.movies.merge(
            tags, on="movieId", how="left"
        )

        self.movies["tag"] = self.movies["tag"].fillna("")

        self.movies["features"] = (
            self.movies["genres"].str.replace("|", " ", regex=False)
            + " " + self.movies["tag"]
        )

        self.vectorizer = TfidfVectorizer(
            stop_words="english"
        )

        self.matrix = self.vectorizer.fit_transform(
            self.movies["features"]
        )

    def recommend(self, title, top_n=10):

        matches = self.movies.index[
            self.movies["title"] == title
        ].tolist()

        if not matches:
            return pd.DataFrame()

        index = matches[0]

        scores = cosine_similarity(
            self.matrix[index], self.matrix
        ).flatten()

        indices = scores.argsort()[::-1]
        indices = indices[indices != index][:top_n]

        result = self.movies.iloc[indices][
            ["movieId", "title", "genres"]
        ].copy()

        result["score"] = scores[indices]

        return result.reset_index(drop=True)
