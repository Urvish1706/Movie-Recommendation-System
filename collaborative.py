import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class CollaborativeRecommender:

    def __init__(self):
        self.movies = pd.read_csv("dataset/movies.csv")
        self.ratings = pd.read_csv("dataset/ratings.csv")

        self.matrix = self.ratings.pivot_table(
            index="movieId",
            columns="userId",
            values="rating"
        ).fillna(0)

    def recommend(self, title, top_n=10):

        movie = self.movies[
            self.movies["title"] == title
        ]

        if movie.empty:
            return pd.DataFrame()

        movie_id = movie.iloc[0]["movieId"]

        if movie_id not in self.matrix.index:
            return pd.DataFrame()

        scores = cosine_similarity(
            self.matrix.loc[[movie_id]],
            self.matrix
        ).flatten()

        result = pd.DataFrame({
            "movieId": self.matrix.index,
            "score": scores
        })

        result = result[
            (result["movieId"] != movie_id)
            & (result["score"] > 0)
        ]

        result = result.merge(
            self.movies, on="movieId"
        )

        return result.sort_values(
            "score", ascending=False
        ).head(top_n).reset_index(drop=True)