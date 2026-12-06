from content_based import ContentRecommender
from collaborative import CollaborativeRecommender


class HybridRecommender:

    def __init__(self, content=None, collaborative=None):

        self.content = content or ContentRecommender()

        self.collaborative = (
            collaborative or CollaborativeRecommender()
        )

    def recommend(self, title, top_n=10):

        content = self.content.recommend(
            title, top_n * 5
        )

        collaborative = self.collaborative.recommend(
            title, top_n * 5
        )

        scores = {}

        for _, row in content.iterrows():
            movie_id = row["movieId"]
            scores[movie_id] = row["score"] * 0.6

        for _, row in collaborative.iterrows():
            movie_id = row["movieId"]

            scores[movie_id] = (
                scores.get(movie_id, 0)
                + row["score"] * 0.4
            )

        ranked = sorted(
            scores,
            key=scores.get,
            reverse=True
        )[:top_n]

        result = self.content.movies.set_index(
            "movieId"
        ).loc[ranked].reset_index()

        result["score"] = result["movieId"].map(scores)

        return result[
            ["movieId", "title", "genres", "score"]
        ]