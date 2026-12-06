
import pandas as pd


def load_movies():
    return pd.read_csv("dataset/movies.csv")


def load_ratings():
    return pd.read_csv("dataset/ratings.csv")


def get_genres(movies):
    genres = set()

    for value in movies["genres"]:
        genres.update(value.split("|"))

    genres.discard("(no genres listed)")

    return sorted(genres)


def popular_movies(movies, ratings, top_n=10):
    stats = ratings.groupby("movieId")["rating"].agg(
        ["mean", "count"]
    ).reset_index()

    stats = stats[stats["count"] >= 50]

    result = movies.merge(stats, on="movieId")

    return result.sort_values(
        ["mean", "count"],
        ascending=False
    ).head(top_n)
