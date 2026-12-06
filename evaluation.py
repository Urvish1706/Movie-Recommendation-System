import pandas as pd
from collaborative import CollaborativeRecommender

model = CollaborativeRecommender()

ratings = pd.read_csv("dataset/ratings.csv")
movies = pd.read_csv("dataset/movies.csv")

# Hold out each eligible user's latest rating
ratings = ratings.sort_values("timestamp")

eligible = ratings.groupby("userId").size()
eligible = eligible[eligible >= 5].index

test = ratings[
    ratings["userId"].isin(eligible)
].groupby("userId").tail(1)

train = ratings.drop(test.index)

model.matrix = train.pivot_table(
    index="movieId",
    columns="userId",
    values="rating"
).fillna(0)

titles = movies.set_index("movieId")["title"]

hits = 0
total = 0
top_n = 10

for row in test.itertuples():

    if row.rating < 4:
        continue

    history = train[
        (train["userId"] == row.userId)
        & (train["rating"] >= 4)
    ]

    if history.empty:
        continue

    seed = history.iloc[-1]["movieId"]

    result = model.recommend(
        titles.loc[seed], top_n=100
    )

    watched = train[
        train["userId"] == row.userId
    ]["movieId"]

    result = result[
        ~result["movieId"].isin(watched)
    ].head(top_n)

    if row.movieId in result["movieId"].values:
        hits += 1

    total += 1

print("=" * 40)
print("MODEL EVALUATION")
print("=" * 40)
print("Test Users:", total)
print("Successful Recommendations:", hits)
print("Hit Rate@10:", round(hits / max(total, 1) * 100, 2), "%")
print("=" * 40)