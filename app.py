
import streamlit as st
import pandas as pd

from content_based import ContentRecommender
from collaborative import CollaborativeRecommender
from hybrid import HybridRecommender

from database import (
    init_db,
    save_rating,
    get_history,
    clear_history
)

from utils import (
    load_movies,
    load_ratings,
    get_genres,
    popular_movies
)

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

init_db()


@st.cache_data
def get_data():
    return load_movies(), load_ratings()


@st.cache_resource
def get_models():
    content = ContentRecommender()
    collaborative = CollaborativeRecommender()

    hybrid = HybridRecommender(
        content, collaborative
    )

    return content, collaborative, hybrid


movies, ratings = get_data()
content, collaborative, hybrid = get_models()

st.markdown("""
<style>
.stApp {
    background-color: #0f172a;
    color: white;
}
[data-testid="stSidebar"] {
    background-color: #111827;
}
.stButton > button {
    background-color: #e50914;
    color: white;
    border-radius: 8px;
    width: 100%;
}
h1, h2, h3 {
    color: #f8fafc;
}
</style>
""", unsafe_allow_html=True)

st.sidebar.title("🎬 Movie Finder")

username = st.sidebar.text_input(
    "Username", "Guest"
).strip() or "Guest"

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Recommend Movies",
        "Browse by Genre",
        "Popular Movies",
        "Personalized Recommendations",
        "Watch History",
        "About"
    ]
)

top_n = st.sidebar.slider(
    "Number of Recommendations",
    5, 20, 10
)


def display_movies(data):

    if data.empty:
        st.warning("No movies found.")
        return

    for start in range(0, len(data), 3):

        cols = st.columns(3)

        for col, (_, movie) in zip(
            cols, data.iloc[start:start + 3].iterrows()
        ):
            with col:
                with st.container(border=True):

                    st.markdown("### 🎬")
                    st.subheader(movie["title"])

                    st.caption(
                        movie["genres"].replace("|", " • ")
                    )

                    if "score" in movie:
                        st.write(
                            f"Similarity: {movie['score']:.3f}"
                        )

                    if "mean" in movie:
                        st.write(
                            f"⭐ {movie['mean']:.2f}/5"
                        )

                    movie_id = int(movie["movieId"])

                    rating = st.slider(
                        "Your Rating",
                        1.0, 5.0, 4.0, 0.5,
                        key=f"{page}_rating_{movie_id}"
                    )

                    if st.button(
                        "Save to Watch History",
                        key=f"{page}_save_{movie_id}"
                    ):
                        save_rating(
                            username,
                            movie_id,
                            movie["title"],
                            rating
                        )

                        st.success("Saved!")


if page == "Home":

    st.title("🎬 Movie Recommendation System")

    st.write(
        f"Welcome, {username}! Discover your next movie."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Movies", len(movies))
    c2.metric("Total Ratings", len(ratings))
    c3.metric("Total Genres", len(get_genres(movies)))

    st.header("🔥 Popular Movies")

    display_movies(
        popular_movies(movies, ratings, 9)
    )


elif page == "Recommend Movies":

    st.title("🍿 Movie Recommendations")

    title = st.selectbox(
        "Search or Select Movie",
        movies["title"].tolist()
    )

    method = st.selectbox(
        "Recommendation Method",
        [
            "Hybrid Filtering",
            "Content-Based Filtering",
            "Collaborative Filtering"
        ]
    )

    if st.button("Get Recommendations"):
        st.session_state["recommendation"] = (
            title, method, top_n
        )

    if "recommendation" in st.session_state:

        selected, algorithm, count = (
            st.session_state["recommendation"]
        )

        if algorithm == "Content-Based Filtering":
            result = content.recommend(selected, count)

        elif algorithm == "Collaborative Filtering":
            result = collaborative.recommend(selected, count)

        else:
            result = hybrid.recommend(selected, count)

        st.subheader(f"Movies similar to {selected}")

        display_movies(result)


elif page == "Browse by Genre":

    st.title("🎭 Browse by Genre")

    genre = st.selectbox(
        "Select Genre",
        get_genres(movies)
    )

    filtered = movies[
        movies["genres"].apply(
            lambda value: genre in value.split("|")
        )
    ]

    display_movies(filtered.head(top_n))


elif page == "Popular Movies":

    st.title("🔥 Top Rated Movies")

    display_movies(
        popular_movies(movies, ratings, top_n)
    )


elif page == "Personalized Recommendations":

    st.title("🤖 Recommended For You")

    history = get_history(username)

    liked = [
        item for item in history
        if item[2] >= 4
    ]

    watched_ids = {item[0] for item in history}

    if not liked:

        st.info(
            "Rate some movies 4 stars or higher "
            "to get personalized recommendations."
        )

    else:

        recommendations = []

        for movie_id, title, rating, date in liked:

            result = hybrid.recommend(title, top_n * 3)

            if not result.empty:

                result["score"] *= rating / 5

                recommendations.append(result)

        if recommendations:

            combined = pd.concat(
                recommendations,
                ignore_index=True
            )

            combined = combined.groupby(
                ["movieId", "title", "genres"],
                as_index=False
            )["score"].sum()

            combined = combined[
                ~combined["movieId"].isin(watched_ids)
            ]

            combined = combined.sort_values(
                "score", ascending=False
            ).head(top_n)

            display_movies(combined)

        else:
            st.info("No recommendations available.")


elif page == "Watch History":

    st.title("📜 Watch History")

    history = get_history(username)

    if history:

        df = pd.DataFrame(
            history,
            columns=[
                "Movie ID",
                "Movie",
                "Rating",
                "Watched At"
            ]
        )

        st.dataframe(df, use_container_width=True)

        st.download_button(
            "Download History",
            df.to_csv(index=False),
            "watch_history.csv",
            "text/csv"
        )

        confirm = st.checkbox(
            "Confirm clearing watch history"
        )

        if st.button(
            "Clear History",
            disabled=not confirm
        ):
            clear_history(username)
            st.rerun()

    else:
        st.info("Your watch history is empty.")


elif page == "About":

    st.title("ℹ️ About Project")

    st.markdown("""
    ### Movie Recommendation System

    **Developer:** Urvish Patel

    **Internship:** Pynexia Technology

    **Project Level:** Hard

    ### Technologies

    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Streamlit
    - SQLite

    ### Algorithms

    - TF-IDF Vectorization
    - Cosine Similarity
    - Content-Based Filtering
    - Collaborative Filtering
    - Hybrid Recommendation

    ### Dataset

    GroupLens MovieLens Latest Small Dataset
    """)

st.sidebar.divider()
st.sidebar.caption("Developed by Urvish Patel")

st.markdown("""
<hr>
<div style="text-align:center; padding:20px; color:#94a3b8;">
    <h4>Developed by Urvish Patel</h4>
    <p>Python Developer | Pynexia Technology Intern</p>
    <p>© 2026 Urvish Patel</p>
    <a href="https://github.com/Urvish1706" target="_blank">GitHub</a>
    |
    <a href="https://urvishpatel.pythonanywhere.com/" target="_blank">Portfolio</a>
</div>
""", unsafe_allow_html=True)