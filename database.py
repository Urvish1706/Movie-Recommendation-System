
import sqlite3

DB_NAME = "movies.db"


def init_db():
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS watch_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                movie_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                rating REAL NOT NULL,
                watched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(username, movie_id)
            )
        """)


def save_rating(username, movie_id, title, rating):
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute("""
            INSERT INTO watch_history
            (username, movie_id, title, rating)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(username, movie_id)
            DO UPDATE SET rating = excluded.rating,
            watched_at = CURRENT_TIMESTAMP
        """, (username, int(movie_id), title, rating))


def get_history(username):
    with sqlite3.connect(DB_NAME) as conn:
        return conn.execute("""
            SELECT movie_id, title, rating, watched_at
            FROM watch_history
            WHERE username = ?
            ORDER BY watched_at DESC
        """, (username,)).fetchall()


def clear_history(username):
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute("""
            DELETE FROM watch_history
            WHERE username = ?
        """, (username,))
