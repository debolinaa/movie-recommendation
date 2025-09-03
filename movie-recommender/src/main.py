import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import pandas as pd
import gradio as gr
from embeddings.embedding_utils import load_embeddings, get_top_n_similar
from data.movielens_loader import load_data
from tmdb.tmdb_api import fetch_movie_posters  # optional, can return None if not available

# ---------------- Load Data ----------------
movies_df, ratings_df = load_data()

# ---------------- Load Embeddings ----------------
# Set use_random=True for testing without OpenAI
movie_ids, embeddings = load_embeddings(use_random=True)


# ---------------- Recommendation Function ----------------
def get_recommendations(movie_name, top_n=5):
    """
    Returns top N recommended movie titles + posters given an input movie name.
    """
    movie_row = movies_df[movies_df['title'].str.lower() == movie_name.lower()]
    if movie_row.empty:
        # Fuzzy match fallback
        from difflib import get_close_matches
        closest = get_close_matches(movie_name, movies_df['title'].tolist(), n=1, cutoff=0.5)
        if not closest:
            return ["Movie not found!"], []
        movie_row = movies_df[movies_df['title'] == closest[0]]

    movie_index = movie_row.index[0]

    top_indices, scores = get_top_n_similar(movie_index, embeddings, n=top_n)
    recommended = movies_df.iloc[top_indices]

    titles = recommended['title'].tolist()
    posters = []
    for mid in recommended['movieId']:
        poster_url = fetch_movie_posters(mid)
        posters.append(poster_url if poster_url else "https://via.placeholder.com/200x300?text=No+Poster")

    return titles, posters


# ---------------- Gradio Interface ----------------
iface = gr.Interface(
    fn=get_recommendations,
    inputs=gr.Textbox(label="Enter a movie name"),
    outputs=[gr.Textbox(label="Recommended Movies"), gr.Gallery(label="Posters")],
    title="Movie Recommender",
    description="Type a movie name and get 5 recommendations based on genres and ratings.",
    examples=[["Toy Story (1995)"], ["The Dark Knight (2008)"], ["Jumanji (1995)"]]
)

# ---------------- Launch ----------------
if __name__ == "__main__":
    iface.launch()
