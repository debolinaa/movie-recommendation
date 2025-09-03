import gradio as gr
import pandas as pd
import numpy as np
from embeddings.embedding_utils import load_embeddings, get_top_n_similar

# ---------------- Load Data ----------------
MOVIES_CSV = "small_data/movies.csv"
movies_df = pd.read_csv(MOVIES_CSV)
movie_ids, embeddings = load_embeddings(use_random=True)

# ---------------- Utility Functions ----------------
def clean_movie_title(title):
    return ' '.join(title.split()).strip()

def format_rating(rating):
    return f"{rating:.2f}"

def handle_api_error(error):
    return f"An error occurred: {str(error)}. Please try again later."

def extract_year_from_title(title):
    if '(' in title and ')' in title:
        return title.split('(')[-1].split(')')[0].strip()
    return None

def validate_movie_input(movie_name):
    if not movie_name or not isinstance(movie_name, str):
        raise ValueError("Invalid movie name. Please enter a valid string.")

# ---------------- Recommender Function ----------------
def recommend(movie_name, top_n=5):
    try:
        validate_movie_input(movie_name)
        movie_name = clean_movie_title(movie_name)
        
        matches = movies_df[movies_df['title'].str.lower() == movie_name.lower()]
        if matches.empty:
            return [f"Movie '{movie_name}' not found."]
        
        idx = matches.index[0]
        top_indices, scores = get_top_n_similar(idx, embeddings, n=top_n)
        recs = movies_df.iloc[top_indices][['title', 'genres']].copy()
        recs['score'] = [format_rating(s) for s in scores]
        recs['year'] = recs['title'].apply(extract_year_from_title)
        return recs.to_dict(orient="records")
    
    except Exception as e:
        return [handle_api_error(e)]

# ---------------- Gradio Interface ----------------
iface = gr.Interface(
    fn=recommend,
    inputs=[gr.Textbox(label="Enter Movie Name"), gr.Slider(1, 10, value=5, step=1, label="Number of Recommendations")],
    outputs=gr.Dataframe(headers=["Title", "Genres", "Score", "Year"]),
    title="Movie Recommender",
    description="Enter a movie name to get recommendations based on genre similarity and ratings."
)

if __name__ == "__main__":
    iface.launch(share=True)
