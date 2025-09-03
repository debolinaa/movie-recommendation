import os
import sys
import json
import requests
import pandas as pd
import gradio as gr
from dotenv import load_dotenv

# ---------------- Load Environment ----------------
load_dotenv()
TMDB_API_KEY = os.getenv("TMDB_API_KEY")
TMDB_BASE_URL = "https://api.themoviedb.org/3"

# ---------------- Paths ----------------
SRC_DIR = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, SRC_DIR)
from semantic_search.search import hybrid_recommend  # Your hybrid recommender

DATA_DIR = os.path.join(SRC_DIR, "data")
MOVIES_CSV = os.path.join(DATA_DIR, "movies.csv")
RATINGS_CSV = os.path.join(DATA_DIR, "ratings.csv")
CACHE_FILE = os.path.join(DATA_DIR, "tmdb_cache.json")
NO_COVER_PATH = os.path.join(SRC_DIR, "assets", "cover_not_found.jpg")  # local fallback

# ---------------- Load Data ----------------
movies_df = pd.read_csv(MOVIES_CSV)
ratings_df = pd.read_csv(RATINGS_CSV)

# ---------------- Poster Cache ----------------
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, "r") as f:
        poster_cache = json.load(f)
else:
    poster_cache = {}

# ---------------- Poster Fetching ----------------
def fetch_tmdb_poster(title):
    """Fetch poster from cache or TMDb API"""
    if title in poster_cache:
        return poster_cache[title]

    try:
        response = requests.get(
            f"{TMDB_BASE_URL}/search/movie",
            params={"api_key": TMDB_API_KEY, "query": title},
            timeout=5
        ).json()

        results = response.get("results")
        if results:
            poster_path = results[0].get("poster_path")
            if poster_path:
                poster_url = f"https://image.tmdb.org/t/p/w500{poster_path}"
            else:
                poster_url = NO_COVER_PATH
        else:
            poster_url = NO_COVER_PATH
    except:
        poster_url = NO_COVER_PATH

    poster_cache[title] = poster_url
    with open(CACHE_FILE, "w") as f:
        json.dump(poster_cache, f)

    return poster_url

# ---------------- Recommendation Function ----------------
def recommend_cards(movie_name, min_rating):
    recs = hybrid_recommend(movie_name, movies_df, ratings_df, top_n=20)

    # Filter by rating
    recs = recs[recs['score'] >= min_rating]

    # Ensure 5 recommendations
    if recs.empty or len(recs) < 5:
        missing = 5 - len(recs) if not recs.empty else 5
        placeholder = pd.DataFrame([{
            "title": "No Match",
            "genres": "",
            "score": 0,
            "poster_url": NO_COVER_PATH
        }] * missing)
        recs = pd.concat([recs, placeholder], ignore_index=True)
    recs = recs.head(5)

    # Fetch posters
    recs["poster_url"] = recs["title"].apply(fetch_tmdb_poster)

    # Build HTML
    cards_html = ""
    for _, row in recs.iterrows():
        card = f"""
        <div class="movie-card">
            <img src="{row['poster_url']}" alt="{row['title']}"/>
            <div class="overlay">
                <h3>{row['title']}</h3>
                <p>{row['genres']}</p>
                <p>Score: {row['score']:.2f}</p>
            </div>
        </div>
        """
        cards_html += card

    full_html = f"""
    <style>
        .movies-container {{
            display: flex;
            justify-content: center;
            gap: 20px;
            flex-wrap: wrap;
            margin-top: 20px;
        }}
        .movie-card {{
            position: relative;
            width: 200px;
            cursor: pointer;
            transition: transform 0.3s;
        }}
        .movie-card img {{
            width: 100%;
            height: 300px;
            object-fit: cover;
            border-radius: 10px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.3);
            transition: transform 0.3s, box-shadow 0.3s;
        }}
        .movie-card:hover img {{
            transform: scale(1.05);
            box-shadow: 0 8px 16px rgba(0,0,0,0.5);
        }}
        .overlay {{
            position: absolute;
            bottom: 0;
            background: rgba(0,0,0,0.7);
            color: #fff;
            width: 100%;
            padding: 10px;
            text-align: center;
            border-radius: 0 0 10px 10px;
            opacity: 0;
            transition: opacity 0.3s;
        }}
        .movie-card:hover .overlay {{
            opacity: 1;
        }}
        .overlay h3 {{
            margin: 5px 0;
            font-size: 16px;
        }}
        .overlay p {{
            margin: 2px 0;
            font-size: 14px;
        }}
    </style>
    <div class="movies-container">
        {cards_html}
    </div>
    """
    return full_html

# ---------------- Gradio Interface ----------------
with gr.Blocks() as demo:
    gr.Markdown("## 🎬 Movie Recommendation Engine")
    movie_input = gr.Textbox(label="Movie Name", placeholder="Enter a movie title...")
    rating_slider = gr.Slider(label="Minimum Rating", minimum=0, maximum=5, step=0.1, value=0)
    btn = gr.Button("Get Recommendations")
    output = gr.HTML()
    btn.click(fn=recommend_cards, inputs=[movie_input, rating_slider], outputs=output)

# ---------------- Launch ----------------
if __name__ == "__main__":
    demo.launch(debug=True, share=True)  # Localhost only
