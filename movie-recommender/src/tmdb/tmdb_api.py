
import os
import requests
import json
from dotenv import load_dotenv

load_dotenv()

TMDB_API_KEY = os.getenv("TMDB_API_KEY")
TMDB_BASE_URL = "https://api.themoviedb.org/3"
CACHE_FILE = "tmdb_cache.json"

# Load cache
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, "r") as f:
        poster_cache = json.load(f)
else:
    poster_cache = {}

def fetch_tmdb_poster(movie_title):
    """Fetch movie poster from TMDb or cache"""
    if movie_title in poster_cache:
        return poster_cache[movie_title]

    search_url = f"{TMDB_BASE_URL}/search/movie?api_key={TMDB_API_KEY}&query={movie_title}"
    try:
        response = requests.get(search_url, timeout=5).json()
        if response.get("results"):
            poster_path = response["results"][0].get("poster_path")
            if poster_path:
                poster_url = f"https://image.tmdb.org/t/p/w500{poster_path}"
                poster_cache[movie_title] = poster_url
                with open(CACHE_FILE, "w") as f:
                    json.dump(poster_cache, f)
                return poster_url
    except:
        pass

    # fallback placeholder
    poster_cache[movie_title] = "https://via.placeholder.com/200x300?text=No+Image"
    with open(CACHE_FILE, "w") as f:
        json.dump(poster_cache, f)
    return poster_cache[movie_title]
