import os
import pandas as pd
import numpy as np
import openai
import gradio as gr

# ---------------- Paths ----------------
BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "small_data")  # change to your small dataset folder
MOVIES_CSV = os.path.join(DATA_DIR, "movies.csv")
EMBEDDINGS_CSV = os.path.join(DATA_DIR, "embeddings.csv")

# ---------------- OpenAI Key ----------------
openai.api_key = os.getenv("OPENAI_API_KEY")  # Set in terminal/PowerShell

# ---------------- Generate OpenAI Embeddings ----------------
def generate_embeddings():
    movies = pd.read_csv(MOVIES_CSV)
    embeddings_list = []

    print("Generating embeddings with OpenAI...")
    for _, row in movies.iterrows():
        movie_text = f"{row['title']} {row['genres']}"
        response = openai.Embedding.create(
            input=movie_text,
            model="text-embedding-3-small"
        )
        embeddings_list.append(response['data'][0]['embedding'])

    embeddings_df = pd.DataFrame(embeddings_list)
    embeddings_df['movieId'] = movies['movieId']
    os.makedirs(os.path.dirname(EMBEDDINGS_CSV), exist_ok=True)
    embeddings_df.to_csv(EMBEDDINGS_CSV, index=False)
    print(f"Saved embeddings to {EMBEDDINGS_CSV}")
    return embeddings_df

# ---------------- Optional: Random Embeddings ----------------
def generate_random_embeddings(dim=10):
    movies = pd.read_csv(MOVIES_CSV)
    embeddings = np.random.rand(len(movies), dim)
    df = pd.DataFrame(embeddings)
    df['movieId'] = movies['movieId']
    os.makedirs(os.path.dirname(EMBEDDINGS_CSV), exist_ok=True)
    df.to_csv(EMBEDDINGS_CSV, index=False)
    print(f"Saved RANDOM embeddings to {EMBEDDINGS_CSV}")
    return df

# ---------------- Load Embeddings ----------------
def load_embeddings(use_random=False):
    if not os.path.exists(EMBEDDINGS_CSV):
        print("Embeddings file not found. Generating now...")
        return generate_random_embeddings() if use_random else generate_embeddings()
    
    df = pd.read_csv(EMBEDDINGS_CSV)
    movie_ids = df['movieId'].values
    embeddings = df.drop(columns=['movieId']).values
    return movie_ids, embeddings

# ---------------- Cosine Similarity ----------------
def calculate_similarity(embedding1, embedding2):
    return np.dot(embedding1, embedding2) / (np.linalg.norm(embedding1) * np.linalg.norm(embedding2))

# ---------------- Top-N Similar Movies ----------------
def get_top_n_similar(movie_index, embeddings, n=5):
    target_embedding = embeddings[movie_index]
    similarities = np.array([calculate_similarity(target_embedding, e) for e in embeddings])
    similarities[movie_index] = -1  # exclude the movie itself
    top_n_indices = similarities.argsort()[-n:][::-1]
    return top_n_indices, similarities[top_n_indices]

# ---------------- Load Movie Data ----------------
movies_df = pd.read_csv(MOVIES_CSV)
movie_ids, embeddings = load_embeddings(use_random=True)  # Set False to use OpenAI embeddings

# ---------------- Gradio Function ----------------
def recommend_movies(movie_name, top_n=5):
    # Find movie by exact or partial match
    matched = movies_df[movies_df['title'].str.lower() == movie_name.lower()]
    if matched.empty:
        # Try partial/fuzzy match
        matched = movies_df[movies_df['title'].str.lower().str.contains(movie_name.lower())]
        if matched.empty:
            return "Movie not found. Try another title."
    
    movie_index = matched.index[0]
    top_indices, scores = get_top_n_similar(movie_index, embeddings, n=top_n)
    
    results = []
    for idx, score in zip(top_indices, scores):
        movie = movies_df.iloc[idx]
        results.append(f"{movie['title']} | Genres: {movie['genres']} | Score: {score:.2f}")
    
    return "\n".join(results)

# ---------------- Gradio Interface ----------------
iface = gr.Interface(
    fn=recommend_movies,
    inputs=[
        gr.Textbox(label="Enter Movie Name"),
        gr.Slider(minimum=1, maximum=20, step=1, label="Number of Recommendations", value=5)
    ],
    outputs=gr.Textbox(label="Recommendations"),
    title="Gradio Movie Recommender",
    description="Recommends movies based on embeddings (OpenAI or random)."
)

if __name__ == "__main__":
    iface.launch()
