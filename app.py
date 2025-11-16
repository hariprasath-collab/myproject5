from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.neighbors import NearestNeighbors

# Load dataset
df = pd.read_csv(r"C:\Users\Nandha Kumar\Downloads\tmdb_5000_movies.csv.zip")
df["overview"] = df["overview"].fillna("")

# Vectorize overview text
vectorizer = CountVectorizer(stop_words="english")
matrix = vectorizer.fit_transform(df["overview"])

# Build KNN model
model = NearestNeighbors(n_neighbors=6, metric="cosine")
model.fit(matrix)

app = FastAPI(title="Simple Movie Recommendation API")

class MovieRequest(BaseModel):
    title: str

@app.post("/recommend")
def recommend_movie(request: MovieRequest):
    movie_name = request.title

    if movie_name not in df["title"].values:
        return {"error": "Movie not found. Check spelling!"}

    idx = df[df["title"] == movie_name].index[0]
    distances, indices = model.kneighbors(matrix[idx])

    recommendations = []
    for i in indices[0][1:]:
        recommendations.append(df.iloc[i]["title"])

    return {"recommendations": recommendations}

@app.get("/")
def home():
    return {"message": "Movie Recommendation API is Running!"}
