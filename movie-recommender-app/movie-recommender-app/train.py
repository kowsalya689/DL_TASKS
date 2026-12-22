"""Build a content-based movie recommender and save it to model.joblib."""
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

URL = "https://raw.githubusercontent.com/rashida048/Datasets/master/movie_dataset.csv"
COLUMNS = ["title", "genres", "keywords", "tagline", "overview", "director", "cast",
           "release_date", "vote_average", "vote_count"]


def load():
    df = pd.read_csv(URL, usecols=COLUMNS).dropna(subset=["title", "overview"])
    df = df.drop_duplicates("title").reset_index(drop=True)
    df = df.fillna({"genres": "", "keywords": "", "tagline": "", "director": "", "cast": ""})
    df["year"] = pd.to_datetime(df.release_date, errors="coerce").dt.year.fillna(0).astype(int)
    return df


def describe(df):
    """One text 'soup' per movie. Genres and director are repeated so they count for more."""
    cast = df.cast.str.split().str[:6].str.join(" ")  # the first words of the main actors
    director = df.director.str.replace(" ", "", regex=False).str.lower()  # "Woody Allen" -> one word
    return (df.genres + " ") * 3 + df.keywords + " " + (director + " ") * 2 + df.tagline + " " + df.overview + " " + cast


def recommend(bundle, title, n=5, min_rating=0.0, min_votes=50):
    df, matrix = bundle["movies"], bundle["matrix"]
    i = df.index[df.title == title][0]
    scores = linear_kernel(matrix[i], matrix).ravel()
    scores[i] = -1  # never recommend the movie itself
    scores[(df.vote_average < min_rating).to_numpy()] = -1
    scores[(df.vote_count < min_votes).to_numpy()] = -1  # skip movies almost nobody rated
    best = scores.argsort()[::-1][:n]
    return df.iloc[best].assign(similarity=scores[best])


def genre_overlap(df, a, b):
    ga, gb = set(df.genres[a].split()), set(df.genres[b].split())
    return len(ga & gb) / len(ga | gb) if ga | gb else 0.0


def main():
    df = load()
    matrix = TfidfVectorizer(stop_words="english", max_features=30000, sublinear_tf=True).fit_transform(describe(df))
    bundle = {"movies": df.drop(columns=["keywords", "tagline", "cast", "release_date"]), "matrix": matrix}
    print(f"{len(df)} movies, {matrix.shape[1]} word features")

    for title in ["The Dark Knight Rises", "Toy Story", "The Matrix"]:
        print(f"\nBecause you liked {title}:")
        for _, r in recommend(bundle, title, 5).iterrows():
            print(f"  {r.title} ({r.year})  similarity {r.similarity:.2f}")

    # a rough check: do the recommendations share genres with the movie, more than random movies do?
    rng = np.random.default_rng(42)
    queries = rng.choice(len(df), 300, replace=False)
    ours = [np.mean([genre_overlap(df, q, j) for j in recommend(bundle, df.title[q], 5).index]) for q in queries]
    rand = [np.mean([genre_overlap(df, q, j) for j in rng.choice(len(df), 5)]) for q in queries]
    print(f"\nAverage genre overlap with the movie: recommendations {np.mean(ours):.2f}, random movies {np.mean(rand):.2f}")

    joblib.dump(bundle, "model.joblib")
    print("Saved model.joblib")


if __name__ == "__main__":
    main()
