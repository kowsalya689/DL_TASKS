# Movie Recommender (web app)

A small recommendation system. Pick a movie you like and the app suggests similar ones, using the movie's genres, keywords, plot, director and main actors. You can choose how many suggestions to see and set a minimum rating.

**Method:** content-based filtering. Each movie's description is turned into TF-IDF word scores, and the movies closest to your pick (cosine similarity) are recommended.
**Data:** about 4,800 movies from TMDB

## Example results

| If you like | You get |
|-------------|---------|
| The Dark Knight Rises | The Dark Knight, Batman Begins, Batman Forever, Batman Returns, Batman |
| Toy Story | Toy Story 2, Toy Story 3, Cars 2, Free Birds, Cars |
| The Matrix | The Matrix Revolutions, The Matrix Reloaded, The Helix... Loaded, Jupiter Ascending, Interstellar |

## How good is it?
There are no "correct" answers for recommendations, so the training script runs a rough check. For 300 random movies it measures how many genres each of the 5 recommendations shares with the movie:

| | Average genre overlap |
|---|---|
| Our recommendations | 0.49 |
| 5 random movies | 0.17 |

This shows the suggestions are meaningful, but it is not a measure of whether people would enjoy them.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the data (about 23 MB) and builds the recommender, which takes a few seconds. You can also run `python train.py`, which prints the examples and the check above.

## Files
- `train.py` loads the data, builds the recommender, runs the check, and saves `model.joblib`
- `app.py` is the Streamlit web page
- `requirements.txt` lists the libraries

## Limitations
- It matches on words, so it does not understand the story. Two films can look similar because they share a word. For example, my first version linked Toy Story to a Woody Allen film through the word "Woody" until I treated director names as single words.
- It uses only movie details, not what other people liked (that is called collaborative filtering).
- Movies with fewer than 50 ratings are never recommended.
- Mostly Hollywood films from older years, because of the data.

## Ideas to improve
- Add collaborative filtering using user ratings (for example the MovieLens dataset) and compare
- Use sentence embeddings instead of word counts
- Show movie posters
- Deploy it free on [Streamlit Community Cloud](https://streamlit.io/cloud)
