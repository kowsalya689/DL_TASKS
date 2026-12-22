import os

import joblib
import streamlit as st

from train import main as train_model, recommend

st.set_page_config(page_title="Movie Recommender", page_icon="🎬")


@st.cache_resource
def load_bundle():
    if not os.path.exists("model.joblib"):
        with st.spinner("First run: downloading data and building the recommender..."):
            train_model()
    return joblib.load("model.joblib")


bundle = load_bundle()
movies = bundle["movies"]

st.title("🎬 Movie Recommender")
st.write("Pick a movie you like and get similar ones, based on genres, plot, director and actors.")

titles = sorted(movies.title)
default = titles.index("Avatar") if "Avatar" in titles else 0
title = st.selectbox("Movie you like", titles, index=default)
col1, col2 = st.columns(2)
n = col1.slider("How many recommendations", 3, 10, 5)
min_rating = col2.slider("Minimum rating (out of 10)", 0.0, 9.0, 0.0, 0.5)

for _, r in recommend(bundle, title, n, min_rating).iterrows():
    year = f" ({r.year})" if r.year else ""
    with st.container(border=True):
        st.markdown(f"**{r.title}**{year} · ⭐ {r.vote_average:.1f} · {r.similarity:.0%} similar")
        st.caption(r.genres.replace(" ", ", ") if r.genres else "")
        st.write(r.overview[:260] + ("..." if len(r.overview) > 260 else ""))

st.caption("Content-based recommendations from about 4,800 movies (TMDB data). A learning project.")
