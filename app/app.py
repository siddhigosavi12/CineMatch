import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import requests
import re
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------------
# 1. PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="CineMatch | Discover Your Next Favourite",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ----------------------------------
# 2. LOAD TRAINED MODELS
# ----------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR, "..", "models", "cinematch_artifacts.joblib"
)

@st.cache_resource
def load_models():
    return joblib.load(MODEL_PATH)

artifacts = load_models()

tfidf_vectorizer = artifacts['tfidf_vectorizer']
tfidf_matrix = artifacts['tfidf_matrix']
movies = artifacts['movies']
user_item_matrix = artifacts['user_item_matrix']
user_similarity = artifacts['user_similarity']
user_similarity_df = artifacts['user_similarity_df']
config = artifacts['config']

# ----------------------------------
# OMDb MOVIE POSTER INTEGRATION
# ----------------------------------

OMDB_API_KEY = st.secrets["OMDB_API_KEY"]


@st.cache_data(show_spinner=False)
def fetch_movie_poster(movie_title):


    try:
        # Extract year
        year_match = re.search(
            r'\((\d{4})\)\s*$',
            movie_title
        )

        year = year_match.group(1) if year_match else None

        # Clean movie title
        clean_title = re.sub(
            r'\s*\(\d{4}\)\s*$',
            '',
            movie_title
        ).strip()

        # --------------------------------
        # METHOD 1: Exact title search
        # --------------------------------

        params = {
            "apikey": OMDB_API_KEY,
            "t": clean_title
        }

        if year:
            params["y"] = year

        response = requests.get(
            "https://www.omdbapi.com/",
            params=params,
            timeout=10
        )

        data = response.json()

        if data.get("Response") == "True":
            poster = data.get("Poster")

            if poster and poster != "N/A":
                return poster

        # --------------------------------
        # METHOD 2: Search fallback
        # --------------------------------

        search_params = {
            "apikey": OMDB_API_KEY,
            "s": clean_title,
            "type": "movie"
        }

        search_response = requests.get(
            "https://www.omdbapi.com/",
            params=search_params,
            timeout=10
        )

        search_data = search_response.json()

        if search_data.get("Response") == "True":

            for movie in search_data.get("Search", []):

                poster = movie.get("Poster")

                if poster and poster != "N/A":
                    return poster

        return None

    except Exception:
        return None

@st.cache_data(show_spinner=False)
def fetch_movie_details(movie_title):
    try:
        year_match = re.search(r'\((\d{4})\)\s*$', movie_title)
        year = year_match.group(1) if year_match else None

        clean_title = re.sub(r'\s*\(\d{4}\)\s*$', '', movie_title).strip()

        params = {
            "apikey": OMDB_API_KEY,
            "t": clean_title,
            "plot": "short"
        }

        if year:
            params["y"] = year

        response = requests.get(
            "https://www.omdbapi.com/",
            params=params,
            timeout=10
        )

        data = response.json()

        if data.get("Response") == "True":
            return data

        return None

    except Exception:
        return None

# ----------------------------------
# CINEMATCH CUSTOM THEME
# ----------------------------------

st.markdown("""

<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap');

.stApp {
    background: linear-gradient(135deg, #100b1c 0%, #17102b 50%, #0b0915 100%);
    color: #ffffff;
    font-family: 'DM Sans', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

h1, h2, h3 {
    font-family: 'Outfit', sans-serif;
    color: #ffffff;
}

h1 {
    font-size: 3rem !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

.stButton > button {
    background: linear-gradient(90deg, #8b5cf6, #d946ef);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 25px;
    font-weight: 700;
    transition: all 0.3s ease;
}

.stButton > button:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 25px #a855f755;
    border: none;
}

.stSelectbox div[data-baseweb="select"] > div {
    background-color: #211936;
    border: 1px solid #7545a8;
    border-radius: 12px;
    color: white;
}

.movie-card {
    background: linear-gradient(145deg, #251a3b, #151126);
    border: 1px solid #7139a5;
    border-radius: 18px;
    padding: 22px;
    margin-bottom: 18px;
    min-height: 175px;
    transition: all 0.3s ease;
    box-shadow: 0 5px 18px #00000040;
}

.movie-card:hover {
    transform: translateY(-5px);
    border-color: #d946ef;
    box-shadow: 0 10px 30px #a855f740;
}

.movie-rank {
    color: #c084fc;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
    margin-bottom: 12px;
}

.movie-title {
    color: white;
    font-size: 18px;
    font-weight: 700;
    margin-bottom: 10px;
}

.movie-genre {
    color: #b9accd;
    font-size: 13px;
    margin-bottom: 15px;
}

.movie-score {
    color: #e879f9;
    font-size: 13px;
    font-weight: 600;
}

[data-testid="stMetric"] {
    background: #211936;
    border: 1px solid #58347c;
    padding: 18px;
    border-radius: 15px;
}

[data-testid="stMetricLabel"] {
    color: #c4b5d9;
}

[data-testid="stMetricValue"] {
    color: #e9d5ff;
}

hr {
    border-color: #49315f;
}
/* Latest movie poster hover effect */

div[data-testid="stImage"] img {
    border-radius: 14px;
    transition: all 0.35s ease;
    cursor: pointer;
}

div[data-testid="stImage"] img:hover {
    transform: scale(1.06) translateY(-5px);
    box-shadow: 0 12px 30px #c084fc70;
}
/* CINEMATIC MOVIE CAROUSEL */

.st-key-latest_movie_card_0,
.st-key-latest_movie_card_4 {
    opacity: 0.50;
    transform: scale(0.84);
    transition: all 0.7s ease;
}

.st-key-latest_movie_card_1,
.st-key-latest_movie_card_3 {
    opacity: 0.75;
    transform: scale(0.92);
    transition: all 0.7s ease;
}

.st-key-latest_movie_card_2 {
    opacity: 1;
    transform: scale(1.08);
    border: 1px solid #c084fc;
    border-radius: 16px;
    box-shadow: 0 0 25px #a855f780;
    background: linear-gradient(145deg, #25143f, #171329);
    padding: 8px;
    z-index: 5;
    transition: all 0.7s ease;
}

/* SMOOTH CAROUSEL SLIDE ANIMATION */

@keyframes movieSlideIn {
    0% {
        opacity: 0.3;
        translate: 35px 0;
    }

    100% {
        opacity: 1;
        translate: 0 0;
    }
}

.st-key-latest_movie_card_0,
.st-key-latest_movie_card_1,
.st-key-latest_movie_card_2,
.st-key-latest_movie_card_3,
.st-key-latest_movie_card_4 {
    animation: movieSlideIn 0.8s ease-out;
}

</style>

""", unsafe_allow_html=True)


# ----------------------------------
# CINEMATIC HERO SECTION
# ----------------------------------

with st.container(border=True):

    st.caption("✦ YOUR PERSONAL MOVIE UNIVERSE")

    st.title("🎬 CineMatch")

    st.subheader(
        "Every movie has a story. Find your next favourite."
    )

    st.write(
        "Discover movies you'll love, powered by intelligent recommendations."
    )

    st.caption("✨ Discover. Explore. Experience.")

# ----------------------------------
# LATEST MOVIES CAROUSEL
# ----------------------------------

st.markdown("## 🍿 Latest Movies")
st.write("Discover something new every few seconds.")

latest_movies = movies.copy()

latest_movies['year'] = latest_movies['title'].str.extract(
    r'\((\d{4})\)\s*$'
)

latest_movies = latest_movies.dropna(subset=['year'])
latest_movies['year'] = latest_movies['year'].astype(int)

latest_movies = latest_movies.sort_values(
    by='year',
    ascending=False
).head(5).reset_index(drop=True)

if "carousel_index" not in st.session_state:
    st.session_state["carousel_index"] = 0


@st.fragment(run_every="3s")
def render_movie_carousel():

    
    current_index = st.session_state["carousel_index"]

    nav_left, nav_center, nav_right = st.columns([1, 5, 1])

    with nav_left:
        if st.button("⬅️", key="carousel_previous"):
            st.session_state["carousel_index"] = (
                current_index - 1
            ) % len(latest_movies)
            st.rerun(scope="fragment")

    with nav_right:
        if st.button("➡️", key="carousel_next"):
            st.session_state["carousel_index"] = (
                current_index + 1
            ) % len(latest_movies)
            st.rerun(scope="fragment")

    current_index = st.session_state["carousel_index"]

    movie_columns = st.columns(5)


    for slot, col in enumerate(movie_columns):

        movie_position = (current_index + slot - 2) % len(latest_movies)
        movie = latest_movies.iloc[movie_position]

        with col:

            with st.container(key=f"latest_movie_card_{slot}"):

                title = movie['title']
                year = movie['year']

                poster_url = fetch_movie_poster(title)

                if poster_url:
                    st.image(poster_url, use_container_width=True)
                else:
                    st.markdown("🎬")

                st.markdown(f"**{title.rsplit(' (', 1)[0]}**")
                st.caption(f"📅 {year}")

                if st.button(
                    "Explore Movie ✨",
                    key=f"explore_{title}",
                    use_container_width=True
                ):
                    st.session_state["selected_movie"] = title
                    st.rerun()

                if st.button(
                    "View Details 🎥",
                    key=f"details_{title}",
                    use_container_width=True
                ):
                    st.session_state["details_movie"] = title
                    st.rerun()

    st.session_state["carousel_index"] = (
        current_index + 1
    ) % len(latest_movies)


render_movie_carousel()

# ----------------------------------
# PREMIUM MOVIE DETAILS SECTION
# ----------------------------------

if st.session_state.get("details_movie"):

    details_title = st.session_state["details_movie"]
    details = fetch_movie_details(details_title)

    if details:

        st.divider()

        st.markdown("""
        <div style="
            background: linear-gradient(120deg, #25143f, #15152d);
            padding: 22px;
            border-radius: 18px;
            border: 1px solid #a855f7;
            margin-bottom: 20px;
        ">
            <h2 style="color: #e9d5ff; margin: 0;">
                🎬 MOVIE SPOTLIGHT
            </h2>
            <p style="color: #c4b5fd; margin-bottom: 0;">
                Explore the story behind your favourite movie.
            </p>
        </div>
        """, unsafe_allow_html=True)

        poster_col, info_col = st.columns([1, 2])

        with poster_col:

            poster = details.get("Poster")

            if poster and poster != "N/A":
                st.image(poster, use_container_width=True)
            else:
                st.markdown("🎥 Poster unavailable")

        with info_col:

            st.markdown(f"## {details.get('Title', details_title)}")

            st.caption(
                f"{details.get('Year', 'N/A')}  •  "
                f"{details.get('Runtime', 'N/A')}  •  "
                f"{details.get('Rated', 'N/A')}"
            )

            rating = details.get("imdbRating", "N/A")

            st.markdown(f"""
            <div style="
                display: inline-block;
                background: linear-gradient(90deg, #7c3aed, #db2777);
                padding: 10px 20px;
                border-radius: 12px;
                margin: 10px 0;
            ">
                <span style="color:white; font-size:22px;">
                    ⭐ {rating}/10
                </span>
                <span style="color:#f3e8ff; font-size:12px;">
                    IMDb RATING
                </span>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("### 🎭 Genres")
            st.write(details.get("Genre", "N/A"))

            st.markdown("### 📖 Story")
            st.write(details.get("Plot", "Plot unavailable"))

            st.markdown("### 🎥 Behind the Movie")
            st.write("**Director:**", details.get("Director", "N/A"))
            st.write("**Actors:**", details.get("Actors", "N/A"))
            st.write("**Language:**", details.get("Language", "N/A"))

        st.divider()

        if st.button("✖ Close Movie Details", key="close_details"):
            del st.session_state["details_movie"]
            st.rerun()

    else:
        st.warning("Movie details are currently unavailable.")


# ----------------------------------
# 5. MOVIE-BASED RECOMMENDATIONS
# ----------------------------------

st.divider()

st.header("🔎 Discover Similar Movies")

st.write(
    "Choose a movie you love and CineMatch "
    "will find movies with similar genres."
)

selected_movie = st.selectbox(
    "Search or select a movie",
    movies['title'].sort_values().tolist(),
    key="selected_movie"
)


if st.button("Find Similar Movies", use_container_width=True):

    # Find selected movie index
    movie_index = movies[
        movies['title'] == selected_movie
    ].index[0]

    # Calculate similarity
    similarity_scores = cosine_similarity(
        tfidf_matrix[movie_index],
        tfidf_matrix
    ).flatten()

    # Sort movies by similarity
    similar_indices = np.argsort(similarity_scores)[::-1]

    # Remove selected movie itself and select top 10
    similar_indices = [
        i for i in similar_indices if i != movie_index
    ][:10]

    st.subheader("🎬 Recommended For You")

    # Display recommendations in two columns
    for row in range(0, len(similar_indices), 2):

        col1, col2 = st.columns(2)

        for col, position in zip(
            [col1, col2],
            range(row, min(row + 2, len(similar_indices)))
        ):

            index = similar_indices[position]
            movie_title = movies.iloc[index]['title']
            movie_genres = movies.iloc[index]['genres']
            score = similarity_scores[index]

            with col:

                poster_url = fetch_movie_poster(movie_title)

                poster_col, details_col = st.columns([1, 2])

                with poster_col:
                    if poster_url:
                        st.image(poster_url, width=130)
                    else:
                        st.markdown("🎬")
                        st.caption("Poster unavailable")

                with details_col:
                    movie_html = f"""
                    <div class="movie-card">
                        <div class="movie-rank">
                            ✦ MOVIE #{position + 1}
                        </div>
                        <div class="movie-title">
                            {movie_title}
                        </div>
                        <div class="movie-genre">
                            {movie_genres.replace('|', ' • ')}
                        </div>
                        <div class="movie-score">
                            ✨ Similarity: {score:.1%}
                        </div>
                    </div>
                    """

                    st.markdown(movie_html, unsafe_allow_html=True)
