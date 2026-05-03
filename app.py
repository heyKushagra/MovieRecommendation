"""
🎬 CineMatch — Movie Recommendation System
A beautiful Streamlit app for discovering movies you'll love.
"""

import streamlit as st
from model import build_model, get_recommendations, get_movie_details

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch — Movie Recommendations",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Import Google Font ─────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

/* ── Global ─────────────────────────────────────────────────────────────── */
*, *::before, *::after { font-family: 'Inter', sans-serif !important; }

.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 40%, #16213e 100%);
}

/* ── Header ─────────────────────────────────────────────────────────────── */
.hero-title {
    font-size: 3.2rem;
    font-weight: 900;
    background: linear-gradient(135deg, #e94560 0%, #ff6b6b 30%, #ffd93d 70%, #e94560 100%);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: gradient-shift 4s ease infinite;
    text-align: center;
    margin-bottom: 0;
    letter-spacing: -1px;
}

@keyframes gradient-shift {
    0% { background-position: 0% center; }
    50% { background-position: 100% center; }
    100% { background-position: 0% center; }
}

.hero-subtitle {
    font-size: 1.1rem;
    color: #8892b0;
    text-align: center;
    margin-top: 0;
    font-weight: 300;
    letter-spacing: 2px;
}

/* ── Divider ────────────────────────────────────────────────────────────── */
.glow-divider {
    height: 2px;
    background: linear-gradient(90deg, transparent, #e94560, #ffd93d, #e94560, transparent);
    border: none;
    margin: 1.5rem auto 2rem;
    border-radius: 2px;
    animation: glow-pulse 3s ease-in-out infinite;
}

@keyframes glow-pulse {
    0%, 100% { opacity: 0.6; }
    50% { opacity: 1; }
}

/* ── Selected Movie Card ────────────────────────────────────────────────── */
.selected-movie-card {
    background: linear-gradient(145deg, rgba(233, 69, 96, 0.1), rgba(26, 26, 46, 0.9));
    border: 1px solid rgba(233, 69, 96, 0.3);
    border-radius: 20px;
    padding: 2rem;
    margin: 1.5rem 0;
    backdrop-filter: blur(10px);
    box-shadow: 0 8px 32px rgba(233, 69, 96, 0.15);
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}

.selected-movie-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 40px rgba(233, 69, 96, 0.25);
}

.selected-movie-title {
    font-size: 1.8rem;
    font-weight: 800;
    color: #e94560;
    margin-bottom: 0.3rem;
}

.selected-movie-year {
    font-size: 1rem;
    color: #ffd93d;
    font-weight: 600;
}

.selected-movie-overview {
    font-size: 0.95rem;
    color: #ccd6f6;
    line-height: 1.7;
    margin-top: 1rem;
}

/* ── Movie recommendation cards ─────────────────────────────────────────── */
.movie-card {
    background: linear-gradient(145deg, rgba(22, 33, 62, 0.95), rgba(15, 12, 41, 0.95));
    border: 1px solid rgba(136, 146, 176, 0.15);
    border-radius: 16px;
    padding: 1.5rem;
    height: 100%;
    min-height: 280px;
    transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1);
    position: relative;
    overflow: hidden;
}

.movie-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
    background: linear-gradient(90deg, #e94560, #ffd93d);
    opacity: 0;
    transition: opacity 0.35s ease;
}

.movie-card:hover {
    border-color: rgba(233, 69, 96, 0.4);
    transform: translateY(-6px);
    box-shadow: 0 20px 40px rgba(0, 0, 0, 0.3), 0 0 30px rgba(233, 69, 96, 0.1);
}

.movie-card:hover::before {
    opacity: 1;
}

.movie-rank {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 32px;
    height: 32px;
    background: linear-gradient(135deg, #e94560, #ff6b6b);
    border-radius: 10px;
    font-size: 0.85rem;
    font-weight: 800;
    color: white;
    margin-bottom: 0.8rem;
}

.movie-card-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: #ccd6f6;
    margin-bottom: 0.2rem;
    line-height: 1.3;
}

.movie-card-year {
    font-size: 0.85rem;
    color: #ffd93d;
    font-weight: 600;
    margin-bottom: 0.6rem;
}

.movie-card-genres {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 0.8rem;
}

.genre-tag {
    background: rgba(233, 69, 96, 0.15);
    border: 1px solid rgba(233, 69, 96, 0.3);
    color: #ff6b6b;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}

.movie-card-overview {
    font-size: 0.82rem;
    color: #8892b0;
    line-height: 1.6;
    display: -webkit-box;
    -webkit-line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
}

.match-badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background: linear-gradient(135deg, rgba(255, 217, 61, 0.15), rgba(233, 69, 96, 0.15));
    border: 1px solid rgba(255, 217, 61, 0.3);
    color: #ffd93d;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 700;
    margin-top: 0.8rem;
}

/* ── Rating Stars ───────────────────────────────────────────────────────── */
.rating-display {
    display: flex;
    align-items: center;
    gap: 6px;
    margin-bottom: 0.5rem;
}

.rating-star {
    color: #ffd93d;
    font-size: 0.9rem;
}

.rating-value {
    color: #ffd93d;
    font-weight: 700;
    font-size: 0.9rem;
}

/* ── Info pills in selected card ────────────────────────────────────────── */
.info-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 1rem;
}

.info-pill {
    background: rgba(136, 146, 176, 0.1);
    border: 1px solid rgba(136, 146, 176, 0.2);
    color: #8892b0;
    padding: 6px 14px;
    border-radius: 25px;
    font-size: 0.8rem;
    font-weight: 500;
}

.info-pill strong {
    color: #ccd6f6;
}

/* ── Section headers ────────────────────────────────────────────────────── */
.section-header {
    font-size: 1.5rem;
    font-weight: 800;
    color: #ccd6f6;
    margin: 2rem 0 1rem;
    display: flex;
    align-items: center;
    gap: 10px;
}

.section-header span {
    background: linear-gradient(135deg, #e94560, #ffd93d);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* ── Sidebar ────────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0c29 0%, #1a1a2e 100%) !important;
    border-right: 1px solid rgba(136, 146, 176, 0.1);
}

section[data-testid="stSidebar"] .stSelectbox label {
    color: #ccd6f6 !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
}

/* ── Stats row ──────────────────────────────────────────────────────────── */
.stats-container {
    display: flex;
    gap: 1rem;
    margin: 1rem 0;
}

.stat-box {
    flex: 1;
    background: rgba(22, 33, 62, 0.6);
    border: 1px solid rgba(136, 146, 176, 0.1);
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}

.stat-value {
    font-size: 1.6rem;
    font-weight: 800;
    background: linear-gradient(135deg, #e94560, #ffd93d);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.stat-label {
    font-size: 0.75rem;
    color: #8892b0;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 4px;
}

/* ── Footer ─────────────────────────────────────────────────────────────── */
.footer {
    text-align: center;
    color: #4a5568;
    font-size: 0.8rem;
    margin-top: 3rem;
    padding: 1.5rem;
    border-top: 1px solid rgba(136, 146, 176, 0.1);
}

/* ── Streamlit overrides ────────────────────────────────────────────────── */
.stSelectbox > div > div {
    background-color: rgba(22, 33, 62, 0.8) !important;
    border-color: rgba(136, 146, 176, 0.2) !important;
    color: #ccd6f6 !important;
    border-radius: 12px !important;
}

.stSlider > div > div > div > div {
    background-color: #e94560 !important;
}

div[data-testid="stMetric"] {
    background: rgba(22, 33, 62, 0.6);
    border: 1px solid rgba(136, 146, 176, 0.1);
    border-radius: 12px;
    padding: 1rem;
}
</style>
""", unsafe_allow_html=True)


# ── Load Model (cached) ──────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return build_model()


df, similarity_matrix = load_model()

# ── Hero Section ──────────────────────────────────────────────────────────────
st.markdown('<h1 class="hero-title">🎬 CineMatch</h1>', unsafe_allow_html=True)
st.markdown('<p class="hero-subtitle">DISCOVER YOUR NEXT FAVORITE MOVIE</p>', unsafe_allow_html=True)
st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎯 Preferences")
    st.markdown("---")

    # Movie selector
    movie_list = sorted(df["title"].tolist())
    selected_movie = st.selectbox(
        "🎬 Pick a movie you love",
        movie_list,
        index=movie_list.index("Inception"),
        help="Select a movie to get personalized recommendations"
    )

    # Number of recommendations
    num_recs = st.slider(
        "📊 Number of recommendations",
        min_value=3,
        max_value=15,
        value=6,
        step=1,
    )

    # Genre filter
    st.markdown("---")
    st.markdown("### 🏷️ Filter by Genre")
    all_genres = set()
    for genres in df["genres"]:
        for g in genres.split():
            all_genres.add(g)
    all_genres = sorted(all_genres)

    selected_genres = st.multiselect(
        "Show only these genres",
        all_genres,
        default=[],
        help="Leave empty to show all genres"
    )

    # Stats
    st.markdown("---")
    st.markdown("### 📈 Database Stats")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Movies", len(df))
    with col2:
        st.metric("Genres", len(all_genres))

    st.markdown("---")
    st.markdown(
        '<p style="color: #4a5568; font-size: 0.75rem; text-align: center;">'
        'Powered by TF-IDF & Cosine Similarity'
        '</p>',
        unsafe_allow_html=True,
    )

# ── Selected Movie Details ────────────────────────────────────────────────────
movie_details = get_movie_details(selected_movie, df)

# Rating stars
full_stars = int(movie_details["rating"] // 2)
half_star = 1 if movie_details["rating"] % 2 >= 0.5 else 0
stars_html = "⭐" * full_stars + ("✨" if half_star else "")

# Genre tags for selected movie
genre_tags = " ".join(
    [f'<span class="genre-tag">{g}</span>' for g in movie_details["genres"].split()]
)

st.markdown(f"""
<div class="selected-movie-card">
    <div class="selected-movie-title">{movie_details["title"]}</div>
    <div class="selected-movie-year">{movie_details["year"]} &nbsp;·&nbsp; {stars_html} {movie_details["rating"]}/10</div>
    <div class="info-pills">
        <div class="info-pill">🎬 <strong>{movie_details["director"]}</strong></div>
        <div class="info-pill">🎭 <strong>{movie_details["cast"]}</strong></div>
    </div>
    <div style="margin-top: 0.8rem;">{genre_tags}</div>
    <div class="selected-movie-overview">{movie_details["overview"]}</div>
</div>
""", unsafe_allow_html=True)

# ── Recommendations ──────────────────────────────────────────────────────────
st.markdown(
    '<div class="section-header">🍿 <span>Movies You\'ll Love</span></div>',
    unsafe_allow_html=True,
)

recommendations = get_recommendations(selected_movie, df, similarity_matrix, n=num_recs + 10)

# Apply genre filter
if selected_genres:
    recommendations = [
        r for r in recommendations
        if any(g in r["genres"].split() for g in selected_genres)
    ]

recommendations = recommendations[:num_recs]

if not recommendations:
    st.warning("No movies found matching the selected genre filters. Try broadening your selection.")
else:
    # Display in a 3-column grid
    cols_per_row = 3
    for row_start in range(0, len(recommendations), cols_per_row):
        cols = st.columns(cols_per_row)
        for col_idx, col in enumerate(cols):
            rec_idx = row_start + col_idx
            if rec_idx >= len(recommendations):
                break
            rec = recommendations[rec_idx]

            # Rating stars
            r_full = int(rec["rating"] // 2)
            r_stars = "⭐" * r_full

            # Genre tags
            r_genres = " ".join(
                [f'<span class="genre-tag">{g}</span>' for g in rec["genres"].split()[:4]]
            )

            with col:
                st.markdown(f"""
                <div class="movie-card">
                    <div class="movie-rank">{rec_idx + 1}</div>
                    <div class="movie-card-title">{rec["title"]}</div>
                    <div class="movie-card-year">{rec["year"]}</div>
                    <div class="rating-display">
                        <span class="rating-star">{r_stars}</span>
                        <span class="rating-value">{rec["rating"]}</span>
                    </div>
                    <div class="movie-card-genres">{r_genres}</div>
                    <div class="movie-card-overview">{rec["overview"]}</div>
                    <div class="match-badge">🎯 {rec["similarity"]}% Match</div>
                </div>
                """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    Built with ❤️ using Streamlit & Scikit-Learn &nbsp;·&nbsp; CineMatch © 2026
</div>
""", unsafe_allow_html=True)
