import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AniRec – Anime Recommender",
    page_icon="🎌",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

/* Global */
html, body, [class*="css"] {
    font-family: 'Nunito', sans-serif;
}

/* Background */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    color: #f0f0f0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(10px);
    border-right: 1px solid rgba(255,255,255,0.1);
}

[data-testid="stSidebar"] .stMarkdown {
    color: #e0e0e0;
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(120deg, #e94560 0%, #f5a623 100%);
    border-radius: 20px;
    padding: 40px 50px;
    margin-bottom: 30px;
    display: flex;
    align-items: center;
    gap: 30px;
    box-shadow: 0 20px 60px rgba(233,69,96,0.4);
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    color: white;
    margin: 0;
    line-height: 1.1;
    text-shadow: 2px 2px 8px rgba(0,0,0,0.3);
}

.hero-subtitle {
    font-size: 1.1rem;
    color: rgba(255,255,255,0.9);
    margin-top: 8px;
    font-weight: 500;
}

.hero-emoji {
    font-size: 5rem;
    animation: float 3s ease-in-out infinite;
}

@keyframes float {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-10px); }
}

/* Stats Cards */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    margin-bottom: 30px;
}

.stat-card {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    backdrop-filter: blur(10px);
    transition: transform 0.2s, box-shadow 0.2s;
}

.stat-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 30px rgba(0,0,0,0.3);
}

.stat-number {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    color: #f5a623;
}

.stat-label {
    font-size: 0.85rem;
    color: rgba(255,255,255,0.65);
    margin-top: 4px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* Anime Cards */
.anime-card {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 16px;
    padding: 20px 24px;
    margin-bottom: 14px;
    transition: all 0.25s ease;
    position: relative;
    overflow: hidden;
}

.anime-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 5px;
    height: 100%;
    background: linear-gradient(180deg, #e94560, #f5a623);
    border-radius: 5px 0 0 5px;
}

.anime-card:hover {
    background: rgba(255,255,255,0.12);
    transform: translateX(4px);
    box-shadow: 0 8px 25px rgba(0,0,0,0.3);
}

.rank-badge {
    display: inline-block;
    background: linear-gradient(135deg, #e94560, #f5a623);
    color: white;
    font-weight: 800;
    font-size: 0.75rem;
    padding: 3px 10px;
    border-radius: 20px;
    margin-right: 10px;
}

.anime-name {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: #ffffff;
    display: inline;
}

.genre-tag {
    display: inline-block;
    background: rgba(233,69,96,0.25);
    border: 1px solid rgba(233,69,96,0.5);
    color: #f5a;
    color: #ffa0b4;
    font-size: 0.72rem;
    padding: 2px 9px;
    border-radius: 12px;
    margin: 2px 2px;
}

.type-tag {
    display: inline-block;
    background: rgba(245,166,35,0.2);
    border: 1px solid rgba(245,166,35,0.4);
    color: #ffd580;
    font-size: 0.72rem;
    padding: 2px 9px;
    border-radius: 12px;
}

.score-bar-wrap {
    height: 6px;
    background: rgba(255,255,255,0.1);
    border-radius: 3px;
    margin-top: 10px;
    overflow: hidden;
}

.score-bar {
    height: 100%;
    border-radius: 3px;
    background: linear-gradient(90deg, #e94560, #f5a623);
    transition: width 0.6s ease;
}

.meta-row {
    display: flex;
    gap: 20px;
    margin-top: 8px;
    font-size: 0.82rem;
    color: rgba(255,255,255,0.6);
}

.meta-item span {
    color: rgba(255,255,255,0.9);
    font-weight: 600;
}

/* Section Titles */
.section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.6rem;
    font-weight: 700;
    color: white;
    margin-bottom: 20px;
    padding-bottom: 10px;
    border-bottom: 2px solid rgba(233,69,96,0.5);
}

/* Input */
.stSelectbox label, .stSlider label, .stMultiSelect label {
    color: #e0e0e0 !important;
    font-weight: 600 !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.05);
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
}

.stTabs [data-baseweb="tab"] {
    color: rgba(255,255,255,0.6);
    font-weight: 600;
    border-radius: 8px;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #e94560, #f5a623) !important;
    color: white !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #e94560 0%, #f5a623 100%);
    color: white;
    border: none;
    border-radius: 30px;
    font-weight: 700;
    font-size: 1rem;
    padding: 12px 40px;
    letter-spacing: 0.03em;
    transition: all 0.2s;
    box-shadow: 0 6px 20px rgba(233,69,96,0.4);
    width: 100%;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 30px rgba(233,69,96,0.5);
}

/* Dividers */
hr {
    border: 1px solid rgba(255,255,255,0.08);
}

/* No results */
.no-result {
    background: rgba(233,69,96,0.1);
    border: 1px solid rgba(233,69,96,0.3);
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    color: #ffa0b4;
}

/* Footer */
.footer {
    text-align: center;
    color: rgba(255,255,255,0.3);
    font-size: 0.8rem;
    margin-top: 40px;
    padding-top: 20px;
    border-top: 1px solid rgba(255,255,255,0.08);
}
</style>
""", unsafe_allow_html=True)


# ─── Load Model Artifacts ───────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    base = "model"
    pkl_tfidf   = os.path.join(base, "tfidf_vectorizer.pkl")
    pkl_sim     = os.path.join(base, "cosine_sim.pkl")
    pkl_clean   = os.path.join(base, "anime_clean.csv")
    pkl_indices = os.path.join(base, "anime_indices.csv")

    if all(os.path.exists(p) for p in [pkl_tfidf, pkl_sim, pkl_clean, pkl_indices]):
        tfidf      = joblib.load(pkl_tfidf)
        cosine_sim = joblib.load(pkl_sim)
        df         = pd.read_csv(pkl_clean)
        idx_df     = pd.read_csv(pkl_indices, index_col=0)
        indices    = idx_df.iloc[:, 0]
        return tfidf, cosine_sim, df, indices

    raw_candidates = ["anime.csv", os.path.join("data", "anime.csv"), os.path.join("model", "anime.csv")]
    raw_path = next((p for p in raw_candidates if os.path.exists(p)), None)

    if raw_path is None:
        st.error(
            "Dataset not found. Please make sure anime.csv is present in the repository root. "
            "Download it from Kaggle CooperUnion anime-recommendations-database and commit it alongside app.py."
        )
        st.stop()

    with st.spinner("⚙️ Building recommendation model from anime.csv (first run only — takes ~30s)…"):
        df_raw = pd.read_csv(raw_path)
        df = df_raw.dropna(subset=["genre"]).copy()
        df["genre_clean"] = df["genre"].str.replace(", ", " ").str.replace(",", " ")
        df["type"]        = df["type"].fillna("Unknown")
        df["rating"]      = df["rating"].fillna(df["rating"].median())
        df["episodes"]    = pd.to_numeric(df["episodes"], errors="coerce").fillna(1)
        df["content_features"] = df["genre_clean"] + " " + df["type"]
        df = df.reset_index(drop=True)

        tfidf      = TfidfVectorizer(max_features=500, stop_words="english")
        tfidf_mat  = tfidf.fit_transform(df["content_features"])
        cosine_sim = cosine_similarity(tfidf_mat, tfidf_mat)
        indices    = pd.Series(df.index, index=df["name"])

        try:
            os.makedirs(base, exist_ok=True)
            joblib.dump(tfidf,      pkl_tfidf)
            joblib.dump(cosine_sim, pkl_sim)
            df.to_csv(pkl_clean,    index=False)
            indices.to_csv(pkl_indices)
        except Exception:
            pass

    return tfidf, cosine_sim, df, indices


tfidf, cosine_sim, df_model, indices = load_model()
all_titles = sorted(df_model['name'].dropna().unique().tolist())
all_genres = sorted(set(g.strip() for gs in df_model['genre'].dropna() for g in gs.split(',')))
all_types = sorted(df_model['type'].dropna().unique().tolist())


# ─── Helpers ────────────────────────────────────────────────────────────────────
def recommend_anime(title, n=10):
    if title not in indices.index:
        return pd.DataFrame()
    idx = indices[title]
    if isinstance(idx, pd.Series):
        idx = int(idx.iloc[0])
    else:
        idx = int(idx)
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:n+1]
    anime_indices = [i[0] for i in sim_scores]
    result = df_model.iloc[anime_indices][['name', 'genre', 'type', 'rating', 'members']].copy()
    result['similarity'] = [round(i[1] * 100, 1) for i in sim_scores]
    return result.reset_index(drop=True)


def format_members(n):
    if n >= 1_000_000:
        return f"{n/1_000_000:.1f}M"
    elif n >= 1_000:
        return f"{n/1_000:.0f}K"
    return str(n)


def rating_stars(r):
    filled = int(round(r / 2))
    return "⭐" * filled + "☆" * (5 - filled)


def render_card(i, row):
    genres = ', '.join([f'<span class="genre-tag">{g.strip()}</span>' for g in str(row['genre']).split(',')[:4]])
    members_fmt = format_members(int(row['members'])) if pd.notna(row['members']) else 'N/A'
    rating = round(float(row['rating']), 2) if pd.notna(row['rating']) else 0
    sim = row['similarity']
    sim_width = sim

    st.markdown(f"""
    <div class="anime-card">
        <div>
            <span class="rank-badge">#{i+1}</span>
            <span class="anime-name">{row['name']}</span>
            &nbsp;&nbsp;<span class="type-tag">{row['type']}</span>
        </div>
        <div style="margin-top:8px;">{genres}</div>
        <div class="meta-row">
            <div class="meta-item">⭐ Rating: <span>{rating}/10</span></div>
            <div class="meta-item">👥 Members: <span>{members_fmt}</span></div>
            <div class="meta-item">🎯 Match: <span>{sim}%</span></div>
        </div>
        <div class="score-bar-wrap">
            <div class="score-bar" style="width:{sim_width}%"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ─── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎌 AniRec")
    st.markdown("---")
    st.markdown("### ⚙️ Settings")

    n_recs = st.slider("Number of Recommendations", 5, 20, 10, key="n_recs")
    filter_type = st.multiselect("Filter by Type", all_types, default=[], key="filter_type")

    st.markdown("---")
    st.markdown("### 📊 Dataset Stats")
    st.markdown(f"- 🎬 Total Anime: **{len(df_model):,}**")
    st.markdown(f"- 🏷️ Genres: **{len(all_genres)}**")
    st.markdown(f"- 📺 Types: **{len(all_types)}**")
    avg_r = df_model['rating'].mean()
    st.markdown(f"- ⭐ Avg Rating: **{avg_r:.2f}**")

    st.markdown("---")
    st.markdown("### 🔍 About")
    st.markdown("""
    **Content-Based Filtering** using:
    - TF-IDF Vectorization
    - Cosine Similarity
    - Features: Genre + Type
    """)


# ─── Main Layout ─────────────────────────────────────────────────────────────────

# Hero
st.markdown("""
<div class="hero-banner">
    <div class="hero-emoji">🎌</div>
    <div>
        <div class="hero-title">AniRec</div>
        <div class="hero-subtitle">Your AI-Powered Anime Recommendation System &nbsp;·&nbsp; Discover your next obsession</div>
    </div>
</div>
""", unsafe_allow_html=True)

# Stats row
total = len(df_model)
avg_rating = df_model['rating'].mean()
top_genre = df_model['genre'].dropna().str.split(',').explode().str.strip().value_counts().index[0]
most_popular = df_model.nlargest(1, 'members')['name'].values[0]

st.markdown(f"""
<div class="stat-grid">
    <div class="stat-card">
        <div class="stat-number">{total:,}</div>
        <div class="stat-label">Anime Titles</div>
    </div>
    <div class="stat-card">
        <div class="stat-number">{avg_rating:.2f}</div>
        <div class="stat-label">Avg Rating</div>
    </div>
    <div class="stat-card">
        <div class="stat-number">{top_genre}</div>
        <div class="stat-label">Top Genre</div>
    </div>
    <div class="stat-card">
        <div class="stat-number" style="font-size:1rem;">{most_popular[:18]}…</div>
        <div class="stat-label">Most Popular</div>
    </div>
</div>
""", unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3 = st.tabs(["🔍 Recommendations", "📊 EDA Dashboard", "🏆 Top Charts"])

# ─── TAB 1: Recommendations ──────────────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-title">Find Similar Anime</div>', unsafe_allow_html=True)

    col_input, col_btn = st.columns([5, 1])
    with col_input:
        selected_anime = st.selectbox(
            "🎯 Search for an anime you love:",
            options=all_titles,
            index=all_titles.index("Naruto") if "Naruto" in all_titles else 0,
            key="anime_select"
        )
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        get_recs = st.button("✨ Recommend", key="rec_btn")

    if get_recs or selected_anime:
        results = recommend_anime(selected_anime, n=n_recs)

        if filter_type:
            results = results[results['type'].isin(filter_type)]

        if results.empty:
            st.markdown('<div class="no-result">😕 No results found. Try a different anime or adjust filters.</div>', unsafe_allow_html=True)
        else:
            # Selected anime info
            sel_info = df_model[df_model['name'] == selected_anime].iloc[0] if selected_anime in df_model['name'].values else None
            if sel_info is not None:
                with st.expander(f"📋 About: {selected_anime}", expanded=True):
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("⭐ Rating", f"{sel_info['rating']:.2f}/10")
                    c2.metric("📺 Type", sel_info['type'])
                    c3.metric("👥 Members", format_members(int(sel_info['members'])))
                    c4.metric("🎬 Episodes", int(sel_info['episodes']) if pd.notna(sel_info['episodes']) else "?")

            st.markdown(f"<br>**🎌 {len(results)} Anime Recommendations for '{selected_anime}':**", unsafe_allow_html=True)

            col_cards, col_chart = st.columns([3, 2])

            with col_cards:
                for i, row in results.iterrows():
                    render_card(i, row)

            with col_chart:
                st.markdown("**🎯 Similarity Scores**")
                fig, ax = plt.subplots(figsize=(6, max(4, len(results)*0.55)))
                fig.patch.set_alpha(0)
                ax.set_facecolor('none')
                names = [n[:25] + '…' if len(n) > 25 else n for n in results['name'][::-1]]
                scores = results['similarity'][::-1]
                colors = plt.cm.YlOrRd(np.linspace(0.4, 0.9, len(scores)))
                bars = ax.barh(names, scores, color=colors, height=0.6)
                ax.set_xlabel('Similarity Score (%)', color='white', fontsize=9)
                ax.set_xlim(0, 110)
                ax.tick_params(colors='white', labelsize=8)
                for spine in ax.spines.values():
                    spine.set_edgecolor((1, 1, 1, 0.2))
                for bar, score in zip(bars, scores):
                    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                            f'{score:.1f}%', va='center', color='white', fontsize=8)
                plt.tight_layout()
                st.pyplot(fig, transparent=True)
                plt.close()

                st.markdown("<br>**🏷️ Genre Distribution in Results**", unsafe_allow_html=True)
                genre_counts = results['genre'].dropna().str.split(',').explode().str.strip().value_counts().head(8)
                fig2, ax2 = plt.subplots(figsize=(5, 4))
                fig2.patch.set_alpha(0)
                ax2.set_facecolor('none')
                wedges, texts, autotexts = ax2.pie(
                    genre_counts.values, labels=genre_counts.index,
                    autopct='%1.0f%%', startangle=90,
                    colors=plt.cm.Set2(np.linspace(0, 1, len(genre_counts))),
                    textprops={'color': 'white', 'fontsize': 8}
                )
                for at in autotexts:
                    at.set_color('white')
                    at.set_fontsize(8)
                plt.tight_layout()
                st.pyplot(fig2, transparent=True)
                plt.close()


# ─── TAB 2: EDA Dashboard ────────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-title">Exploratory Data Analysis</div>', unsafe_allow_html=True)

    r1c1, r1c2 = st.columns(2)

    with r1c1:
        st.markdown("**📺 Anime Type Distribution**")
        type_counts = df_model['type'].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_alpha(0); ax.set_facecolor('none')
        colors = plt.cm.Set2(np.linspace(0, 1, len(type_counts)))
        wedges, texts, autotexts = ax.pie(type_counts.values, labels=type_counts.index,
                                           autopct='%1.1f%%', startangle=140, colors=colors,
                                           textprops={'color': 'white', 'fontsize': 9})
        for at in autotexts: at.set_color('white')
        plt.tight_layout()
        st.pyplot(fig, transparent=True); plt.close()

    with r1c2:
        st.markdown("**⭐ Rating Distribution**")
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_alpha(0); ax.set_facecolor('none')
        ax.hist(df_model['rating'].dropna(), bins=40, color='#e94560', edgecolor='none', alpha=0.8)
        ax.set_xlabel('Rating', color='white'); ax.set_ylabel('Count', color='white')
        ax.tick_params(colors='white')
        for spine in ax.spines.values(): spine.set_edgecolor((1, 1, 1, 0.15))
        skew_val = df_model['rating'].skew()
        ax.text(0.05, 0.92, f'Skewness: {skew_val:.3f}', transform=ax.transAxes,
                color='#f5a623', fontsize=10, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig, transparent=True); plt.close()

    r2c1, r2c2 = st.columns(2)

    with r2c1:
        st.markdown("**👥 Members Distribution (Log Scale)**")
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_alpha(0); ax.set_facecolor('none')
        log_members = np.log1p(df_model['members'])
        ax.hist(log_members, bins=40, color='#f5a623', edgecolor='none', alpha=0.8)
        ax.set_xlabel('log1p(Members)', color='white'); ax.set_ylabel('Count', color='white')
        ax.tick_params(colors='white')
        for spine in ax.spines.values(): spine.set_edgecolor((1, 1, 1, 0.15))
        skew_val = log_members.skew()
        ax.text(0.05, 0.92, f'Skewness (log): {skew_val:.3f}', transform=ax.transAxes,
                color='#e94560', fontsize=10, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig, transparent=True); plt.close()

    with r2c2:
        st.markdown("**🎭 Top 15 Genres**")
        genre_series = df_model['genre'].dropna().str.split(',').explode().str.strip()
        top_genres = genre_series.value_counts().head(15)
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_alpha(0); ax.set_facecolor('none')
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_genres)))
        ax.barh(top_genres.index[::-1], top_genres.values[::-1], color=colors[::-1])
        ax.set_xlabel('Count', color='white')
        ax.tick_params(colors='white', labelsize=8)
        for spine in ax.spines.values(): spine.set_edgecolor((1, 1, 1, 0.1))
        plt.tight_layout()
        st.pyplot(fig, transparent=True); plt.close()

    st.markdown("**📦 Rating vs Members Scatter**")
    fig, ax = plt.subplots(figsize=(12, 4))
    fig.patch.set_alpha(0); ax.set_facecolor('none')
    sc = ax.scatter(df_model['rating'], np.log1p(df_model['members']),
                    alpha=0.25, c=df_model['rating'], cmap='YlOrRd', s=8)
    ax.set_xlabel('Rating', color='white'); ax.set_ylabel('log1p(Members)', color='white')
    ax.tick_params(colors='white')
    for spine in ax.spines.values(): spine.set_edgecolor((1, 1, 1, 0.1))
    plt.colorbar(sc, ax=ax, label='Rating')
    plt.tight_layout()
    st.pyplot(fig, transparent=True); plt.close()

    st.markdown("**📐 Skewness Summary**")
    skew_data = {
        'Column': ['rating', 'members', 'log1p(members)', 'episodes'],
        'Skewness': [
            round(df_model['rating'].skew(), 4),
            round(df_model['members'].skew(), 4),
            round(np.log1p(df_model['members']).skew(), 4),
            round(df_model['episodes'].skew(), 4),
        ],
        'Interpretation': ['Near-normal', 'Highly right-skewed', 'Reduced skewness after log', 'Right-skewed']
    }
    st.dataframe(pd.DataFrame(skew_data), use_container_width=True, hide_index=True)


# ─── TAB 3: Top Charts ───────────────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-title">🏆 Top Charts</div>', unsafe_allow_html=True)

    tc1, tc2 = st.columns(2)

    with tc1:
        st.markdown("**⭐ Top 15 Highest Rated Anime**")
        top_rated = df_model.dropna(subset=['rating']).nlargest(15, 'rating')[['name', 'rating', 'type']]
        fig, ax = plt.subplots(figsize=(7, 6))
        fig.patch.set_alpha(0); ax.set_facecolor('none')
        colors = plt.cm.YlOrRd(np.linspace(0.4, 1.0, len(top_rated)))
        names = [n[:30] + '…' if len(n) > 30 else n for n in top_rated['name'][::-1]]
        ax.barh(names, top_rated['rating'][::-1].values, color=colors, height=0.65)
        ax.set_xlabel('Rating', color='white')
        ax.set_xlim(8, 10.5)
        ax.tick_params(colors='white', labelsize=8)
        for spine in ax.spines.values(): spine.set_edgecolor((1, 1, 1, 0.1))
        for i, (bar, rating) in enumerate(zip(ax.patches, top_rated['rating'][::-1])):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                    f'{rating:.2f}', va='center', color='white', fontsize=8)
        plt.tight_layout()
        st.pyplot(fig, transparent=True); plt.close()

    with tc2:
        st.markdown("**👥 Top 15 Most Popular (by Members)**")
        top_pop = df_model.nlargest(15, 'members')[['name', 'members', 'type']]
        fig, ax = plt.subplots(figsize=(7, 6))
        fig.patch.set_alpha(0); ax.set_facecolor('none')
        colors = plt.cm.cool(np.linspace(0.3, 0.9, len(top_pop)))
        names = [n[:28] + '…' if len(n) > 28 else n for n in top_pop['name'][::-1]]
        ax.barh(names, np.log1p(top_pop['members'][::-1].values), color=colors, height=0.65)
        ax.set_xlabel('log1p(Members)', color='white')
        ax.tick_params(colors='white', labelsize=8)
        for spine in ax.spines.values(): spine.set_edgecolor((1, 1, 1, 0.1))
        plt.tight_layout()
        st.pyplot(fig, transparent=True); plt.close()

    st.markdown("**📋 Full Top 20 Table: Rating + Members**")
    top20 = df_model.dropna(subset=['rating']).nlargest(20, 'rating')[
        ['name', 'genre', 'type', 'rating', 'members', 'episodes']
    ].reset_index(drop=True)
    top20.index += 1
    top20['members'] = top20['members'].apply(lambda x: format_members(int(x)) if pd.notna(x) else 'N/A')
    st.dataframe(top20, use_container_width=True)

# ─── Footer ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    🎌 AniRec · Built with Streamlit & scikit-learn · Dataset: Kaggle Anime Recommendations Database
    <br>Content-Based Filtering using TF-IDF + Cosine Similarity
</div>
""", unsafe_allow_html=True)
