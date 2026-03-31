# 🎌 AniRec – Anime Recommendation System

An end-to-end content-based anime recommender using **TF-IDF + Cosine Similarity**, with a professional Streamlit UI.

---

## 📁 Project Structure

```
anime-recommendation/
│
├── Anime_Recommendation_System.ipynb   ← Complete Jupyter notebook (EDA + Model)
├── app.py                               ← Streamlit web application
├── requirements.txt                     ← Python dependencies
├── anime.csv                            ← Raw dataset (from Kaggle)
├── README.md                            ← This file
│
└── model/                               ← Saved model artifacts
    ├── tfidf_vectorizer.pkl             ← Fitted TF-IDF vectorizer
    ├── cosine_sim.pkl                   ← Precomputed cosine similarity matrix
    ├── anime_clean.csv                  ← Cleaned dataset used by app
    └── anime_indices.csv                ← Anime name → index mapping
```

---

## ⚙️ Setup Instructions

### 1. Clone / download the project folder

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Place the dataset
Download `anime.csv` from [Kaggle](https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database/data) and place it in the project root.

### 4. Build model artifacts (run once)
Open `Anime_Recommendation_System.ipynb` in Jupyter/VS Code and run all cells.  
This will create the `model/` folder with all required pickle files.

### 5. Launch Streamlit app
```bash
streamlit run app.py
```

---

## 🧠 How It Works

| Step | Description |
|------|-------------|
| EDA | Explore anime dataset, check distributions, visualize genres, ratings, popularity |
| Skewness | `members` column is highly right-skewed → log transformation applied |
| Feature Engineering | Combine `genre` + `type` into content features |
| TF-IDF | Vectorize content features (500 terms) |
| Cosine Similarity | Compute pairwise similarity for all 12,232 anime |
| Recommender | Given an anime, return top-N most similar based on cosine score |

---

## 🚀 Features of the App

- 🔍 **Search** any anime and get instant recommendations
- 🎯 **Similarity scores** visualized with bar charts
- 🏷️ **Filter** by anime type (TV, Movie, OVA, etc.)
- 📊 **EDA Dashboard** – distributions, genre charts, scatter plots
- 🏆 **Top Charts** – highest rated and most popular anime
- 🎨 Professional dark UI with anime aesthetic

---

## 📊 Dataset

- Source: [Kaggle – Anime Recommendations Database](https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database/data)
- Reference notebook: [BenRoshan – Content & Collaborative Recommendation](https://www.kaggle.com/code/benroshan/content-collaborative-anime-recommendation)
- Records: 12,294 anime titles
- Features: anime_id, name, genre, type, episodes, rating, members
