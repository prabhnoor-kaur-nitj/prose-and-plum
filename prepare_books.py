import ast
import re
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

RAW_CSV = "data/books_1.Best_Books_Ever.csv"
TOP_N = 8000
N_CLUSTERS = 10


def parse_list(val):
    if pd.isna(val):
        return []
    try:
        items = ast.literal_eval(str(val))
        return [str(x).strip() for x in items if str(x).strip()]
    except (ValueError, SyntaxError):
        return []


def parse_pages(val):
    if pd.isna(val):
        return np.nan
    match = re.search(r"\d+", str(val))
    return int(match.group()) if match else np.nan


def parse_year(val):
    if pd.isna(val):
        return np.nan
    match = re.search(r"(1[5-9]\d{2}|20[0-2]\d)", str(val))
    if match:
        return int(match.group())
    # Fallback for 2-digit years like '09/14/08'
    match_short = re.search(r"/(\d{2})$", str(val).strip())
    if match_short:
        yy = int(match_short.group(1))
        return 1900 + yy if yy > 26 else 2000 + yy
    return np.nan


def main():
    print("Loading raw dataset...")
    df = pd.read_csv(RAW_CSV)

    # Filter to English books with valid descriptions and cover images
    df = df[df["language"].fillna("").str.lower() == "english"].copy()
    df["description"] = df["description"].fillna("").astype(str).str.strip()
    df = df[df["description"].str.len() >= 80]

    # Parse numeric columns
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["numRatings"] = pd.to_numeric(df["numRatings"], errors="coerce").fillna(0)
    df["pages_num"] = df["pages"].apply(parse_pages)
    df["year"] = df["publishDate"].apply(parse_year)
    df["first_year"] = df["firstPublishDate"].apply(parse_year)
    df["year"] = df["first_year"].fillna(df["year"])

    # Clean titles and deduplicate (keep highest numRatings)
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["author"] = df["author"].fillna("Unknown Author").astype(str).str.strip()
    df = df.sort_values("numRatings", ascending=False).drop_duplicates(subset=["title", "author"])

    # Parse genres and setting
    df["genres_list"] = df["genres"].apply(parse_list)
    df["genres_str"] = df["genres_list"].apply(lambda x: ", ".join(x[:8]))
    df["setting_list"] = df["setting"].apply(parse_list)
    df["setting_str"] = df["setting_list"].apply(lambda x: ", ".join(x[:3]))

    # Keep top N well-rated books
    df = df[df["rating"] >= 3.3].head(TOP_N).reset_index(drop=True)
    print(f"Cleaned dataset: {len(df)} books")

    # Build rich text for semantic vibe embeddings
    df["vibe_text"] = (
        df["title"]
        + " | Genres: " + df["genres_str"]
        + np.where(df["setting_str"] != "", " | Setting: " + df["setting_str"], "")
        + " | " + df["description"].str.slice(0, 700)
    )

    print("Computing dense embeddings with all-MiniLM-L6-v2...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(
        df["vibe_text"].tolist(),
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    # K-Means clustering + 2D PCA for Vibe Galaxy
    print("Computing K-Means vibe clusters and PCA coordinates...")
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(embeddings)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(embeddings)
    df["pca_x"] = coords[:, 0]
    df["pca_y"] = coords[:, 1]

    # Auto-label each cluster using its most common genre
    cluster_labels = {}
    for c in range(N_CLUSTERS):
        genres_in_c = (
            df.loc[df["cluster"] == c, "genres_list"]
            .explode()
            .dropna()
        )
        # Skip overly generic tags
        skip = {"Fiction", "Audiobook", "Adult", "Novels", "Contemporary", "Classics"}
        top = [g for g in genres_in_c.value_counts().index if g not in skip][:2]
        cluster_labels[c] = " & ".join(top) if top else f"Neighborhood {c + 1}"
    df["vibe_cluster"] = df["cluster"].map(cluster_labels)

    # Save slim clean CSV
    out_cols = [
        "bookId", "title", "author", "series", "rating", "numRatings",
        "pages_num", "year", "genres_str", "setting_str", "description",
        "coverImg", "cluster", "vibe_cluster", "pca_x", "pca_y",
    ]
    df[out_cols].to_csv("books_clean.csv", index=False)
    np.save("book_embeddings.npy", embeddings)
    print("Saved books_clean.csv and book_embeddings.npy!")


if __name__ == "__main__":
    main()
