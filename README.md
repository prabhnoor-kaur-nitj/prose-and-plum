# Prose & Plum

> *Discover books by mood, aesthetic, and feeling — not just genre.*

**Prose & Plum** is a semantic book recommendation engine built with **Streamlit**, **Sentence-Transformers**, and **Supabase**. Instead of rigid genre filters, describe a vibe—like *"rainy autumn dark academia, old libraries and secrets"* or *"slow-burn yearning with a bittersweet ending"*—and find books that actually read that way.

**[Live App](https://prose-and-plum.streamlit.app)** · **[GitHub Repository](https://github.com/prabhnoor-kaur-nitj/prose-and-plum)**

---

## Screenshots

| Landing Page | How It Works |
| :---: | :---: |
| ![Landing Page](screenshots/landing%20page.png) | ![How It Works](screenshots/how%20it%20works.png) |

| Vibe Search | If You Liked… |
| :---: | :---: |
| ![Vibe Search](screenshots/vibe%20search.png) | ![If You Liked](screenshots/if%20you%20liked.png) |

### Interactive 3D Shelves
![The Shelf](screenshots/the%20shelf.png)

---

## Features

- **Vibe Search (Semantic NLP):** Encodes user mood prompts and book blurbs with `all-MiniLM-L6-v2` to match books by atmosphere and feeling using cosine similarity.
- **If You Liked…:** Pick any book from the catalog to surface similar reads while filtering out duplicate titles and books from the same series.
- **Interactive 3D Walnut Shelves:** Organize your **Already Read** (with 1–5 star ratings), **To Be Read (TBR)**, and **Curated For You** books on custom bookcases. Hover to slide spines and click any spine to pull the book off the shelf and view its blurb.
- **Personalized Taste Vector:** Combines your star-rated read books and TBR picks into a weighted taste vector (with series and author deduplication) to curate fresh recommendations.
- **Accounts & Cloud Sync:** Built-in Sign Up / Log In powered by **Supabase Auth** and an RLS-protected PostgreSQL database (`user_shelves`) so your shelves persist across sessions.
- **Refined Filters:** Filter recommendations by minimum rating, max page count, publication era, and required genres.
- **Custom Dark-Academia UI:** Warm aged-parchment palette, serif/calligraphy typography, light-theme BaseWeb overrides, and scattered die-cut transparent stickers.

---

## Tech Stack

- **Frontend / App Framework:** Streamlit (with custom CSS & HTML/JS components)
- **NLP / Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`), NumPy (`float16` compressed embeddings)
- **Data Processing:** Pandas
- **Backend / Auth / Database:** Supabase (Auth + PostgreSQL with Row Level Security)

---

## Project Structure

prose-and-plum/
├── .streamlit/
│   ├── config.toml          # Streamlit theme configuration
│   └── secrets.toml         # Local Supabase credentials (gitignored)
├── screenshots/             # App screenshots for README
├── stickers/                # 20 transparent die-cut PNG stickers
├── app.py                   # Main Streamlit application
├── books_clean.csv          # Cleaned book metadata
├── book_embeddings.npy      # Row-aligned float16 sentence embeddings
├── requirements.txt         # Python dependencies
└── .gitignore

---

## Local Setup

1. **Clone the repository**
   git clone https://github.com/prabhnoor-kaur-nitj/prose-and-plum.git
   cd prose-and-plum

2. **Install dependencies**
   pip install -r requirements.txt

3. **Set up Supabase**
   Run this SQL in your Supabase SQL Editor to create the `user_shelves` table with Row Level Security:

   create table if not exists public.user_shelves (
     user_id uuid primary key references auth.users(id) on delete cascade,
     read_books jsonb not null default '{}'::jsonb,
     tbr_books jsonb not null default '[]'::jsonb,
     updated_at timestamptz not null default now()
   );

   alter table public.user_shelves enable row level security;

   create policy "Users manage their own shelves"
     on public.user_shelves
     for all
     using (auth.uid() = user_id)
     with check (auth.uid() = user_id);

   grant usage on schema public to anon, authenticated;
   grant select, insert, update, delete on table public.user_shelves to authenticated;

4. **Configure secrets**
   Create `.streamlit/secrets.toml` and add your Supabase project URL and **Publishable** key:

   SUPABASE_URL = "https://your-project-ref.supabase.co"
   SUPABASE_KEY = "sb_publishable_your_key_here"

5. **Run the app**
   python -m streamlit run app.py

---

## Author

Built by **Prabhnoor Kaur** — [GitHub](https://github.com/prabhnoor-kaur-nitj)
