"""Prose & Plum: a semantic book vibe matcher. Run with: streamlit run app.py"""
import base64, html, json, random, re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sentence_transformers import SentenceTransformer
from supabase import create_client

ROOT = Path(__file__).parent
st.set_page_config(page_title="Prose & Plum", page_icon="📚", layout="wide")

FONTS = "https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;0,700;1,500;1,700&family=Inter:wght@400;500;600&family=Monsieur+La+Doulaise&display=swap"
CSS = """
@import url('FONTS');
:root{--bg:#E3D1BA;--card:#FFFBF5;--plum:#3E1326;--fig:#6B2D48;--gold:#8A6244;--ink:#1F1418;
 --script:'Monsieur La Doulaise',cursive;--serif:'Cormorant Garamond',Georgia,serif;--sans:'Inter',sans-serif}
.stApp{background:var(--bg) radial-gradient(rgba(138,98,68,.16) 1px,transparent 1px) 0 0/7px 7px;color:var(--ink);font-family:var(--sans)}
header[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:4rem;max-width:1180px;position:relative;z-index:2}
p,label,li,input,textarea,button{font-family:var(--sans)}
label p,[data-testid="stCaptionContainer"] p{color:var(--ink)!important;opacity:1}
section[data-testid="stSidebar"]{background:var(--card);border-right:1px solid var(--gold);color:var(--ink);z-index:5}
/* light inputs, dropdowns, popovers */
[data-baseweb="select"]>div,[data-baseweb="input"],[data-baseweb="base-input"],input,textarea,
[data-baseweb="popover"]>div,[data-baseweb="menu"],[role="listbox"],[data-testid="stSelectboxVirtualDropdown"]{background-color:var(--card)!important;color:var(--ink)!important}
[data-baseweb="select"]>div,[data-baseweb="input"]{border-color:var(--gold)!important}
[data-baseweb="select"] *,[role="option"],[role="option"] *{color:var(--ink)!important}
[role="option"]:hover,[role="option"][aria-selected="true"]{background-color:#EEDFCB!important}
[data-baseweb="tag"],[data-baseweb="tag"] *{background-color:var(--plum)!important;color:#FFFBF5!important}
input::placeholder{color:#6d5960!important;opacity:1}
.stButton button{background:var(--card);color:var(--plum);border:1px solid var(--gold);border-radius:999px;white-space:normal}
.stButton button:hover{border-color:var(--plum);background:#F3E6D5;color:var(--plum)}
.stButton button[kind="primary"],button[data-testid="stBaseButton-primary"]{background:var(--plum);color:#FFFBF5}
.stButton button[kind="primary"] p,button[data-testid="stBaseButton-primary"] p{color:#FFFBF5!important}
/* Tabs in clean editorial serif — NOT the main calligraphy font */
[data-baseweb="tab-list"]{gap:2rem;border-bottom:1.5px solid var(--gold)}
button[data-baseweb="tab"],[role="tab"]{background:transparent!important;height:auto;color:var(--fig)!important;padding:8px 6px!important}
[role="tab"] p{font-family:var(--serif)!important;font-size:1.35rem!important;font-weight:600!important;letter-spacing:.02em!important;line-height:1.25!important}
[role="tab"][aria-selected="true"]{color:var(--plum)!important;border-bottom:3px solid var(--plum)!important}
[role="tab"][aria-selected="true"] p{font-weight:700!important;color:var(--plum)!important}
/* Hero & Landing Page */
.hero{background:var(--card);border:4px double var(--gold);border-radius:6px;text-align:center;padding:3.5rem 1rem 2.5rem}
.title{font-family:var(--script);color:var(--plum);font-size:clamp(3.6rem,10vw,8rem);line-height:1.25;padding:0 .3em;display:inline-block;animation:ink 2.4s ease-out both}
.mini{font-size:3.4rem;animation:none}
@keyframes ink{from{clip-path:inset(0 100% 0 0);filter:blur(3px)}to{clip-path:inset(0 0 0 0);filter:blur(0)}}
.tagline{font:italic 500 1.5rem var(--serif);color:var(--fig)}
.flourish{color:var(--gold);letter-spacing:.4em;margin-top:1rem}
.fan{display:flex;justify-content:center;align-items:center;padding:3.5rem 0 4rem}
.fan img{width:min(17vw,160px);aspect-ratio:2/3;object-fit:cover;margin:0 -.8vw;border:4px solid var(--card);border-radius:4px;box-shadow:0 10px 22px #3e132655;transform-origin:bottom;transition:.3s}
.fan img:hover{transform:translateY(-20px) scale(1.08)!important;z-index:5}
/* Scattered full-page floating stickers */
.sticker-scatter{position:fixed;inset:0;pointer-events:none;z-index:0;overflow:hidden}
.sticker-float{position:fixed;height:150px;width:auto;max-width:170px;object-fit:contain;background:transparent;border:none;filter:drop-shadow(0 10px 14px rgba(62,19,38,0.24));pointer-events:auto;cursor:grab;transition:transform 0.28s cubic-bezier(0.22,1,0.36,1),filter 0.28s ease;z-index:0}
.sticker-float:hover{transform:scale(1.16) rotate(0deg)!important;filter:drop-shadow(0 18px 24px rgba(62,19,38,0.36));z-index:40}
.marquee{background:var(--plum);overflow:hidden;white-space:nowrap;padding:.9rem 0;margin:2rem 0}
.marquee div{display:inline-block;animation:roll 35s linear infinite}
.marquee span{color:#FFFBF5;font:italic 500 1.35rem var(--serif)}
@keyframes roll{to{transform:translateX(-50%)}}
.chapters{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:1.2rem}
.chapter,.book{background:var(--card);border:1px solid var(--gold);border-radius:8px;padding:1.3rem}
.chapter h3{font:700 1.4rem var(--serif);color:var(--plum)}
.book{display:flex;gap:1.3rem;height:auto;overflow:visible;margin-top:1.2rem}
.cover{width:110px;height:165px;object-fit:cover;flex:none;border-radius:4px;background:var(--plum);color:#FFFBF5;display:flex;align-items:center;justify-content:center;text-align:center;font:italic 1rem var(--serif)}
.bt{font:700 1.6rem/1.2 var(--serif);color:var(--plum)}
.by{font:italic 500 1.15rem var(--serif);color:var(--fig)}
.meta{font-size:.82rem;margin:.3rem 0 .7rem}
.tag{display:inline-block;border:1px solid var(--gold);border-radius:99px;padding:0 .6rem;margin:0 .3rem .3rem 0}
.blurb{font-size:.93rem;line-height:1.65}
.book summary{cursor:pointer;color:var(--fig);font-weight:600;font-size:.85rem;margin-top:.5rem}
@media(max-width:900px){.sticker-float{display:none}}
@media(max-width:600px){.book{flex-direction:column}}
@media(prefers-reduced-motion:reduce){.title,.marquee div{animation:none}}
""".replace("FONTS", FONTS)
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

SPINE_PALETTE = [
    ("#3E1326", "#F7EFE5"),  # Deep Plum
    ("#253629", "#EFE6D5"),  # Forest Moss
    ("#5C2020", "#F7EBD9"),  # Oxblood Burgundy
    ("#212A3E", "#F2E9DC"),  # Midnight Navy
    ("#6B4226", "#FAF0E1"),  # Aged Cognac
    ("#7D3B55", "#FFFFFF"),  # Muted Fig
    ("#3B2820", "#EFE3D0"),  # Dark Espresso
    ("#DFD1BE", "#2B1B20"),  # Vintage Parchment
]


def text(v):
    return "" if pd.isna(v) else str(v)

def esc(v):
    return html.escape(text(v)).replace("$", "&#36;")

def authors(v):
    names = [re.sub(r"\([^)]*\)", "", a).strip() for a in text(v).split(",")]
    return ", ".join([n for n in names if n][:2]) or "Unknown author"

def author_key(v):
    return authors(v).split(",")[0].lower()

def series_key(row):
    s = text(row["series"])
    if not s:  # fall back to a "(Series, #1)" suffix in the title
        m = re.search(r"\(([^()]*#[^()]*)\)", text(row["title"]))
        s = m.group(1) if m else ""
    return re.sub(r"\s*(#.*|\(.*|,\s*$)", "", s).strip(" ,").lower()

def genres(v):
    return [g.strip(" '\"") for g in re.split(r"[,|;]", text(v).strip("[]")) if g.strip(" '\"")]

def summary(v, limit=420):
    """Return (preview made of whole sentences, whether text was shortened)."""
    s = " ".join(text(v).split())
    if len(s) <= limit:
        return s, False
    ends = [m.end() for m in re.finditer(r"[.!?…][\"”’')]*(?=\s|$)", s)]
    fit = [e for e in ends if e <= limit]
    cut = fit[-1] if fit else (ends[0] if ends else len(s))
    return s[:cut], cut < len(s)


@st.cache_data
def load_data():
    d = pd.read_csv(ROOT / "books_clean.csv").reset_index(drop=True)
    e = np.load(ROOT / "book_embeddings.npy")
    if len(d) != len(e):
        st.error("books_clean.csv and book_embeddings.npy have different row counts.")
        st.stop()
    for c in ["rating", "numRatings", "pages_num", "year"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d, e

@st.cache_resource(show_spinner="Waking the librarian…")
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def get_supabase():
    return create_client(st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"])

@st.cache_data
def load_stickers():
    files = sorted(p for p in (ROOT / "stickers").glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
    mime = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png", ".webp": "webp"}
    return [f"data:image/{mime[p.suffix.lower()]};base64,{base64.b64encode(p.read_bytes()).decode()}" for p in files[:20]]


df, emb = load_data()
stickers = load_stickers()
ss = st.session_state
ss.setdefault("page", "home")
ss.setdefault("read", {})  # row index -> stars
ss.setdefault("tbr", [])
ss.setdefault("query", "")

# Shuffle all 20 stickers once per session so each of the 4 sections gets 5 unique ones
if "sticker_order" not in ss or len(ss.sticker_order) != len(stickers):
    ss.sticker_order = random.sample(range(len(stickers)), len(stickers))


def load_user_shelves(user_id):
    sb = get_supabase()
    res = sb.table("user_shelves").select("read_books, tbr_books").eq("user_id", user_id).execute()
    if not res.data:
        return {}, []
    row = res.data[0]
    id_to_idx = {str(bid): idx for idx, bid in enumerate(df["bookId"])}
    read_map = {
        id_to_idx[str(bid)]: int(stars)
        for bid, stars in (row.get("read_books") or {}).items()
        if str(bid) in id_to_idx
    }
    tbr_list = [
        id_to_idx[str(bid)]
        for bid in (row.get("tbr_books") or [])
        if str(bid) in id_to_idx
    ]
    return read_map, tbr_list

def save_user_shelves():
    user = ss.get("user")
    if not user:
        return
    sb = get_supabase()
    payload = {
        "user_id": user.id,
        "read_books": {str(df.at[i, "bookId"]): int(s) for i, s in ss.read.items()},
        "tbr_books": [str(df.at[i, "bookId"]) for i in ss.tbr],
    }
    sb.table("user_shelves").upsert(payload).execute()


def sticker_strip(section_index, per_section=5):
    """Scatter 5 larger, unique stickers organically across the edges of the page."""
    start = section_index * per_section
    idxs = ss.sticker_order[start : start + per_section]
    spots = [
        ("top: 12%; left: 2%;", -12, 155),
        ("top: 18%; right: 2%;", 10, 148),
        ("top: 52%; left: 1.5%;", 8, 162),
        ("top: 58%; right: 2%;", -9, 152),
        ("bottom: 4%; left: 8%;", -5, 140),
    ]
    imgs = []
    for i, idx in enumerate(idxs):
        pos, rot, size = spots[i % len(spots)]
        imgs.append(
            f'<img class="sticker-float" alt="" src="{stickers[idx]}" '
            f'style="{pos} height:{size}px; max-width:{size + 20}px; transform:rotate({rot}deg);">'
        )
    st.markdown(f'<div class="sticker-scatter">{"".join(imgs)}</div>', unsafe_allow_html=True)

def go(page):
    ss.page = page

def toggle_tbr(i):
    if i in ss.tbr:
        ss.tbr.remove(i)
    else:
        ss.tbr.append(i)
        ss.read.pop(i, None)
    save_user_shelves()

def toggle_read(i):
    if i in ss.read:
        del ss.read[i]
    else:
        ss.read[i] = 4  # adjustable on The Shelf
        if i in ss.tbr:
            ss.tbr.remove(i)
    save_user_shelves()

def label(i):
    return f"{text(df.at[i, 'title'])} by {authors(df.at[i, 'author'])}"


def landing():
    sticker_strip(0)  # 5 unique random stickers scattered around the page
    st.markdown(
        '<div class="hero"><div class="title">Prose &amp; Plum</div>'
        '<div class="tagline">Discover books by mood, aesthetic, and feeling — not just genre.</div>'
        '<div class="flourish">──── ❦ ────</div></div>',
        unsafe_allow_html=True,
    )
    top = df[df.coverImg.astype(str).str.startswith("http")].nlargest(40, "numRatings")
    top = top.drop_duplicates("author").head(5)
    covers = "".join(
        f'<img src="{esc(r.coverImg)}" alt="{esc(r.title)}" style="transform:rotate({a}deg) translateY({abs(a)}px)">'
        for a, r in zip([-16, -8, 0, 8, 16], top.itertuples())
    )
    st.markdown(f'<div class="fan">{covers}</div>', unsafe_allow_html=True)
    st.columns([1, 1, 1])[1].button(
        "Enter the Library →", type="primary", use_container_width=True, on_click=go, args=("library",)
    )
    moods = "rainy autumn academia ✦ bittersweet endings ✦ gothic coastal mystery ✦ slow-burn yearning ✦ cozy village magic ✦ haunted family secrets ✦ sunlit summer nostalgia ✦ "
    st.markdown(f'<div class="marquee"><div><span>{moods * 2}</span><span>{moods * 2}</span></div></div>', unsafe_allow_html=True)
    chapters = [
        ("Chapter I: Describe a Feeling", "Tell us the weather, the ache, the atmosphere. We find books that read that way."),
        ("Chapter II: Build Your Shelves", "Rate what you’ve read and save what tempts you to your walnut bookcase."),
        ("Chapter III: Pull Your Next Read", "Your ratings shape a curated shelf. Pull a spine and see what waits."),
    ]
    st.markdown(
        '<div class="chapters">' + "".join(f'<div class="chapter"><h3>{h}</h3><p>{p}</p></div>' for h, p in chapters) + "</div>",
        unsafe_allow_html=True,
    )


def sidebar():
    with st.sidebar:
        sb = get_supabase()
        if ss.get("user"):
            st.caption(f"Signed in as **{ss.user.email}**")
            if st.button("Sign Out", use_container_width=True):
                sb.auth.sign_out()
                ss.pop("user", None)
                ss.read, ss.tbr = {}, []
                st.rerun()
        else:
            with st.expander("Sign in to save your shelves"):
                mode = st.radio("Action", ["Log In", "Sign Up"], horizontal=True, label_visibility="collapsed")
                email = st.text_input("Email", key="auth_email")
                password = st.text_input("Password", type="password", key="auth_pw")
                if st.button(mode, use_container_width=True):
                    try:
                        if mode == "Sign Up":
                            res = sb.auth.sign_up({"email": email, "password": password})
                            st.success("Account created!")
                        else:
                            res = sb.auth.sign_in_with_password({"email": email, "password": password})
                        if res.user:
                            ss.user = res.user
                            ss.read, ss.tbr = load_user_shelves(res.user.id)
                            st.rerun()
                    except Exception as e:
                        st.error(f"Auth failed: {e}")
        st.markdown("---")
        st.markdown("### Refine your finds")
        min_rating = st.slider("Minimum rating", 0.0, 5.0, 3.5, 0.1)
        max_pages = st.slider("Max page count", 100, 1500, 1500, 50, help="1500 means no limit")
        era = st.selectbox("Era", ["Any era", "Before 1900", "1900–1979", "1980–1999", "2000–2009", "2010 onward"])
        must = st.multiselect("Must include genre", sorted({g for v in df.genres_str for g in genres(v)}))
        n = st.slider("Number of matches", 3, 20, 6)
    ok = df.rating.fillna(0) >= min_rating
    if max_pages < 1500:
        ok &= df.pages_num.fillna(0) <= max_pages
    spans = {
        "Before 1900": (-9999, 1899),
        "1900–1979": (1900, 1979),
        "1980–1999": (1980, 1999),
        "2000–2009": (2000, 2009),
        "2010 onward": (2010, 9999),
    }
    if era in spans:
        ok &= df.year.between(*spans[era])
    if must:
        ok &= df.genres_str.map(lambda v: set(must) <= set(genres(v)))
    return ok.to_numpy(), n


def rank(vector, ok, n, exclude=(), one_per_author=False):
    """Best matches, one per series and title, skipping anything related to `exclude`."""
    rows = [df.iloc[i] for i in exclude]
    seen_series = {series_key(r) for r in rows} - {""}
    seen_titles = {(text(r.title).lower(), author_key(r.author)) for r in rows}
    seen_authors = {author_key(r.author) for r in rows} if one_per_author else set()
    scores, out = emb @ vector, []
    for i in np.argsort(-scores):
        i = int(i)
        if not ok[i] or i in exclude:
            continue
        r = df.iloc[i]
        s, a = series_key(r), author_key(r.author)
        t = (text(r.title).lower(), a)
        if s in seen_series or t in seen_titles or a in seen_authors:
            continue
        out.append((i, float(scores[i])))
        seen_titles.add(t)
        if s:
            seen_series.add(s)
        if one_per_author:
            seen_authors.add(a)
        if len(out) == n:
            break
    return out


def card(i, score, ctx):
    r = df.iloc[i]
    url = text(r.coverImg)
    cover = f'<img class="cover" src="{esc(url)}" alt="">' if url.startswith("http") else f'<div class="cover">{esc(r.title)}</div>'
    meta = [
        f"★ {r.rating:.2f}" if pd.notna(r.rating) else "",
        f"{int(r.pages_num)} pages" if pd.notna(r.pages_num) else "",
        str(int(r.year)) if pd.notna(r.year) else "",
        f"{max(score, 0):.0%} similarity",
    ]
    tags = "".join(f'<span class="tag">{esc(g)}</span>' for g in genres(r.genres_str)[:4])
    short, cut = summary(r.description)
    more = f'<details><summary>Read full blurb</summary><div class="blurb">{esc(r.description)}</div></details>' if cut else ""
    st.markdown(
        f'<div class="book">{cover}<div><div class="bt">{esc(r.title)}</div><div class="by">{esc(authors(r.author))}</div>'
        f'<div class="meta">{" &nbsp; ".join(m for m in meta if m)}</div><div class="meta">{tags}</div>'
        f'<div class="blurb">{esc(short)}</div>{more}</div></div>',
        unsafe_allow_html=True,
    )
    a, b, _ = st.columns([1, 1, 2])
    a.button("✓ On TBR" if i in ss.tbr else "+ TBR Shelf", key=f"{ctx}t{i}", on_click=toggle_tbr, args=(i,), use_container_width=True)
    b.button("✓ Read" if i in ss.read else "+ Mark Read", key=f"{ctx}r{i}", on_click=toggle_read, args=(i,), use_container_width=True)

def results(found, ctx):
    if not found:
        st.info("No books match these filters. Lower the minimum rating or remove a genre.")
    for i, score in found:
        card(i, score, ctx)


def shelf(shelf_label, books_data, empty_message):
    """3D walnut bookshelf design with pull-out book viewer."""
    spines_html = []
    for i, b in enumerate(books_data):
        bg, fg = SPINE_PALETTE[i % len(SPINE_PALETTE)]
        height = 178 + (i * 13) % 28
        short_title = html.escape(b["title"][:28] + ("…" if len(b["title"]) > 28 else ""))
        badge = html.escape(b.get("badge", ""))
        b_json = html.escape(json.dumps(b), quote=True)
        spines_html.append(
            f"""
            <button class="spine" style="background:{bg};color:{fg};height:{height}px;"
                    data-book="{b_json}" onclick="openBook(this)" title="{html.escape(b['title'])}">
                <span class="spine-band"></span>
                <span class="spine-title">{short_title}</span>
                {f'<span class="spine-badge">{badge}</span>' if badge else ''}
                <span class="spine-band"></span>
            </button>
            """
        )

    shelf_body = (
        f'<div class="spines-row">{"".join(spines_html)}</div>'
        if books_data
        else f'<div class="empty-shelf">{html.escape(empty_message)}</div>'
    )

    component_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <link href="{FONTS}" rel="stylesheet">
    <style>
      * {{ box-sizing: border-box; }}
      body {{ margin: 0; padding: 4px 2px 10px 2px; background: transparent; font-family: 'Inter', sans-serif; color: #1F1418; }}
      .shelf-wrap {{ background: #FFFBF5; border: 1px solid #C8B297; border-radius: 12px; padding: 14px 12px 12px 12px; box-shadow: 0 6px 18px rgba(46,26,18,0.12); }}
      .shelf-heading {{ font-family: 'Cormorant Garamond', serif; font-size: 1.28rem; font-weight: 700; color: #3E1326; text-align: center; margin-bottom: 10px; }}
      .shelf-stage {{ min-height: 224px; display: flex; flex-direction: column; justify-content: flex-end; padding: 12px 10px 0 10px; background: linear-gradient(180deg, #EFE3D2 0%, #E3D2BC 100%); border-radius: 8px 8px 0 0; border: 1px solid #C8B297; border-bottom: none; overflow-x: auto; }}
      .spines-row {{ display: flex; align-items: flex-end; gap: 6px; min-height: 210px; padding: 0 6px; }}
      .spine {{ width: 38px; min-width: 38px; border: none; border-radius: 3px 3px 1px 1px; padding: 8px 3px; display: flex; flex-direction: column; justify-content: space-between; align-items: center; cursor: pointer; box-shadow: inset -4px 0 8px rgba(0,0,0,0.28), inset 3px 0 5px rgba(255,255,255,0.14), 2px 0 5px rgba(0,0,0,0.2); transition: transform 0.28s ease, box-shadow 0.28s ease; }}
      .spine:hover {{ transform: translateY(-14px) scale(1.05) rotate(-1.5deg); box-shadow: 0 12px 18px rgba(31,20,24,0.3); z-index: 5; }}
      .spine-band {{ width: 72%; height: 1px; background: rgba(245, 233, 214, 0.5); }}
      .spine-title {{ writing-mode: vertical-rl; transform: rotate(180deg); font-family: 'Cormorant Garamond', serif; font-size: 0.78rem; font-weight: 600; max-height: 132px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
      .spine-badge {{ font-size: 0.56rem; font-weight: 600; opacity: 0.92; }}
      .wood-plank {{ height: 16px; background: linear-gradient(180deg, #6E4736 0%, #4C2F23 55%, #2E1A12 100%); border-radius: 0 0 6px 6px; box-shadow: 0 8px 14px rgba(46, 26, 18, 0.3); }}
      .empty-shelf {{ text-align: center; font-family: 'Cormorant Garamond', serif; font-style: italic; font-size: 1rem; color: #6E5850; padding: 78px 14px; }}
      .hint {{ text-align: center; font-size: 0.72rem; color: #755E54; margin-top: 8px; }}
      .viewer {{ display: none; margin-top: 12px; background: #F5EADE; border: 1px solid #C8B297; border-radius: 10px; padding: 12px; }}
      .viewer.open {{ display: flex; gap: 12px; align-items: flex-start; }}
      .viewer img {{ width: 78px; height: 118px; object-fit: cover; border-radius: 5px; flex-shrink: 0; }}
      .v-title {{ font-family: 'Cormorant Garamond', serif; font-size: 1.12rem; font-weight: 700; color: #1F1418; line-height: 1.18; }}
      .v-meta {{ font-family: 'Cormorant Garamond', serif; font-style: italic; font-size: 0.88rem; color: #6B2D48; margin: 2px 0 5px 0; }}
      .v-blurb {{ font-size: 0.78rem; color: #3A2B31; line-height: 1.48; max-height: 130px; overflow-y: auto; }}
      .v-close {{ float: right; background: none; border: none; color: #6B2D48; font-size: 1.05rem; cursor: pointer; }}
    </style>
    </head>
    <body>
      <div class="shelf-wrap">
        <div class="shelf-heading">{html.escape(shelf_label)}</div>
        <div class="shelf-stage">{shelf_body}</div>
        <div class="wood-plank"></div>
        <div class="hint">Hover to slide · Click a spine to pull it off the shelf</div>
        <div id="viewer" class="viewer">
          <img id="v-img" src="" alt="Book cover" />
          <div style="flex:1;min-width:0;">
            <button class="v-close" onclick="closeBook()" title="Put back">&times;</button>
            <div id="v-title" class="v-title"></div>
            <div id="v-meta" class="v-meta"></div>
            <div id="v-blurb" class="v-blurb"></div>
          </div>
        </div>
      </div>
      <script>
        function openBook(el) {{
          const data = JSON.parse(el.getAttribute('data-book'));
          document.getElementById('v-img').src = data.cover || '';
          document.getElementById('v-title').textContent = data.title;
          document.getElementById('v-meta').textContent = data.meta;
          document.getElementById('v-blurb').textContent = data.blurb;
          document.getElementById('viewer').classList.add('open');
        }}
        function closeBook() {{ document.getElementById('viewer').classList.remove('open'); }}
      </script>
    </body>
    </html>
    """
    components.html(component_html, height=480 if books_data else 320, scrolling=False)


def taste_shelf(ok, n):
    weights = {5: 1.6, 4: 1.2, 3: 0.8, 2: 0.4, 1: 0.1}
    pairs = [(i, weights[s]) for i, s in ss.read.items()] + [(i, 0.7) for i in ss.tbr]
    if not pairs:
        return []
    v = sum(emb[i] * w for i, w in pairs)
    v = v / (np.linalg.norm(v) or 1)
    return rank(v, ok, n, [i for i, _ in pairs], one_per_author=True)


def the_shelf(ok, n):
    c1, c2, c3 = st.columns(3)
    with c1:
        read_items = []
        for i, r in ss.read.items():
            row = df.iloc[i]
            read_items.append({
                "title": text(row.title),
                "cover": text(row.coverImg),
                "meta": f"{authors(row.author)} · Your rating: {'★' * int(r)}",
                "blurb": summary(row.description)[0],
                "badge": f"{int(r)}★",
            })
        shelf("I. Already Read", read_items, "Add a book you’ve finished below.")
        pick = st.selectbox("Add a finished book", range(len(df)), index=None, format_func=label, key="add_read")
        stars = st.select_slider("Your stars", [1, 2, 3, 4, 5], 4, format_func=lambda s: "★" * s)
        if st.button("Add to Already Read", disabled=pick is None, use_container_width=True):
            ss.read[pick] = stars
            if pick in ss.tbr:
                ss.tbr.remove(pick)
            save_user_shelves()
            st.rerun()
        for i in list(ss.read):
            a, b = st.columns([3, 1])
            a.caption(f"{'★' * ss.read[i]}  {df.at[i, 'title']}")
            b.button("Remove", key=f"dr{i}", on_click=toggle_read, args=(i,))

    with c2:
        tbr_items = []
        for i in ss.tbr:
            row = df.iloc[i]
            pages_txt = f"{int(row.pages_num)} pp" if pd.notna(row.pages_num) else ""
            tbr_items.append({
                "title": text(row.title),
                "cover": text(row.coverImg),
                "meta": f"{authors(row.author)} · ★ {row.rating:.2f} {pages_txt}".strip(),
                "blurb": summary(row.description)[0],
                "badge": "TBR",
            })
        shelf("II. To Be Read", tbr_items, "Save books from search or add one below.")
        pick = st.selectbox("Add a book to read", range(len(df)), index=None, format_func=label, key="add_tbr")
        if st.button("Add to TBR", disabled=pick is None or pick in ss.tbr, use_container_width=True):
            toggle_tbr(pick)
            st.rerun()
        for i in list(ss.tbr):
            a, b = st.columns([3, 1])
            a.caption(text(df.at[i, "title"]))
            b.button("Remove", key=f"dt{i}", on_click=toggle_tbr, args=(i,))

    with c3:
        picks = taste_shelf(ok, n)
        rec_items = []
        for i, score in picks:
            row = df.iloc[i]
            pct = int(np.clip(score * 100, 1, 99))
            rec_items.append({
                "title": text(row.title),
                "cover": text(row.coverImg),
                "meta": f"{authors(row.author)} · {pct}% match · ★ {row.rating:.2f}",
                "blurb": summary(row.description)[0],
                "badge": f"{pct}%",
            })
        shelf("III. Curated For You", rec_items, "Add a read or TBR book and your picks appear here.")
        for i, _ in picks:
            a, b = st.columns([3, 1])
            a.caption(f"{df.at[i, 'title']} by {authors(df.at[i, 'author'])}")
            b.button("+ TBR", key=f"ct{i}", on_click=toggle_tbr, args=(i,))


def library():
    a, b = st.columns([5, 1], vertical_alignment="center")
    a.markdown('<div class="title mini">Prose &amp; Plum</div>', unsafe_allow_html=True)
    b.button("← Home", on_click=go, args=("home",), use_container_width=True)
    ok, n = sidebar()
    t1, t2, t3 = st.tabs(["Vibe Search", "If You Liked…", "The Shelf"])
    with t1:
        sticker_strip(1)
        moods = {
            "Rainy academia": "rainy autumn dark academia, old libraries and secrets",
            "Bittersweet": "a tender, bittersweet story with an aching ending",
            "Gothic coast": "gothic mystery in a windswept house by the sea",
            "Cozy magic": "cozy, warm, gentle magic in a small village",
            "Slow burn": "slow-burn romance full of yearning",
            "Summer haze": "nostalgic sunlit summer coming of age",
        }
        cols = st.columns(3)
        for k, (name, prompt) in enumerate(moods.items()):
            cols[k % 3].button(name, key=f"mood{k}", on_click=lambda p=prompt: ss.update(query=p), use_container_width=True)
        q = st.text_input("Describe the feeling you want", key="query", placeholder="A foggy town, an old letter, a quiet kind of hope")
        if q.strip():
            results(rank(load_model().encode(q, normalize_embeddings=True), ok, n), "v")
        else:
            st.caption("Choose a mood or describe your own to see matches.")
    with t2:
        sticker_strip(2)
        pick = st.selectbox("Choose a book you loved", range(len(df)), index=None, format_func=label, key="liked")
        if pick is not None:
            results(rank(emb[pick], ok, n, [pick]), "s")
    with t3:
        sticker_strip(3)
        the_shelf(ok, n)


landing() if ss.page == "home" else library()
