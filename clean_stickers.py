from pathlib import Path
from PIL import Image, ImageDraw

folder = Path("stickers")

for p in folder.iterdir():
    if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
        continue
    img = Image.open(p).convert("RGBA")
    w, h = img.size

    # Sample the top-left corner pixel to detect if background is black or white
    corner = img.getpixel((0, 0))
    if corner[3] == 0:
        # Already transparent, just ensure it's saved as PNG
        out = p.with_suffix(".png")
        img.save(out, "PNG")
        continue

    # Flood-fill from all 4 corners with transparency
    for seed in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
        ImageDraw.floodfill(img, seed, (0, 0, 0, 0), thresh=35)

    out = p.with_suffix(".png")
    img.save(out, "PNG")
    if p.suffix.lower() != ".png":
        p.unlink()  # delete the old .jpg so Streamlit doesn't load duplicates

print("Done! All stickers converted to transparent PNGs.")
