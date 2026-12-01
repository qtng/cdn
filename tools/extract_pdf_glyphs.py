#!/usr/bin/env python3
"""Cut black-ink glyphs out of scanned manuscript pages (rows of characters with
red annotations and faint grid lines).  Pillow + numpy only.

    python3 extract_pdf_glyphs.py PAGES_DIR OUT_DIR --first-page 6 [--skip 6:7:3 ...]

PAGES_DIR holds p-000.jpg ... (from `pdfimages -f FIRST -j file.pdf p`); p-000 is --first-page.
Output: OUT_DIR/pNN_rRR_cCC.png (128x128, grayscale, black on white, uniform scale,
red/grid removed) and OUT_DIR/overview_pNN.jpg per page for checking.
--skip PAGE:ROW:COL (1-based, left to right) leaves out a known-bad glyph.
"""
import argparse, glob
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

def runs(m, ml=1):
    d = np.diff(np.pad(m.astype(np.int8), 1)); s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return [(a, b) for a, b in zip(s, e) if b - a >= ml]

def sm(v, k): return np.convolve(v, np.ones(k) / k, mode="same")

def merge(rs, gap):
    out = []
    for r in rs:
        if out and r[0] - out[-1][1] < gap: out[-1] = (out[-1][0], r[1])
        else: out.append(r)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pages"); ap.add_argument("out"); ap.add_argument("--first-page", type=int, default=6)
    ap.add_argument("--skip", nargs="*", default=[]); ap.add_argument("--window", type=int, default=140)
    a = ap.parse_args()
    skip = {tuple(int(x) for x in s.split(":")) for s in a.skip}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    total = 0
    for i, f in enumerate(sorted(glob.glob(str(Path(a.pages) / "p-*.jpg")))):
        page = a.first_page + i
        im = np.asarray(Image.open(f).convert("RGB"), np.float32)
        r, g, b = im[..., 0], im[..., 1], im[..., 2]
        gray = im.mean(-1)
        red = (r - (g + b) / 2) > 20
        red = np.asarray(Image.fromarray((red * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))) > 0
        soft = np.clip((190 - gray) / 110, 0, 1) * (~red)            # 0..1 ink, red removed
        ink = soft > 0.5
        H, W = ink.shape
        ink[:int(H * .02)] = 0; ink[:, :int(W * .03)] = 0; ink[:, int(W * .97):] = 0
        row = sm(ink.sum(1).astype(float), 9)
        bands = merge(runs(row > 0.12 * np.percentile(row, 95), 35), 25)
        tiles = []
        for ri, (y0, y1) in enumerate(bands, 1):
            sub = ink[y0:y1]; col = sm(sub.sum(0).astype(float), 5)
            cols = merge(runs(col > 1.5, 18), 22)
            for ci, (x0, x1) in enumerate(cols, 1):
                if (page, ri, ci) in skip: continue
                ys = np.where(sub[:, x0:x1].any(1))[0]
                if ys.size == 0 or (x1 - x0) < 25 or (ys[-1] - ys[0]) < 25: continue
                cy = y0 + (ys[0] + ys[-1]) // 2; cx = (x0 + x1) // 2; h = a.window // 2
                pad = np.pad(soft, h, constant_values=0)
                crop = pad[cy:cy + 2 * h, cx:cx + 2 * h]
                img = Image.fromarray((255 * (1 - crop)).astype(np.uint8)).resize((128, 128), Image.LANCZOS)
                img.save(out / f"p{page:02d}_r{ri:02d}_c{ci:02d}.png"); total += 1
                tiles.append((ri, ci, img))
        # overview with row/col labels
        n_c = max([c for _, c, _ in tiles] + [1]); n_r = max([r_ for r_, _, _ in tiles] + [1])
        sheet = Image.new("L", (n_c * 100, n_r * 100), 255); d = ImageDraw.Draw(sheet)
        for r_, c_, t in tiles:
            sheet.paste(t.resize((96, 96)), ((c_ - 1) * 100, (r_ - 1) * 100)); d.text(((c_ - 1) * 100 + 2, (r_ - 1) * 100 + 1), f"{r_}.{c_}", fill=0)
        sheet.save(out / f"overview_p{page:02d}.jpg", quality=90)
        print(f"page {page}: {len(bands)} rows, {len(tiles)} glyphs")
    print("total", total)

if __name__ == "__main__":
    main()
