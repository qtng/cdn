#!/usr/bin/env python3
"""Cut single characters out of a vertical-text scan (Pillow + numpy only).

    python3 extract_glyphs.py IMAGE OUT_DIR [--size 128]

Finds text columns (vertical projection), splits each into characters
(row projection, guided by the column width), removes red seals, and saves
each glyph as black-on-white SIZE x SIZE PNG plus overview.jpg for review.
Segmentation is heuristic: always check overview.jpg and delete bad cuts.
"""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

def smooth(v, k):
    return np.convolve(v, np.ones(k) / k, mode="same")

def runs(mask, min_len=1):
    d = np.diff(np.pad(mask.astype(np.int8), 1))
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return [(a, b) for a, b in zip(s, e) if b - a >= min_len]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--diff", type=float, default=40, help="min darkness vs. surroundings")
    ap.add_argument("--dark", type=float, default=120, help="max absolute gray value of ink")
    args = ap.parse_args()
    im = Image.open(args.image).convert("RGB")
    g = im.convert("L"); a = np.asarray(g, np.float32)
    rgb = np.asarray(im, np.float32)
    bg = np.asarray(g.filter(ImageFilter.BoxBlur(25)), np.float32)
    red = (rgb[..., 0] - rgb[..., 1:].mean(-1)) > 45
    ink = ((bg - a) > args.diff) & ~red & (a < args.dark)          # dark ink only
    H, W = ink.shape
    ink[:int(H*.04)] = 0; ink[int(H*.92):] = 0; ink[:, :int(W*.03)] = 0; ink[:, int(W*.97):] = 0

    col = smooth(ink.sum(0).astype(float), 9)
    cols = runs(col > 0.18 * np.percentile(col, 95), min_len=int(W * 0.012))
    if not cols: raise SystemExit("no text columns found")
    widths = np.array([b - a_ for a_, b in cols]); med = np.median(widths)
    cols = [c for c, w in zip(cols, widths) if 0.5 * med < w < 1.8 * med]
    args.out.mkdir(parents=True, exist_ok=True)
    n = 0; tiles = []
    for ci, (x0, x1) in enumerate(cols):
        sub = ink[:, x0:x1]
        row = smooth(sub.sum(1).astype(float), 7)
        pitch = (x1 - x0) * 1.05
        segs = runs(row > 0.12 * row.max(), min_len=int(pitch * 0.3))
        # merge row segments closer than 15% of pitch (split radicals), split overlong ones
        merged = []
        for s in segs:
            if merged and s[0] - merged[-1][1] < pitch * 0.15: merged[-1] = (merged[-1][0], s[1])
            else: merged.append(s)
        for y0, y1 in merged:
            if (y1 - y0) < pitch * 0.45 or (y1 - y0) > pitch * 1.5: continue   # skip fragments / blobs
            cut = sub[y0:y1]
            xs = np.where(cut.any(0))[0]
            if xs.size == 0: continue
            cx0, cx1 = xs[0], xs[-1] + 1
            glyph = cut[:, cx0:cx1]
            gh, gw = glyph.shape; side = int(max(gh, gw) * 1.15)
            canvas = np.zeros((side, side), np.uint8)
            oy, ox = (side - gh) // 2, (side - gw) // 2
            canvas[oy:oy+gh, ox:ox+gw] = glyph * 255
            img = Image.fromarray(255 - canvas).resize((args.size, args.size), Image.LANCZOS)
            n += 1
            img.save(args.out / f"c{ci:02d}_{n:04d}.png"); tiles.append(img.resize((96, 96)))
    cols_n = 16; rows_n = (len(tiles) + cols_n - 1) // cols_n
    sheet = Image.new("L", (cols_n * 96, rows_n * 96), 255)
    for i, t in enumerate(tiles): sheet.paste(t, ((i % cols_n) * 96, (i // cols_n) * 96))
    sheet.save(args.out / "overview.jpg", quality=92)
    print(f"{len(cols)} columns, {n} glyphs -> {args.out}")

if __name__ == "__main__":
    main()
