#!/usr/bin/env python3
"""Rank scans of Han-Nom documents by how usable they are as glyph sources.

Only needs Pillow + numpy.  Usage:
    python3 rank_glyph_images.py IMAGE_DIR [--out OUT_DIR] [--top 40]

Per image (analysed at native resolution, caption strips ignored):
  stroke   median-ish stroke width in px (bigger = larger characters)
  sharp    edge steepness: gradient at ink edges relative to ink contrast
  contrast paper-vs-ink brightness difference
  ink      fraction of dark ink pixels (text-like images: ~1-12 %)
  blocky   JPEG block artefact level (lower is better)
Writes OUT_DIR/ranking.csv, OUT_DIR/top/ (copies) and OUT_DIR/contact_sheet.jpg.
"""
import argparse, csv, math, shutil, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

def analyse(path):
    try:
        im = Image.open(path).convert("L")
        w, h = im.size
        # drop 8% border (frames, scanner edges) and bottom caption bar
        im = im.crop((int(w*.04), int(h*.04), int(w*.96), int(h*.90)))
        a = np.asarray(im, dtype=np.float32)
        H, W = a.shape
        bg = np.asarray(im.filter(ImageFilter.BoxBlur(max(12, min(H, W)//25))), dtype=np.float32)
        diff = bg - a                       # >0 where darker than surroundings
        ink = diff > 40
        frac = float(ink.mean())
        if ink.sum() < 500:
            return dict(path=str(path), w=w, h=h, score=0.0, stroke=0, sharp=0, contrast=0, ink=frac, blocky=0)
        # stroke width ~ 2*area/perimeter
        edge = ink ^ (np.roll(ink, 1, 0) & np.roll(ink, -1, 0) & np.roll(ink, 1, 1) & np.roll(ink, -1, 1))
        stroke = 2.0 * ink.sum() / max(1, edge.sum())
        # edge steepness at ink boundaries
        gy, gx = np.gradient(a)
        g = np.hypot(gx, gy)
        contrast = float(np.percentile(diff[ink], 75))
        band = edge & (g > 8)
        sharp = float(np.percentile(g[band], 80) / max(contrast, 1)) if band.sum() > 200 else 0.0
        # JPEG 8x8 blockiness: column differences at block borders vs. elsewhere
        d = np.abs(np.diff(a, axis=1)).mean(0)
        k = np.arange(d.size) % 8 == 7
        blocky = float(d[k].mean() / (d[~k].mean() + 1e-3))
        # text-likeness: ink fraction should be a few percent; penalise noise / blank
        ink_ok = math.exp(-((math.log(max(frac, 1e-4) / 0.04)) ** 2) / 2.0)
        score = (math.log1p(stroke) * 1.0) * min(sharp, 1.2) * min(contrast / 120, 1.2) * ink_ok / max(blocky, 1.0)
        score *= min(1.0, (w * h) / 1.5e6) ** 0.5     # tiny images can't be good
        return dict(path=str(path), w=w, h=h, score=score, stroke=stroke, sharp=sharp,
                    contrast=contrast, ink=frac, blocky=blocky)
    except Exception as e:
        print("skip", path, e, file=sys.stderr)
        return None

def ahash(path):
    im = Image.open(path).convert("L").resize((16, 16), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32)
    return (a > a.mean()).flatten()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("ranking_out"))
    ap.add_argument("--top", type=int, default=40)
    args = ap.parse_args()
    files = sorted(p for p in args.image_dir.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"))
    print(f"{len(files)} images")
    with Pool() as pool:
        rows = [r for r in pool.map(analyse, files, chunksize=8) if r]
    # drop near-duplicates (same scan in several sizes): keep best-scoring
    rows.sort(key=lambda r: -r["score"])
    kept, hashes = [], []
    for r in rows:
        hh = ahash(r["path"])
        if any((hh != o).sum() <= 12 for o in hashes):
            continue
        hashes.append(hh); kept.append(r)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "ranking.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(kept[0].keys()))
        wr.writeheader()
        for r in kept:
            wr.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    top = kept[:args.top]
    (args.out / "top").mkdir(exist_ok=True)
    for i, r in enumerate(top, 1):
        shutil.copy(r["path"], args.out / "top" / f"{i:02d}_{Path(r['path']).name}")
    # contact sheet
    tw, th, cols = 360, 200, 5
    rowsn = math.ceil(len(top) / cols)
    sheet = Image.new("RGB", (cols * tw, rowsn * (th + 18)), "white")
    dr = ImageDraw.Draw(sheet)
    for i, r in enumerate(top):
        im = Image.open(r["path"]).convert("RGB"); im.thumbnail((tw - 4, th))
        x, y = (i % cols) * tw, (i // cols) * (th + 18)
        sheet.paste(im, (x + 2, y))
        dr.text((x + 2, y + th + 2), f"#{i+1} {r['w']}x{r['h']} s={r['score']:.2f} st={r['stroke']:.1f}", fill="black")
    sheet.save(args.out / "contact_sheet.jpg", quality=90)
    print(f"unique after dedupe: {len(kept)}; wrote {args.out}")
    for i, r in enumerate(top[:15], 1):
        print(f"{i:2d} {Path(r['path']).name:28s} {r['w']}x{r['h']} score={r['score']:.2f} stroke={r['stroke']:.1f} sharp={r['sharp']:.2f} contr={r['contrast']:.0f} ink={r['ink']:.3f} blk={r['blocky']:.2f}")

if __name__ == "__main__":
    main()
