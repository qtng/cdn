#!/usr/bin/env python3
"""Smooth binarised glyph PNGs and trace them to SVG.

    pip install potracer
    python3 smooth_glyphs.py GLYPH_DIR OUT_DIR [--blur 3] [--size 128]

For each c*.png: upscale 4x, gaussian blur, re-threshold (rounds off pixel
stairs), trace with potrace -> .svg, and write a smooth .png at --size.
"""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
import potrace

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--blur", type=float, default=3.0); ap.add_argument("--size", type=int, default=128)
    args = ap.parse_args()
    (args.out / "png").mkdir(parents=True, exist_ok=True); (args.out / "svg").mkdir(exist_ok=True)
    S = 4
    for p in sorted(args.src.glob("c*.png")):
        im = Image.open(p).convert("L")
        big = im.resize((im.width * S, im.height * S), Image.BICUBIC).filter(ImageFilter.GaussianBlur(args.blur * S / 4))
        bm = np.asarray(big) < 128                      # True = ink
        Image.fromarray(np.where(bm, 0, 255).astype(np.uint8)).resize((args.size, args.size), Image.LANCZOS).save(args.out / "png" / p.name)
        path = potrace.Bitmap(~bm).trace(turdsize=8, alphamax=1.0, opttolerance=0.4)
        h, w = bm.shape; parts = []
        for curve in path:
            s = curve.start_point; d = f"M{s.x:.1f},{s.y:.1f}"
            for seg in curve.segments:
                if seg.is_corner: d += f"L{seg.c.x:.1f},{seg.c.y:.1f}L{seg.end_point.x:.1f},{seg.end_point.y:.1f}"
                else: d += f"C{seg.c1.x:.1f},{seg.c1.y:.1f} {seg.c2.x:.1f},{seg.c2.y:.1f} {seg.end_point.x:.1f},{seg.end_point.y:.1f}"
            parts.append(d + "Z")
        (args.out / "svg" / (p.stem + ".svg")).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}"><path fill-rule="evenodd" d="{"".join(parts)}"/></svg>')
    # comparison sheet: original (top) vs smoothed (bottom) for first 24
    names = sorted(args.src.glob("c*.png"))[:24]
    sheet = Image.new("L", (len(names) * 96 // 2 * 2, 2 * 96), 255)
    sheet = Image.new("L", (12 * 96, 4 * 96), 255)
    for i, p in enumerate(names):
        a = Image.open(p).convert("L").resize((96, 96), Image.LANCZOS); b = Image.open(args.out / "png" / p.name).resize((96, 96), Image.LANCZOS)
        x, y = (i % 12) * 96, (i // 12) * 192
        sheet.paste(a, (x, y)); sheet.paste(b, (x, y + 96))
    sheet.save(args.out / "compare.jpg", quality=92)
    print(f"{len(names)} glyph(s) compared; all written to {args.out}")

if __name__ == "__main__":
    main()
