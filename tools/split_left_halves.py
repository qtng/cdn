#!/usr/bin/env python3
"""Keep only the left half of two-part glyph images (Pillow + numpy only).

    python3 split_left_halves.py SRC_DIR OUT_DIR [--right]

For every PNG in SRC_DIR the empty pixel column closest to the middle of the ink
bounding box is taken as the dividing line.  Everything right of it is erased (or,
with --right, everything left of it).  The glyph keeps its position in the frame,
so halves stay aligned.  Output: OUT_DIR/cNN.png (black on white) - feed that to
smooth_glyphs.py to get SVG.
"""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

def runs(m):
    d = np.diff(np.pad(m.astype(np.int8), 1)); s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return list(zip(s, e))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("src", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--right", action="store_true", help="keep the right half instead"); a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for p in sorted(a.src.glob("*.png")):
        g = np.asarray(Image.open(p).convert("L"), np.float32); ink = g < 128
        xs = np.where(ink.any(0))[0]
        if xs.size == 0: continue
        x0, x1 = int(xs.min()), int(xs.max()) + 1; mid = (x0 + x1) / 2
        empty = ~ink.any(0); empty[:x0 + 4] = False; empty[x1 - 4:] = False
        gaps = runs(empty)
        if not gaps: print("no gap in", p.name, "- using middle"); cut = int(mid)
        else:
            s, e = min(gaps, key=lambda r: abs((r[0] + r[1]) / 2 - mid)); cut = (s + e) // 2
        out = g.copy()
        if a.right: out[:, :cut] = 255
        else: out[:, cut:] = 255
        Image.fromarray(out.astype(np.uint8)).save(a.out / p.name)
        print(p.name, "cut at", cut)

if __name__ == "__main__":
    main()
