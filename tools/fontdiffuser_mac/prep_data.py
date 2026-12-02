"""Render training pairs on the Mac (content = Jigmo, target = TW-Kai, FontDiffuser's ttf2im at 128 px) + test contents."""
import os, sys, multiprocessing as mp
os.environ['SDL_VIDEODRIVER'] = 'dummy'; os.environ['SDL_AUDIODRIVER'] = 'dummy'
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H + '/FontDiffuser')
from fontTools.ttLib import TTFont
JIG = [H + f'/fonts/{f}' for f in ('Jigmo.ttf', 'Jigmo2.ttf', 'Jigmo3.ttf')]
KAI = [H + f'/fonts/{f}' for f in ('TW-Kai.ttf', 'TW-Kai-Ext-B.ttf', 'TW-Kai-Ext-G.ttf')]
OUT = H + '/data'
def cjk(c): return 0x3400 <= c <= 0x4DBF or 0x4E00 <= c <= 0x9FFF or 0x20000 <= c <= 0x323AF
def cmaps(fs): return [(f, {c for c in TTFont(f, lazy=True).getBestCmap() if cjk(c)}) for f in fs]
_f = {}
def render(path, cp, dst):
    from utils import load_ttf, ttf2im
    if path not in _f: _f[path] = load_ttf(path)
    im = ttf2im(font=_f[path], char=chr(cp))
    if im is None: return False
    im.convert('L').save(dst); return True
def work(job):
    cp, jf, kf = job
    n = f'{cp:05X}.png'
    if os.path.exists(f'{OUT}/target/{n}'): return cp
    ok = render(jf, cp, f'{OUT}/content/{n}') and render(kf, cp, f'{OUT}/target/{n}')
    return cp if ok else None
if __name__ == '__main__':
    for d in ('content', 'target', 'test_content'): os.makedirs(f'{OUT}/{d}', exist_ok=True)
    J = cmaps(JIG); K = cmaps(KAI)
    jobs = [(c, next(g for g, t in J if c in t), f) for f, s in K for c in sorted(s) if any(c in t for g, t in J)]
    print('pairs', len(jobs), flush=True)
    with mp.Pool(max(1, os.cpu_count() - 2)) as p:
        done = sorted(c for c in p.imap_unordered(work, jobs, chunksize=200) if c)
    open(f'{OUT}/all.txt', 'w').write('\n'.join(f'{c:05X}' for c in done))
    for cp in open(H + '/test.txt').read().split():
        c = int(cp, 16); render(next(g for g, t in J if c in t), c, f'{OUT}/test_content/{cp}.png')
    print('rendered', len(done), 'pairs,', len(os.listdir(f'{OUT}/test_content')), 'test contents')
