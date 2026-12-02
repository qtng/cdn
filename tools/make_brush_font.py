"""Replace pairs of two unmarked Can in pen.ttf by brush-style glyphs built from SVG halves (no compression).
Halves come from svgright22e/c01..c22 (right halves of FontDiffuser output); left halves = same shapes shifted by -500."""
import sys,pickle,re
from fontTools.ttLib import TTFont, newTable
from fontTools.ttLib.tables import otTables as ot
from fontTools.svgLib.path import parse_path
from fontTools.pens.recordingPen import RecordingPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.pens.reverseContourPen import ReverseContourPen
import numpy as np
SVGDIR=sys.argv[1]; WD='/home/user/fd_work/'; OUT=sys.argv[2]; GAP=float(sys.argv[3]) if len(sys.argv)>3 else None  # half-gap in em; None = old behaviour
mapj=pickle.load(open(WD+'mapj.pkl','rb')); tab=pickle.load(open(WD+'pairtab.pkl','rb'))
tt=TTFont(WD+'pen.ttf'); go=tt.getGlyphOrder()
SX,TX,SY,TY=0.114205,7.1477,0.114076,101.1154
def em(x,y): px,py=x/3,y/3; return ((px-TX)/SX,(TY-py)/SY)
# half shapes per base j: list of contours (RecordingPen values) in em coords, right-cell (x 500..1000)
def contours(rec):
    cs=[];cur=[]
    for op,a in rec:
        cur.append((op,a))
        if op in('closePath','endPath'): cs.append(cur);cur=[]
    return cs
def pts(c): return [p for op,a in c for p in a]
def area(P): 
    P=np.array(P);x,y=P[:,0],P[:,1];return 0.5*np.sum(x*np.roll(y,-1)-np.roll(x,-1)*y)
def inside(pt,P):
    x,y=pt;n=len(P);c=False
    for i in range(n):
        x1,y1=P[i];x2,y2=P[(i+1)%n]
        if (y1>y)!=(y2>y) and x<(x2-x1)*(y-y1)/(y2-y1)+x1: c=not c
    return c
halves={}
for k,j in mapj.items():
    d=re.search(r' d="([^"]+)"',open(f'{SVGDIR}/c{k:02d}.svg').read()).group(1)
    rec=RecordingPen(); parse_path(d,TransformPen(rec,(1,0,0,1,0,0)))
    cs=contours(rec.value)
    # transform to em
    out=[]
    for c in cs:
        out.append([(op,[em(*p) for p in a]) for op,a in c])
    # orientation by nesting depth: outer clockwise (negative area in y-up), holes ccw
    polys=[[p for p in pts(c)] for c in out]
    fixed=[]
    for i,c in enumerate(out):
        depth=sum(1 for m,P in enumerate(polys) if m!=i and inside(polys[i][0],P))
        want_cw = depth%2==0
        is_cw = area(polys[i])<0
        fixed.append((c, want_cw!=is_cw))
    halves[j]=fixed
def draw(pen,j,dx):
    for c,flip in halves[j]:
        rp=RecordingPen()
        for op,a in c: getattr(rp,op)(*a)
        if flip:
            rr=RecordingPen(); rp.replay(ReverseContourPen(rr)); rp=rr
        rp.replay(TransformPen(pen,(1,0,0,1,dx,0)))
def hx(j):
    P=np.array([p for c,_ in halves[j] for p in pts(c)]);return P[:,0].min(),P[:,0].max()
B=0xF0000; J=40266
newnames=[];glyf=tt['glyf'];hmtx=tt['hmtx'];vmtx=tt['vmtx']
vref=vmtx[go[38864]]
gs=tt.getGlyphSet()
for a in range(22):
    for b in range(22):
        name=f'qpair_{a}_{b}'
        pen=TTGlyphPen(None)
        cp=Cu2QuPen(pen,1.0,reverse_direction=False)
        if GAP is None: dxa,dxb=-500,0
        else:
            dxa=500-GAP-hx(a)[1]; dxb=500+GAP-hx(b)[0]   # inner edges 2*GAP apart, around x=500
            c=500-((hx(a)[0]+dxa)+(hx(b)[1]+dxb))/2; dxa+=c; dxb+=c   # centre the pair in the 1000 cell
        draw(cp,a,dxa); draw(cp,b,dxb)
        g=pen.glyph(); g.recalcBounds(glyf) if hasattr(g,'recalcBounds') else None
        glyf.glyphs[name]=g; newnames.append(name)
        hmtx.metrics[name]=(1000,int(g.xMin) if g.numberOfContours else 0)
        vmtx.metrics[name]=vref
tt.setGlyphOrder(go+newnames); glyf.glyphOrder=go+newnames
# GSUB: ligature (L, J, R) -> pair glyph, appended last in ccmp
keys={}
for a in range(22):
    for b in range(22):
        L,R=tab[7*a,7*b]; keys[(L,R)]=(a,b)
coll=[(k,(x//7,x%7,y//7,y%7)) for (x,y),k in [(kk,v) for kk,v in tab.items()] if k in keys and not(x%7==0 and y%7==0)]
print('collisions with non-unmarked pairs:',len(coll)); 
ls=ot.LigatureSubst(); ls.ligatures={}
for (L,R),(a,b) in keys.items():
    lig=ot.Ligature(); lig.LigGlyph=f'qpair_{a}_{b}'; lig.Component=[go[J],go[R]]
    ls.ligatures.setdefault(go[L],[]).append(lig)
lk=ot.Lookup(); lk.LookupType=4; lk.LookupFlag=0; lk.SubTable=[ls]; lk.SubTableCount=1
g=tt['GSUB'].table; g.LookupList.Lookup.append(lk); g.LookupList.LookupCount=len(g.LookupList.Lookup)
idx=len(g.LookupList.Lookup)-1
for f in g.FeatureList.FeatureRecord:
    if f.FeatureTag=='ccmp': f.Feature.LookupListIndex.append(idx); f.Feature.LookupCount=len(f.Feature.LookupListIndex)
tt.save(OUT); print('saved',OUT)
