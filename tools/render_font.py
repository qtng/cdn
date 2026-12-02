import sys,uharfbuzz as hb
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from fontTools.ttLib import TTFont
from fontTools.pens.basePen import BasePen
from matplotlib.path import Path
class MatplotlibPen(BasePen):
    def __init__(self,gs):
        super().__init__(gs);self.v=[];self.c=[]
    def _moveTo(self,p): self.v.append(p);self.c.append(Path.MOVETO)
    def _lineTo(self,p): self.v.append(p);self.c.append(Path.LINETO)
    def _curveToOne(self,a,b,c): self.v+= [a,b,c];self.c+=[Path.CURVE4]*3
    def _qCurveToOne(self,a,b): self.v+=[a,b];self.c+=[Path.CURVE3]*2
    def _closePath(self): self.v.append(self.v[-1]);self.c.append(Path.CLOSEPOLY)
    @property
    def path(self): return Path(self.v or [(0,0)],self.c or [Path.MOVETO])
def render(fontpath,lines,out,cell=1100):
    tt=TTFont(fontpath);go=tt.getGlyphOrder();gs=tt.getGlyphSet()
    blob=hb.Blob.from_file_path(fontpath);font=hb.Font(hb.Face(blob))
    fig,ax=plt.subplots(figsize=(12,len(lines)*1.5),dpi=110)
    for r,cps in enumerate(lines):
        b=hb.Buffer();b.add_codepoints(cps);b.guess_segment_properties();hb.shape(font,b,{})
        x=0
        for i,p in zip(b.glyph_infos,b.glyph_positions):
            pen=MatplotlibPen(gs)
            from fontTools.pens.transformPen import TransformPen
            gs[go[i.codepoint]].draw(TransformPen(pen,(1,0,0,1,x+p.x_offset,-r*1500+p.y_offset)))
            ax.add_patch(PathPatch(pen.path,fc='black',ec='none'));x+=p.x_advance
    ax.set_xlim(-50,max(len(l) for l in lines)*0+ 6*1000);ax.set_ylim(-len(lines)*1500+700,1100);ax.set_aspect('equal');ax.axis('off');fig.savefig(out,bbox_inches='tight');return out
