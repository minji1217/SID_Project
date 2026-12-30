import re,copy
from pptx import Presentation
from pptx.util import Pt,Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE,MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR
from pptx.oxml.ns import qn
from lxml import etree
NV,TE,GR,LB,HD,PK,BK,WH,SB='2F4B6E','B5533A','7F7F7F','EAEFF9','E6ECF2','F6E1DA','1F2328','FFFFFF','8FAADC'
P=Presentation('src/resid.pptx')
SN=copy.deepcopy([s for s in P.slides[1].placeholders if s.placeholder_format.type==13 or '번호' in s.name][0]._element)
L1,L2=P.slides[0].slide_layout,P.slides[1].slide_layout
ids=P.slides._sldIdLst
for x in list(ids): P.part.drop_rel(x.get(qn('r:id'))); ids.remove(x)
AL={'l':PP_ALIGN.LEFT,'c':PP_ALIGN.CENTER,'r':PP_ALIGN.RIGHT}
def new(layout=None):
    s=P.slides.add_slide(layout or L2)
    for p in list(s.placeholders): p._element.getparent().remove(p._element)
    if layout is None: s.shapes._spTree.append(copy.deepcopy(SN))
    return s
# **굵게** , {r:빨강} {n:남색} {g:회색} , _{아래첨자} , ==형광==
TK=re.compile(r'(\*\*.+?\*\*|\{[rngs]:.+?\}(?!\})|_\{.+?\}|==.+?==)')
def runs(p,t,z,b,c,f,sub=0,hl=0):
    for q in TK.split(t):
        if not q: continue
        if q.startswith('**') and len(q)>4: runs(p,q[2:-2],z,True,c,f,sub,hl); continue
        if q[0]=='{' and q[2:3]==':' and q[-1]=='}': runs(p,q[3:-1],z,b,{'r':TE,'n':NV,'g':GR,'s':SB}[q[1]],f,sub,hl); continue
        if q.startswith('_{'): runs(p,q[2:-1],z,b,c,f,1,hl); continue
        if q.startswith('==') and len(q)>4: runs(p,q[2:-2],z,True,c,f,sub,1); continue
        r=p.add_run(); r.text=q; r.font.size=Pt(z); r.font.bold=b; r.font.color.rgb=RGBColor.from_string(c); r.font.name=f
        rp=r._r.get_or_add_rPr()
        if sub: rp.set('baseline','-25000')
        if hl:
            h=etree.SubElement(rp,qn('a:highlight')); etree.SubElement(h,qn('a:srgbClr')).set('val','FFF2A8')
            la=rp.find(qn('a:latin')); rp.remove(h); la.addprevious(h)
        la=rp.find(qn('a:latin')); e=etree.Element(qn('a:ea')); e.set('typeface',f); la.addnext(e)
def fill(tf,t,z,b,c,al,f,sp):
    L=t.split('\n')
    for i,l in enumerate(L):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph(); p.alignment=AL[al]; p.line_spacing=sp
        runs(p,l,z,b,c,f)
def T(s,x,y,w,t,z=16,b=False,c=BK,al='l',f='Noto Sans KR',h=None,sp=1.0,an='t'):
    n=t.count('\n')+1; o=s.shapes.add_textbox(Pt(x),Pt(y),Pt(w),Pt(h or n*z*1.5*sp)); tf=o.text_frame; tf.word_wrap=True
    tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0; tf.vertical_anchor={'t':MSO_ANCHOR.TOP,'m':MSO_ANCHOR.MIDDLE}[an]
    fill(tf,t,z,b,c,al,f,sp); return o
def B(s,x,y,w,h,t='',fl=LB,ln=None,z=14,b=False,c=BK,al='c',r=.12,sp=1.0,lw=1.25,dash=False,an='m',sh=None):
    o=s.shapes.add_shape(sh or (MSO_SHAPE.ROUNDED_RECTANGLE if r else MSO_SHAPE.RECTANGLE),Pt(x),Pt(y),Pt(w),Pt(h))
    if r and not sh: o.adjustments[0]=min(.5,r*min(60,w,h)/min(w,h) if min(w,h)>60 else r)
    if fl: o.fill.solid(); o.fill.fore_color.rgb=RGBColor.from_string(fl)
    else: o.fill.background()
    if ln: o.line.color.rgb=RGBColor.from_string(ln); o.line.width=Pt(lw); 
    else: o.line.fill.background()
    if dash: o.line.dash_style=4
    o.shadow.inherit=False
    tf=o.text_frame; tf.word_wrap=True; tf.margin_left=tf.margin_right=Pt(6); tf.margin_top=tf.margin_bottom=Pt(2)
    tf.vertical_anchor=MSO_ANCHOR.MIDDLE if an=='m' else MSO_ANCHOR.TOP
    if t: fill(tf,t,z,b,c,al,'Noto Sans KR',sp)
    return o
def A(s,x1,y1,x2,y2,c='8A94A0',w=1.5):
    o=s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Pt(x1),Pt(y1),Pt(x2),Pt(y2)); o.line.color.rgb=RGBColor.from_string(c); o.line.width=Pt(w)
    l=o.line._get_or_add_ln(); e=etree.SubElement(l,qn('a:tailEnd')); e.set('type','triangle'); return o
def BA(s,x,y,w=24,h=22,d='r'):
    return B(s,x,y,w,h,'',fl='A6A6A6',sh=MSO_SHAPE.RIGHT_ARROW if d=='r' else MSO_SHAPE.DOWN_ARROW)
def I(s,n,x,y,w,alt):
    o=s.shapes.add_picture(f'img_{n}.png',Pt(x),Pt(y),width=Pt(w)); o._element.nvPicPr.cNvPr.set('descr',alt); return o
def TB(s,x,y,W,rows,rh=22,z=12,hl=(),hc=(),al=None,head=1,rhs=None):
    R,Cn=len(rows),len(W); g=s.shapes.add_table(R,Cn,Pt(x),Pt(y),Pt(sum(W)),Pt(sum(rhs) if rhs else rh*R)); t=g.table
    tp=t._tbl.tblPr
    for k in list(tp.attrib): del tp.attrib[k]
    si=tp.find(qn('a:tableStyleId')); si.text='{2D5ABB26-0587-4C30-8999-92F81FD0307C}'
    if head: tp.set('firstRow','1')
    for i,w in enumerate(W): t.columns[i].width=Pt(w)
    for r in range(R):
        t.rows[r].height=Pt(rhs[r] if rhs else rh)
        for c in range(Cn):
            ce=t.cell(r,c); ce.margin_left=ce.margin_right=Pt(5); ce.margin_top=ce.margin_bottom=Pt(1); ce.vertical_anchor=MSO_ANCHOR.MIDDLE
            h=head and r==0; on=(r in hl) or (c in hc)
            fill(ce.text_frame,str(rows[r][c]),z,bool(h or on or (c==0 and r)),NV if h else (TE if on else BK),(al or 'l'+'c'*(Cn-1))[c],'Noto Sans KR',1.0)
            ce.fill.solid(); ce.fill.fore_color.rgb=RGBColor.from_string(HD if h else PK if on else WH)
            pr=ce._tc.get_or_add_tcPr(); ln=etree.Element(qn('a:lnB')); ln.set('w','6350'); f=etree.SubElement(ln,qn('a:solidFill')); etree.SubElement(f,qn('a:srgbClr')).set('val','D5DBE2'); pr.insert(0,ln)
    return g
def H(s,t,sub=None):
    T(s,17,15,700,t,24,f='Noto Sans KR Black')
    if sub: T(s,18,49,600,sub,12,c=SB,f='Noto Sans KR Medium')
def M(s,t,sub=None,g=None):
    T(s,17,13,300,'Proposed Method',12,c=SB,f='Noto Sans KR Black'); T(s,17,32,900,t,20,f='Noto Sans KR Black')
    if sub: T(s,32,64,900,sub,14,b=True)
    if g: T(s,32,85,900,g,12,c=GR)
def N(s,t): s.notes_slide.notes_text_frame.text=t.strip()
