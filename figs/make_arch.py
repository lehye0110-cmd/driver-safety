import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
for f in fm.findSystemFonts():
    if 'NotoSansCJK-Regular' in f or 'NotoSansCJK-Bold' in f: fm.fontManager.addfont(f)
plt.rcParams['font.family']='Noto Sans CJK JP'
TXT='#191919'; TXT2='#555555'
def box(ax,x,y,w,h,t,fc='white',ec='#333333',tc=TXT,lw=1.2,fs=9,bold=False):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0,rounding_size=0.08',fc=fc,ec=ec,lw=lw))
    ax.text(x,y,t,ha='center',va='center',fontsize=fs,color=tc,fontweight='bold' if bold else 'normal')
def arr(ax,x1,y1,x2,y2,c='#333333',lw=1.1):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=9,color=c,lw=lw,shrinkA=0,shrinkB=0))
def lab(ax,x,y,t,fs=7.5,c=TXT2,ha='left'): ax.text(x,y,t,fontsize=fs,color=c,ha=ha,va='center')

# ---------- Figure A: block + backbone ----------
fig,ax=plt.subplots(figsize=(8.6,5.4),dpi=220); ax.set_xlim(0,10); ax.set_ylim(0,7); ax.axis('off')
# (a) ConvNeXt V2 block
ax.text(1.55,6.75,'(a) ConvNeXt V2 블록 (단계 4)',ha='center',fontsize=10,fontweight='bold')
cx=1.55; ys=[5.75,4.95,4.15,3.35,2.55]; w=1.55; h=0.42
lab(ax,cx+0.05,6.35,'640-d')
arr(ax,cx,6.25,cx,ys[0]+h/2)
names=['d7×7, 640','1×1, 2560','GRN','1×1, 640']
blk=[(ys[0],'d7×7, 640'),(ys[1],'1×1, 2560'),(ys[2],'GRN'),(ys[3],'1×1, 640')]
labels_between=['LN','GELU','']
for i,(y,t) in enumerate(blk):
    box(ax,cx,y,w,h,t,fc='#dcebfb' if t=='GRN' else 'white',ec='#257de0' if t=='GRN' else '#333333')
    if i<3:
        arr(ax,cx,y-h/2,cx,blk[i+1][0]+h/2)
        if labels_between[i]: lab(ax,cx+0.08,(y-h/2+blk[i+1][0]+h/2)/2,labels_between[i])
# residual
yo=ys[4]-0.05
ax.add_patch(plt.Circle((cx,yo),0.13,fc='white',ec='#333333',lw=1.1)); ax.text(cx,yo,'+',ha='center',va='center',fontsize=10)
arr(ax,cx,blk[3][0]-h/2,cx,yo+0.13)
ax.plot([cx-1.0,cx-1.0],[6.1,yo],color='#333333',lw=1.1); ax.plot([cx-1.0,cx],[6.1,6.1],color='#333333',lw=1.1)
arr(ax,cx-1.0,yo,cx-0.13,yo)
arr(ax,cx,yo-0.13,cx,yo-0.55)
lab(ax,cx+1.0,4.15,'← V2에서 추가\n(채널 경쟁 정규화)',fs=7,c='#257de0')
ax.text(cx,1.55,'ResNet 블록 대비\n· 3×3 → 깊이별 7×7\n· BN → LayerNorm, ReLU → GELU\n· 가운데를 4배로 넓힘 (역병목)',ha='center',va='top',fontsize=7.5,color=TXT2)

# (b) backbone
ax.text(6.4,6.75,'(b) ConvNeXtV2-nano 전체 — 부분 미세조정',ha='center',fontsize=10,fontweight='bold')
bx=6.4; stages=[('입력 224×224×3','#ffffff','#999999',TXT,False,''),
 ('stem: 4×4 conv, 80','#f1f1f1','#bbbbbb',TXT,False,'4K'),
 ('단계 1: 블록 ×2, 80','#f1f1f1','#bbbbbb',TXT,False,'0.11M'),
 ('단계 2: 블록 ×2, 160','#f1f1f1','#bbbbbb',TXT,False,'0.48M'),
 ('단계 3: 블록 ×8, 320','#f1f1f1','#bbbbbb',TXT,False,'6.93M'),
 ('단계 4: 블록 ×2, 640','#257de0','#257de0','white',True,'7.46M'),
 ('전역 평균 풀링 + LN → 640-d','#ffffff','#999999',TXT,False,'')]
y=6.15
for i,(t,fc,ec,tc,b,p) in enumerate(stages):
    box(ax,bx,y,3.0,0.48,t,fc=fc,ec=ec,tc=tc,bold=b,fs=8.8)
    if p: lab(ax,bx+1.62,y,p,fs=7.5)
    if i<len(stages)-1: arr(ax,bx,y-0.24,bx,y-0.58)
    y-=0.82
ax.text(bx-1.65,6.15-0.82*3,'Frozen 백본\n(고정, ImageNet\n사전학습 그대로)',ha='right',va='center',fontsize=7.5,color=TXT2)
ax.plot([bx-1.58,bx-1.58],[6.15-0.82*1+0.24,6.15-0.82*4-0.24],color='#bbbbbb',lw=2)
ax.text(bx-1.65,6.15-0.82*5,'Fine-tuning\n(089+DMD로 학습)',ha='right',va='center',fontsize=7.5,color='#257de0',fontweight='bold')
plt.savefig('fig5_convnext.png',bbox_inches='tight',facecolor='white'); plt.close()

# ---------- Figure B: temporal model (LRCN style) ----------
fig,ax=plt.subplots(figsize=(8.0,5.2),dpi=220); ax.set_xlim(0,10); ax.set_ylim(0,7); ax.axis('off')
ax.text(5,6.75,'(c) 2초 창 행동 판단 — ConvNeXt + 양방향 LSTM',ha='center',fontsize=10.5,fontweight='bold')
xs=[1.6,3.6,6.4,8.4]; names=['프레임 1','프레임 2','프레임 15','프레임 16']
for x,n in zip(xs,names):
    box(ax,x,5.85,1.4,0.75,n+'\n(운전자 크롭)',fc='#eeeeee',ec='#aaaaaa',fs=8)
    arr(ax,x,5.47,x,5.0)
    box(ax,x,4.65,1.2,0.62,'ConvNeXt',fc='#1b64be',ec='#1b64be',tc='white',bold=True,fs=9)
    arr(ax,x,4.34,x,3.83); lab(ax,x+0.07,4.08,'640-d',fs=7)
    box(ax,x,3.55,1.2,0.5,'LSTM →',fc='#f47230',ec='#f47230',tc='white',bold=True,fs=8.5)
    box(ax,x,2.95,1.2,0.5,'← LSTM',fc='#c4531c',ec='#c4531c',tc='white',bold=True,fs=8.5)
    arr(ax,x,2.7,x,2.2)
ax.text(5.0,4.65,'· · ·',ha='center',va='center',fontsize=16); ax.text(5.0,3.25,'· · ·',ha='center',va='center',fontsize=16); ax.text(5.0,5.85,'· · ·',ha='center',va='center',fontsize=16)
for a,b in [(xs[0],xs[1]),(xs[2],xs[3])]:
    arr(ax,a+0.6,3.55,b-0.6,3.55,c='#f47230'); arr(ax,b-0.6,2.95,a+0.6,2.95,c='#c4531c')
arr(ax,xs[1]+0.6,3.55,4.55,3.55,c='#f47230'); arr(ax,5.45,3.55,xs[2]-0.6,3.55,c='#f47230')
arr(ax,xs[2]-0.6,2.95,5.45,2.95,c='#c4531c'); arr(ax,4.55,2.95,xs[1]+0.6,2.95,c='#c4531c')
lab(ax,0.2,4.65,'가중치\n공유',fs=7.5); lab(ax,0.2,3.25,'64×2',fs=7.5)
box(ax,5,1.95,7.4,0.48,'16시점 평균',fc='#00b894',ec='#00b894',tc='white',bold=True,fs=9)
arr(ax,5,1.7,5,1.25)
box(ax,5,1.0,2.6,0.45,'분류층 (128 → 4)',fc='white',ec='#333333',fs=8.8)
arr(ax,5,0.77,5,0.42)
ax.text(5,0.2,'통화 / 휴대폰조작 / 주의분산 / 졸음 확률   (가장 큰 확률이 기준 미만이면 "정상운전")',ha='center',fontsize=8.3,color=TXT)
plt.savefig('fig6_temporal.png',bbox_inches='tight',facecolor='white'); plt.close()
