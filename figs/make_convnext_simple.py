import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch, FancyBboxPatch
for f in fm.findSystemFonts():
    if 'NotoSansCJK-Regular' in f: fm.fontManager.addfont(f)
plt.rcParams['font.family']='Noto Sans CJK JP'
G='#d0d0d0'; G2='#9a9a9a'; E='#777777'; T='#222222'
def arr(x1,y1,x2,y2,lw=2.2,ms=14): ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=ms,color='#666666',lw=lw,shrinkA=0,shrinkB=0))
def bar(x,yc,h,w=0.32,fc=G): ax.add_patch(Rectangle((x-w/2,yc-h/2),w,h,fc=fc,ec=E,lw=1))
def txt(x,y,t,fs=12,c=T,ha='center'): ax.text(x,y,t,fontsize=fs,color=c,ha=ha,va='center')
fig,ax=plt.subplots(figsize=(12,4.6),dpi=200); ax.set_xlim(0,24); ax.set_ylim(0,9.2); ax.axis('off')
yc=4.4
# stacked frames (16)
for k in range(4,-1,-1):
    ax.add_patch(Rectangle((0.2+k*0.18,yc-1.3+k*0.18),1.6,2.6,fc='#e8e8e8',ec=E,lw=1))
txt(1.0,yc,'프레임\n16장',11)
txt(1.3,yc-1.9,'2초 · 초당 8장',10,'#555555')
arr(2.65,yc,3.3,yc)
# ConvNeXt trapezoid split frozen / fine-tuned
x0,x1,x2=3.4,5.9,7.0; top,bot=2.3,0.7
def yat(x,h0,h1): return h0+(h1-h0)*(x-x0)/(x2-x0)
hl=lambda x: yat(x,top,bot)
ax.add_patch(Polygon([[x0,yc+top],[x1,yc+hl(x1)],[x1,yc-hl(x1)],[x0,yc-top]],fc=G,ec=E,lw=1))
ax.add_patch(Polygon([[x1,yc+hl(x1)],[x2,yc+bot],[x2,yc-bot],[x1,yc-hl(x1)]],fc=G2,ec=E,lw=1))
txt(5.2,9.05,'ConvNeXt',12.5); txt(5.2,8.35,'프레임마다 · 가중치 공유',9.5,'#555555')
txt(4.6,yc-2.85,'Frozen\n단계 1~3',10,'#555555'); txt(6.45,yc-2.85,'Fine-tuning\n단계 4',10,'#333333')
arr(7.1,yc,7.9,yc)
# feature sequence 640 x 16
for i in range(6):
    bar(8.3+i*0.36,yc,2.6,w=0.22)
txt(9.25,yc-1.9,'640 × 16',10)
txt(9.25,9.05,'특징',12.5)
arr(10.4,yc,11.1,yc)
# BiLSTM chain
lx=[11.6,12.6,13.6]
for x in lx:
    ax.add_patch(FancyBboxPatch((x-0.35,yc+0.15),0.7,0.8,boxstyle='round,pad=0,rounding_size=0.06',fc=G,ec=E,lw=1))
    ax.add_patch(FancyBboxPatch((x-0.35,yc-0.95),0.7,0.8,boxstyle='round,pad=0,rounding_size=0.06',fc=G2,ec=E,lw=1))
for a,b in [(lx[0],lx[1]),(lx[1],lx[2])]:
    arr(a+0.37,yc+0.55,b-0.37,yc+0.55,lw=1.4,ms=9); arr(b-0.37,yc-0.55,a+0.37,yc-0.55,lw=1.4,ms=9)
txt(12.6,9.05,'양방향 LSTM',12.5)
txt(12.6,yc+1.6,'→ 앞에서 뒤로',9.5,'#555555'); txt(12.6,yc-1.6,'← 뒤에서 앞으로',9.5,'#555555')
txt(12.6,yc-2.4,'64 × 2',10)
arr(14.05,yc,14.75,yc)
# average + FC
bar(15.1,yc,2.0); txt(15.1,yc-1.5,'평균\n128',10)
arr(15.35,yc,16.05,yc)
bar(16.4,yc,1.4); txt(16.4,yc-1.1,'4',10)
txt(16.4,yc+1.25,'클래스\n확률',10.5)
txt(15.75,9.05,'분류층',12.5)
arr(16.7,yc,17.6,yc)
txt(20.3,yc+0.35,'판단 · 후처리',13)
txt(20.3,yc-0.75,'확신도 기준 미만 → 정상\n→ 2초 이상(졸음 2.5초)만 위험',10,'#555555')
plt.savefig('fig6_convnext_simple.png',bbox_inches='tight',facecolor='white'); plt.close()
