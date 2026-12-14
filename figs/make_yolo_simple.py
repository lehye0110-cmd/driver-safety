import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch
for f in fm.findSystemFonts():
    if 'NotoSansCJK-Regular' in f: fm.fontManager.addfont(f)
plt.rcParams['font.family']='Noto Sans CJK JP'
G='#d0d0d0'; E='#777777'; T='#222222'
def arr(x1,y1,x2,y2): ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=14,color='#666666',lw=2.2,shrinkA=0,shrinkB=0))
def bar(x,yc,h,w=0.32): ax.add_patch(Rectangle((x-w/2,yc-h/2),w,h,fc=G,ec=E,lw=1))
def txt(x,y,t,fs=12,c=T,ha='center'): ax.text(x,y,t,fontsize=fs,color=c,ha=ha,va='center')
fig,ax=plt.subplots(figsize=(12,4.6),dpi=200); ax.set_xlim(0,24); ax.set_ylim(0,9.2); ax.axis('off')
yc=4.4
# input frame
ax.add_patch(Rectangle((0.2,yc-1.3),1.6,2.6,fc='#e8e8e8',ec=E,lw=1)); txt(1.0,yc,'프레임',11)
txt(1.0,yc-1.9,'초당 5장',10,'#555555')
# three detectors (trapezoids)
ys=[7.3,yc,1.5]; names=['자세\n(YOLO26n-pose)','얼굴\n(MediaPipe)','휴대폰\n(YOLO26n)']
for y in ys:
    arr(1.85,yc,3.0,y)
for y,n in zip(ys,names):
    ax.add_patch(Polygon([[3.1,y+1.05],[5.0,y+0.5],[5.0,y-0.5],[3.1,y-1.05]],fc=G,ec=E,lw=1))
    txt(6.9,y,n,10.5)
txt(4.05,9.05,'부분 탐지',12.5)
# feature boxes
feats=[('48',1.0),('10',0.55),('6',0.4)]
fx=9.0
for y,(n,h) in zip(ys,feats):
    arr(8.15,y,8.8,y)
    ax.add_patch(Rectangle((fx,y-h/2),1.6,h,fc=G,ec=E,lw=1)); txt(fx+0.8,y,n,10)
txt(fx+0.8,9.05,'특징',12.5)
# concat
cx=12.0
for y in ys: arr(10.7,y,cx-0.25,yc + (y-yc)*0.55)
bar(cx,yc,5.0,0.4); txt(cx,yc-3.0,'64',10.5)
# FC
arr(cx+0.3,yc,13.1,yc)
bar(13.5,yc,4.0); bar(14.4,yc,2.6)
txt(14.0,9.05,'전결합층 (MLP)',12.5)
txt(13.5,yc-2.4,'128',10); txt(14.4,yc-1.7,'64',10)
arr(14.7,yc,15.5,yc)
bar(15.9,yc,1.4); txt(15.9,yc-1.1,'4',10)
txt(15.9,yc+1.25,'클래스\n확률',10.5)
arr(16.25,yc,17.3,yc)
txt(19.9,yc+0.35,'시간 후처리',13)
txt(19.9,yc-0.75,'앞뒤 1초 평균 → 0.5 미만 보류\n→ 1초 이상만 위험',10,'#555555')
plt.savefig('fig7_yolo_simple.png',bbox_inches='tight',facecolor='white'); plt.close()
