import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
for f in fm.findSystemFonts():
    if 'NotoSansCJK-Regular' in f or 'NotoSansCJK-Bold' in f: fm.fontManager.addfont(f)
plt.rcParams['font.family']='Noto Sans CJK JP'
TXT='#191919'; TXT2='#555555'
def box(ax,x,y,w,h,t,fc='white',ec='#333333',tc=TXT,lw=1.2,fs=9,bold=False):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0,rounding_size=0.08',fc=fc,ec=ec,lw=lw))
    ax.text(x,y,t,ha='center',va='center',fontsize=fs,color=tc,fontweight='bold' if bold else 'normal')
def arr(ax,x1,y1,x2,y2,c='#333333',lw=1.1,ls='-'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=9,color=c,lw=lw,shrinkA=0,shrinkB=0,linestyle=ls))
def lab(ax,x,y,t,fs=7.5,c=TXT2,ha='center'): ax.text(x,y,t,fontsize=fs,color=c,ha=ha,va='center')

P,FA,PH='#6a4ce2','#00a888','#d28e05'
fig,ax=plt.subplots(figsize=(11,5.6),dpi=220); ax.set_xlim(0,23.5); ax.set_ylim(0,11); ax.axis('off')
ax.text(11.7,10.6,'YOLO 부분 탐지 + MLP — 사진 1장 판단 후 시간 후처리',ha='center',fontsize=11.5,fontweight='bold')
# input
box(ax,1.6,6.2,2.4,1.6,'입력 프레임\n(초당 5장)\n화면 전체',fc='#eeeeee',ec='#aaaaaa',fs=8.5)
# branches
ys={'pose':8.6,'face':6.2,'phone':3.8}
box(ax,5.4,ys['pose'],2.6,1.0,'YOLO26n-pose',fc=P,ec=P,tc='white',bold=True)
lab(ax,5.4,ys['pose']+0.8,'관절 11개 (코·눈·귀·어깨·팔꿈치·손목)',fs=7)
box(ax,5.4,ys['face'],2.6,1.0,'MediaPipe\n(얼굴, CPU)',fc=FA,ec=FA,tc='white',bold=True,fs=8.5)
lab(ax,5.4,ys['face']-0.8,'관절로 얼굴 위치 → 256×256 확대',fs=7)
box(ax,5.4,ys['phone'],2.6,1.0,'YOLO26n\n(휴대폰 탐지)',fc=PH,ec=PH,tc='white',bold=True,fs=8.5)
lab(ax,5.4,ys['phone']-0.8,'COCO + AI-Hub 의사 라벨로 학습',fs=7)
for k in ys:
    arr(ax,2.8,6.2,4.1,ys[k])
arr(ax,6.45,ys['pose']-0.5,6.45,ys['face']+0.5,c=P,ls='--')
# features
fx=10.1
box(ax,fx,ys['pose'],4.0,1.25,'자세 특징 48\n관절 x·y·확신도 33\n+ 거리·각도 14 + 미검출 1',fs=7.2,ec=P)
box(ax,fx,ys['face'],4.0,1.25,'얼굴 특징 10\n눈 감김·입 벌림·깜빡임\n고개 방향·미검출',fs=7.2,ec=FA)
box(ax,fx,ys['phone'],4.0,1.25,'휴대폰 특징 6\n확신도·위치(x, y)\n귀/코까지 거리·없음',fs=7.2,ec=PH)
for k in ys: arr(ax,6.7,ys[k],8.1,ys[k])
# concat vector
cx=13.0
ax.add_patch(FancyBboxPatch((cx-0.25,3.2),0.5,6.0,boxstyle='round,pad=0,rounding_size=0.08',fc='#f1f1f1',ec='#777777'))
for (a,b,c) in [(9.2,6.0+0.2,P),(6.0,4.6,FA),(4.6,3.2,PH)]:
    pass
ax.add_patch(plt.Rectangle((cx-0.25,5.0),0.5,4.2,fc='#e4ddfb',ec='none'))
ax.add_patch(plt.Rectangle((cx-0.25,3.95),0.5,1.05,fc='#d2f1ea',ec='none'))
ax.add_patch(plt.Rectangle((cx-0.25,3.2),0.5,0.75,fc='#fbe9c4',ec='none'))
ax.add_patch(FancyBboxPatch((cx-0.25,3.2),0.5,6.0,boxstyle='round,pad=0,rounding_size=0.08',fc='none',ec='#777777'))
lab(ax,cx,2.75,'특징 64개\n(정규화)',fs=7.5)
for k in ys: arr(ax,12.1,ys[k],cx-0.27,ys[k] if k!='phone' else 3.6)
# MLP bars
mx=[14.3,15.3,16.3]; hs=[4.8,2.6,1.2]; names=['128','64','4']
for x,h,n in zip(mx,hs,names):
    ax.add_patch(plt.Rectangle((x-0.18,6.2-h/2),0.36,h,fc='#cfd6de',ec='#555555',lw=1))
    lab(ax,x,6.2-h/2-0.3,n,fs=7.5)
arr(ax,cx+0.27,6.2,mx[0]-0.2,6.2)
arr(ax,mx[0]+0.2,6.2,mx[1]-0.2,6.2); arr(ax,mx[1]+0.2,6.2,mx[2]-0.2,6.2)
lab(ax,15.3,9.15,'MLP (전결합층)\nReLU · 드롭아웃 30%',fs=8,c=TXT)
lab(ax,16.3,4.95,'softmax',fs=7)
# classes
box(ax,18.6,6.2,2.2,2.0,'정상\n휴대폰 사용\n물건 찾기\n졸음',fc='white',ec='#333333',fs=8.5)
lab(ax,18.6,7.5,'4클래스 확률 (프레임마다)',fs=7.2)
arr(ax,16.5,6.2,17.5,6.2)
# temporal post-processing
tx=18.6
arr(ax,tx,5.2,tx,3.4)
box(ax,tx,2.95,5.0,0.8,'① 앞뒤 1초 확률 평균',fc='#f3f6f9',ec='#888888',fs=8.3)
arr(ax,tx,2.55,tx,2.25)
box(ax,tx,1.85,5.0,0.8,'② 최고 확률 0.5 미만 → 보류',fc='#f3f6f9',ec='#888888',fs=8.3)
arr(ax,tx,1.45,tx,1.15)
box(ax,tx,0.75,5.0,0.8,'③ 1초 이상 구간만 위험 → 점수',fc='#f3f6f9',ec='#888888',fs=8.3)
lab(ax,tx+2.7,1.85,'시간\n후처리\n(규칙)',fs=7.5,c=TXT,ha='left')
lab(ax,5.4,1.7,'자세·얼굴은 사전학습 그대로 (추가 학습 없음)\n학습한 것: 휴대폰 탐지기, MLP',fs=7.5)
plt.savefig('fig7_yolo.png',bbox_inches='tight',facecolor='white'); plt.close()
