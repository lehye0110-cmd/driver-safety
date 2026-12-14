import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch
import pandas as pd, numpy as np
from sklearn.metrics import roc_curve, roc_auc_score
for f in fm.findSystemFonts():
    if 'NotoSansCJK-Regular' in f: fm.fontManager.addfont(f)
plt.rcParams['font.family']='Noto Sans CJK JP'
plt.rcParams['axes.unicode_minus']=False
BLUE,ORANGE,GRAY,TXT,TXT2='#257de0','#f47230','#b0b0b0','#191919','#666666'
def style(ax):
    for s in ['top','right']: ax.spines[s].set_visible(False)
    for s in ['left','bottom']: ax.spines[s].set_color('#cccccc')
    ax.tick_params(colors=TXT2,labelsize=10); ax.grid(axis='y',color='#eeeeee',lw=0.8); ax.set_axisbelow(True)

# Fig 1: architecture / which weights are trained
fig,ax=plt.subplots(figsize=(10,3.2),dpi=200); ax.set_xlim(0,100); ax.set_ylim(0,32); ax.axis('off')
boxes=[('stem',4,0.004,False),('단계 1\n블록 2',14,0.11,False),('단계 2\n블록 2',26,0.48,False),('단계 3\n블록 8',38,6.93,False),('단계 4\n블록 2',52,7.46,True)]
x=2
ax.text(2,29,'입력: 운전자 크롭 224×224 (초당 8장)',fontsize=10,color=TXT2)
for name,_,p,tr in boxes:
    w=10 if name!='단계 3\n블록 8' else 12
    fc='#dcebfb' if tr else '#f1f1f1'; ec=BLUE if tr else '#bbbbbb'
    ax.add_patch(FancyBboxPatch((x,10),w,13,boxstyle='round,pad=0.3,rounding_size=1.2',fc=fc,ec=ec,lw=2 if tr else 1))
    ax.text(x+w/2,18.5,name,ha='center',va='center',fontsize=10,color=TXT,fontweight='bold' if tr else 'normal')
    ax.text(x+w/2,12.3,f'{p:.2f}M' if p>=0.1 else f'{p*1000:.0f}K',ha='center',fontsize=9,color=TXT2)
    x+=w+2.2
ax.annotate('',xy=(x-1,16.5),xytext=(x-2.2,16.5))
ax.text(x+0.5,18.5,'640차원\n× 16프레임',fontsize=9.5,va='center',color=TXT)
ax.add_patch(FancyBboxPatch((x+10,10),13,13,boxstyle='round,pad=0.3,rounding_size=1.2',fc='#fde3d6',ec=ORANGE,lw=2))
ax.text(x+16.5,18.5,'양방향\nLSTM',ha='center',va='center',fontsize=10,fontweight='bold',color=TXT)
ax.text(x+16.5,12.3,'0.36M',ha='center',fontsize=9,color=TXT2)
ax.text(x+25.5,16.5,'→ 4종\n확률',fontsize=9.5,va='center',color=TXT)
ax.add_patch(FancyBboxPatch((2,1.5),3,3,boxstyle='round,pad=0.1',fc='#f1f1f1',ec='#bbbbbb'))
ax.text(6,3,'Frozen 백본 (고정, ImageNet 사전학습) 7.52M',fontsize=9,va='center',color=TXT2)
ax.add_patch(FancyBboxPatch((40,1.5),3,3,boxstyle='round,pad=0.1',fc='#dcebfb',ec=BLUE,lw=2))
ax.text(44,3,'Fine-tuning (089+DMD) 7.46M (약 50%)',fontsize=9,va='center',color=TXT2)
ax.add_patch(FancyBboxPatch((79,1.5),3,3,boxstyle='round,pad=0.1',fc='#fde3d6',ec=ORANGE,lw=2))
ax.text(83,3,'학습 (기존과 같음)',fontsize=9,va='center',color=TXT2)
plt.savefig('fig1_arch.png',bbox_inches='tight',facecolor='white'); plt.close()

# Fig 2: ROC fold 1
b='/mnt/user-data/uploads/PythonProject1/convnext_lstm/'
o=pd.read_csv(b+'dmd_windows_oe.csv',encoding='utf-8-sig')
n=pd.concat([pd.read_csv(b+f'dmd_windows_oe_st{k}.csv',encoding='utf-8-sig') for k in range(1,5)])
fig,ax=plt.subplots(figsize=(4.6,4.2),dpi=200); style(ax); ax.grid(axis='x',color='#eeeeee',lw=0.8)
for d,c,lab in [(o,ORANGE,'Frozen 백본'),(n,BLUE,'마지막 단계 fine-tuning')]:
    y=d.label==4; fpr,tpr,_=roc_curve(y,d.p_drowsy); a=roc_auc_score(y,d.p_drowsy)
    ax.plot(fpr,tpr,color=c,lw=2,label=f'{lab} (AUC {a:.2f})')
    fa=((d.p_drowsy>=0.75)&~y).sum()/(~y).sum(); tp=((d.p_drowsy>=0.75)&y).sum()/y.sum()
    ax.scatter([fa],[tp],s=60,color=c,edgecolor='white',lw=2,zorder=5)
ax.plot([0,1],[0,1],ls='--',color='#cccccc',lw=1)
ax.set_xlabel('정상을 졸음으로 잘못 본 비율 (오경보)',color=TXT2,fontsize=10)
ax.set_ylabel('졸음을 잡은 비율 (탐지)',color=TXT2,fontsize=10)
ax.legend(frameon=False,fontsize=9,loc='lower right')
ax.set_title('DMD 졸음 ROC (처음 보는 운전자 11명, 4묶음)\n점 = 앱 기준 0.75',fontsize=10.5,color=TXT,loc='left')
plt.savefig('fig2_roc.png',bbox_inches='tight',facecolor='white'); plt.close()

# Fig 3: per-driver mean drowsy score in normal windows
drv=sorted(o.driver.unique())
on=o[o.label==0].groupby('driver').p_drowsy.mean().reindex(drv)
nn_=n[n.label==0].groupby('driver').p_drowsy.mean().reindex(drv)
fig,ax=plt.subplots(figsize=(9.2,4.2),dpi=200); style(ax)
xs=np.arange(len(drv)); w=0.36
b1=ax.bar(xs-w/2-0.01,on,w,color=ORANGE,label='Frozen 백본')
b2=ax.bar(xs+w/2+0.01,nn_,w,color=BLUE,label='마지막 단계 fine-tuning')
for bars in (b1,b2):
    for r in bars: ax.text(r.get_x()+r.get_width()/2,r.get_height()+0.02,f'{r.get_height():.2f}',ha='center',fontsize=7.5,color=TXT)
ax.axhline(0.75,ls='--',color='#999999',lw=1); ax.text(len(drv)-0.45,0.765,'기준 0.75',fontsize=8.5,color=TXT2,ha='right')
ax.set_xticks(xs); ax.set_xticklabels(drv); ax.set_ylim(0,1.1)
ax.set_ylabel('깨어 있을 때 평균 졸음 점수',color=TXT2,fontsize=10)
ax.legend(frameon=False,fontsize=9,loc='upper right')
ax.set_title('정상(깨어 있는) 구간의 평균 졸음 점수 — 처음 보는 운전자 11명',fontsize=10.5,color=TXT,loc='left')
plt.savefig('fig3_driver.png',bbox_inches='tight',facecolor='white'); plt.close()

# Fig 4: per-class F1 (photo-level, 4-fold mean)
cls=['통화','휴대폰조작','주의분산','졸음']; a=[0.33,0.24,0.44,0.60]; c=[0.41,0.47,0.49,0.70]
fig,ax=plt.subplots(figsize=(4.6,4.2),dpi=200); style(ax); xs=np.arange(4)
b1=ax.bar(xs-w/2-0.01,a,w,color=ORANGE,label='Frozen 백본'); b2=ax.bar(xs+w/2+0.01,c,w,color=BLUE,label='마지막 단계 fine-tuning')
for bars in (b1,b2):
    for r in bars: ax.text(r.get_x()+r.get_width()/2,r.get_height()+0.015,f'{r.get_height():.2f}',ha='center',fontsize=9,color=TXT)
ax.set_xticks(xs); ax.set_xticklabels(cls); ax.set_ylim(0,0.85); ax.set_ylabel('F1 (사진 단위, 4묶음 평균)',color=TXT2,fontsize=10)
ax.legend(frameon=False,fontsize=9,loc='upper left'); ax.set_title('089 클래스별 F1',fontsize=10.5,color=TXT,loc='left')
plt.savefig('fig4_class.png',bbox_inches='tight',facecolor='white'); plt.close()
