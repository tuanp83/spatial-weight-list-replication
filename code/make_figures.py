# Figures 1-3 of the paper. English labels by default (LANG_FIG=vi for Vietnamese labels).
# Reads results/fig1.npz (table1_fig1_gaussian.py), results/fig2_power.npz (fig2_power.py) and results/table4.txt (table4_vietnam.py); writes results/figures/.
import os, ast, re, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import matplotlib.ticker
HERE=os.path.dirname(os.path.abspath(__file__))+'/'; RES=HERE+'../results/'; FIG=RES+'figures/'; os.makedirs(FIG,exist_ok=True)
EN=os.environ.get('LANG_FIG','en')=='en'; T=lambda vi,en: en if EN else vi
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'mathtext.fontset':'dejavuserif'})
B,O,K,Gn='#1f5fa8','#c8541b','#444444','#2a7f4f'
L=dict(env=T('khoảng bao','envelope'),tk=T('kiểm định rồi giữ','test and keep'),all=T('chứa mọi ứng viên','all candidates'),cal=T('trung bình hiệu chuẩn','calibrated averaging'),
       best=T('ma trận khớp nhất','best fit'),known=T('biết $W$','known $W$'),xh=T('Độ lớn lan tỏa (số sai số chuẩn)','Spillover, in standard errors'))
# ---- Figure 1
z=np.load(RES+'fig1.npz'); f,a=plt.subplots(1,2,figsize=(6.3,2.7),sharey=True)
for k,(key,t) in enumerate((('3_0.3',T('Tương quan 0,3','Correlation 0.3')),('3_0.7',T('Tương quan 0,7','Correlation 0.7')))):
    o=z[key]; h=o[:,0]
    for c,ls,col,lab in((7,':',K,L['env']),(4,'-.',K,L['tk']),(5,'--',O,L['all']),(1,'-',B,L['cal'])): a[k].plot(h,o[:,c],ls=ls,color=col,lw=1.6 if ls=='-' else 1.3,label=lab)
    a[k].axhline(1,color=K,lw=.5); a[k].set_title(t,fontsize=9,loc='left'); a[k].set_xlabel(L['xh']); a[k].set_ylim(.95,2)
a[0].set_ylabel(T('Độ dài so với khi biết $W$','Length relative to known $W$')); a[1].legend(frameon=False,fontsize=8,loc='upper left'); f.tight_layout(); f.savefig(FIG+'fig1_length.pdf'); plt.close(f)
# ---- Figure 2
z=np.load(RES+'fig2_power.npz'); f,a=plt.subplots(2,2,figsize=(6.3,4.6),sharex=True)
for i,(key,t) in enumerate((('3_0.3',T('Ba ứng viên, tương quan 0,3','Three candidates, correlation 0.3')),('3_0.7',T('Ba ứng viên, tương quan 0,7','Three candidates, correlation 0.7')))):
    o=z[key]; h=o[:,0]
    a[i,0].plot(h,100*o[:,2],'--',color=O,lw=1.4,label=L['best']); a[i,0].plot(h,100*o[:,1],'-',color=B,lw=1.6,label=L['cal']); a[i,0].axhline(95,color=K,lw=.5); a[i,0].set_ylim(78,100)
    a[i,0].set_ylabel(T('Độ phủ (%)','Coverage (%)')); a[i,0].set_title(t,fontsize=8.5,loc='left')
    for c,ls,col,lab,lw in((3,'-',K,L['known'],.9),(4,'--',O,L['best'],1.4),(5,'-',B,L['cal'],1.6),(7,'-.',Gn,L['all'],1.3),(6,':',K,L['env'],1.3)): a[i,1].plot(h,100*o[:,c],ls=ls,color=col,lw=lw,label=lab)
    a[i,1].axhline(5,color=K,lw=.5); a[i,1].set_ylabel(T('Xác suất loại giá trị 0 (%)','Probability of excluding zero (%)')); a[i,1].set_xlim(0,6)
for j in (0,1): a[1,j].set_xlabel(L['xh'])
hd,lb=a[0,1].get_legend_handles_labels(); f.legend(hd,lb,frameon=False,fontsize=7.5,loc='lower center',ncol=5,columnspacing=1.2,handlelength=2.2)
f.tight_layout(rect=(0,.05,1,1)); f.savefig(FIG+'fig2_coverage_power.pdf'); plt.close(f)
# ---- Figure 3
txt=open(RES+'table4.txt').read().split('## ')
def block(start):
    b=[s for s in txt if s.startswith(start)][0]; g=lambda key: ast.literal_eval(re.search(key+r' (\{.*?\})',b).group(1)); return g('least squares estimates'),g('conventional interval for each matrix'),g('intervals')
NM={'contiguity':T('Kề cận','Contiguity'),'5 nearest':T('5 láng giềng gần nhất','5 nearest neighbors'),'1/d':T('1/khoảng cách','1/distance'),'1/d^2':T('1/khoảng cách$^2$','1/distance$^2$')}
MT=[('best fit',L['best'].capitalize() if not EN else 'Best fit'),('envelope',L['env'].capitalize()),('all matrices',L['all'].capitalize()),('calibrated averaging',L['cal'].capitalize())]
f,a=plt.subplots(1,2,figsize=(6.3,3.0),sharey=True)
for k,(st,t) in enumerate((('column 2',T('Không tính 2020–2021','Without 2020–2021')),('column 1',T('2016–2024','2016–2024')))):
    est,conv,iv=block(st); ys=[]; labs=[]; y=0
    for m in NM:
        lo,hi=conv[m]; a[k].plot([lo,hi],[y,y],color=K,lw=1.3); a[k].plot(est[m],y,'o',color=K,ms=3.5); labs.append(NM[m]); ys.append(y); y-=1
    y-=.6
    for m,lab in MT:
        lo,hi=iv[m]; col=B if m=='calibrated averaging' else (O if m=='best fit' else K); a[k].plot([lo,hi],[y,y],color=col,lw=2.2 if m in('calibrated averaging','best fit') else 1.3); labs.append(lab); ys.append(y); y-=1
    a[k].axvline(0,color=K,lw=.6,ls=':'); a[k].set_yticks(ys); a[k].set_yticklabels(labs); a[k].set_title(t,fontsize=9,loc='left'); a[k].set_xlabel(T('Hệ số lan tỏa $\\psi$','Spillover coefficient $\\psi$')); a[k].tick_params(axis='y',length=0); a[k].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,_: ('%g'%v).replace('-','\u2212') if EN else ('%g'%v).replace('.',',').replace('-','\u2212')))
f.tight_layout(); f.savefig(FIG+'fig3_vietnam.pdf'); plt.close(f)
print('done')
