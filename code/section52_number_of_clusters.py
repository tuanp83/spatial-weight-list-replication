# Few clusters, a design that was not used to develop the correction: G units on the unit square, 6 periods, unit and period effects, three candidate matrices (4 and 10 nearest neighbors, inverse distance over 15),
# errors with unit-specific scale (lognormal) and serial correlation 0.5. Coverage of the large-sample and of the few-cluster version, G = 20 ... 160.
from vietnam import infer,year_fe
from common import *
import numpy as np
from joblib import Parallel,delayed
from scipy.stats import t as tdist,norm
T=6
def mats(xy):
    d=np.linalg.norm(xy[:,None]-xy[None],axis=2); np.fill_diagonal(d,np.inf); o=np.argsort(d,1); rn=lambda A:A/A.sum(1,keepdims=True); G=len(xy)
    kn=lambda k:rn(np.array([np.isin(np.arange(G),o[i,:k]).astype(float) for i in range(G)])); w3=np.array([np.where(np.isin(np.arange(G),o[i,:15]),1/d[i],0) for i in range(G)]); return [kn(4),kn(10),rn(w3)]
def one(s,G,h):
    g=np.random.default_rng([7,s,G,h]); xy=g.uniform(size=(G,2)); Ws=mats(xy); x=g.normal(size=(G,T)); x=x+.5*Ws[1]@x; x=x+.5*x.mean(1,keepdims=True)*0+g.normal(size=(G,1))
    sc=np.exp(.75*g.normal(size=(G,1))); e=g.normal(size=(G,T)); 
    for t in range(1,T): e[:,t]=.5*e[:,t-1]+np.sqrt(.75)*e[:,t]
    u=sc*e; v=year_fe(Ws[0]@x).ravel(); q=np.linalg.qr(np.c_[year_fe(x).ravel()])[0]; v=v-q@(q.T@v); se0=np.sqrt((sc**2).mean())/np.linalg.norm(v); de=h*se0      # h in rough standard-error units
    y=.5*x+de*(Ws[0]@x)+u; out=[]
    for kw in (dict(cov='cl',nu=None),dict(cov='cr2',nu='eff'),dict(cov='cr2',nu='design')):
        I,R,n,_=infer(y,[x],Ws,year_fe,g,299,31,**kw); z=tdist.ppf(.975,R['nu']) if R['nu'] else norm.ppf(.975); kn=(R['est'][0]+np.array([-1,1])*z*R['se'][0])/n**.5
        ln=lambda q:I[q][1]-I[q][0]; out+=[kn[0]<=de<=kn[1],I['calibrated'][0]<=de<=I['calibrated'][1],ln('calibrated')/(kn[1]-kn[0]),I['allW'][0]<=de<=I['allW'][1],R['nu'] or 0,I['envelope'][0]<=de<=I['envelope'][1],ln('calibrated')/se0,ln('envelope')/se0,(kn[1]-kn[0])/se0,ln('allW')/se0]      # lengths in units of the infeasible standard error se0, so that the two versions can be compared
    return out
print('clusters, spillover | large-sample version: coverage known, calibrated, envelope, all matrices; absolute length (in rough standard errors) known, calibrated, envelope, all matrices | few-cluster version, degrees of freedom from the residuals (draft v11): the same; mean degrees of freedom | few-cluster version, degrees of freedom from the design (the paper): the same; mean degrees of freedom')
import os
f=lambda o,i:'%.1f %.1f %.1f %.1f; %.2f %.2f %.2f %.2f'%(100*o[i],100*o[i+1],100*o[i+5],100*o[i+3],o[i+8],o[i+6],o[i+7],o[i+9])
for G in [int(a) for a in os.environ.get('CLUSTERS','20,40,80,160').split(',')]:       # CLUSTERS=40,80 runs a subset
    for h in (0,2): o=np.array(Parallel(1)(delayed(one)(s,G,h) for s in range(reps(600))),float).mean(0); print(G,h,'|',f(o,0),'|',f(o,10),'; %.0f'%o[14],'|',f(o,20),'; %.0f'%o[24],flush=True)
