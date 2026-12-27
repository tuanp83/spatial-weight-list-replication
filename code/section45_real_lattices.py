# Section 4.5: real lattices with the usual geographic candidates. Cross-sections, two regressors, iid errors, design of Table 2 otherwise.
# (i) 46 U.S. states of the cigarette panel: contiguity (true), 5 nearest neighbors, 1/distance, 1/distance^2. (ii) 3,107 U.S. counties: 5 nearest (true), 10 nearest, 1/distance and 1/distance^2 over the 20 nearest. (iii) 249 contiguous NUTS-2 regions of Europe (data/nuts2.npz, see build_nuts2.py): contiguity (true), 5 nearest, 1/distance, 1/distance^2.
# Second part: panels of 5 periods on the states and on the NUTS-2 regions with unit and period effects, one regressor, errors with unit-specific scale and serial correlation 0.5, covariance clustered by unit
# (few-cluster version for the 46 states, large-sample version for the 249 regions). The list mixes a sparse matrix (contiguity) with a dense one (1/distance), whose lag is almost absorbed by the period effects.
from common import *
import numpy as np,sys,os
PART=os.environ.get('PART','cross,panel')
from scipy.stats import norm
from joblib import Parallel,delayed
from calib import Cal
from wlib import stats,Prob,intervals
from table3_regression_samples import knn,inv
z95=norm.ppf(.975); _C={}
def lattice(name):
    if name not in _C:
        if name=='states':
            import cigdata; M=cigdata.mats(cigdata.data()); _C[name]=[M[a] for a in('contiguity','5 nearest','1/d','1/d^2')]
        elif name=='nuts':
            z=np.load(DATA+'nuts2.npz'); P=z['xy']; D=np.linalg.norm(P[:,None]-P[None],axis=2); np.fill_diagonal(D,np.inf); rn=lambda w:w/w.sum(1,keepdims=True); _C[name]=[rn(z['cont'].astype(float)),knn(P,5),rn(1/D),rn(1/D**2)]
        else:
            z=np.load(DATA+'crosssections.npz',allow_pickle=True); P=[z[f'{i}_xy'] for i in range(6) if len(z[f'{i}_xy'])>3000][0]; P=P+1e-6*np.random.default_rng(0).normal(size=P.shape); _C[name]=[knn(P,5),knn(P,10),inv(P,20),inv(P,20,2)]
    return _C[name]
def one(s,name,h,p=2):
    Ws=lattice(name); n=len(Ws[0]); g=np.random.default_rng([21,s,n,int(h*10)]); X=g.normal(size=(n,p)); X=X+.5*Ws[1]@X; Z=np.c_[np.ones(n),X]; V=[w@X for w in Ws]; J=len(Ws)
    Q=np.linalg.qr(np.c_[Z,V[0][:,1:]])[0]; v=V[0][:,0]; v=v-Q@(Q.T@v); th=h/np.linalg.norm(v); y=X@np.array([1.,.5])+th*V[0][:,0]+g.normal(size=n)
    S,Sig,Om,n,df=stats(y,Z,V,'iid'); e1=np.eye(p)[0]; P=Prob(Sig,Om,J,p,e1); R=P.run(S,g,299); I,kc,kb=intervals(R,n); a,b,_,_=Cal([P.Li@Sig[:,j*p:(j+1)*p] for j in range(J)],e1).interval(P.Li@S,g,299); I['cal']=np.array([a,b])/n**.5
    I['known']=np.array([R['est'][0]-z95*R['se'][0],R['est'][0]+z95*R['se'][0]])/n**.5; o=[]
    for q in('known','best','envelope','cond','allW','cal'): o+=[I[q][0]<=th<=I[q][1],I[q][1]-I[q][0]]
    if s==0: Mv=np.column_stack([u[:,0] for u in V]); Mv=Mv-Z@np.linalg.lstsq(Z,Mv,rcond=None)[0]; c=np.corrcoef(Mv.T)[np.triu_indices(J,1)]; o+=[c.min(),c.max()]
    else: o+=[np.nan,np.nan]
    return o
T=5
def panel(s,name,h):
    from vietnam import infer,year_fe
    from scipy.stats import t as tdist
    Ws=lattice(name); G=len(Ws[0]); g=np.random.default_rng([22,s,G,int(h*10)]); x=g.normal(size=(G,T)); x=x+.5*Ws[1]@x+g.normal(size=(G,1)); sc=np.exp(.75*g.normal(size=(G,1))); e=g.normal(size=(G,T))
    for t in range(1,T): e[:,t]=.5*e[:,t-1]+np.sqrt(.75)*e[:,t]
    v=year_fe(Ws[0]@x).ravel(); q=np.linalg.qr(np.c_[year_fe(x).ravel()])[0]; v=v-q@(q.T@v); se0=np.sqrt((sc**2).mean())/np.linalg.norm(v); de=h*se0; y=.5*x+de*(Ws[0]@x)+sc*e
    I,R,n,_=infer(y,[x],Ws,year_fe,g,299,31,**(dict(cov='cr2',nu='design') if G<100 else dict(cov='cl',nu=None))); z=tdist.ppf(.975,R['nu']) if R['nu'] else z95; I['known']=(R['est'][0]+np.array([-1,1])*z*R['se'][0])/n**.5; o=[]
    for q in('known','best','envelope','allW','calibrated'): o+=[I[q][0]<=de<=I[q][1],(I[q][1]-I[q][0])/se0]
    if s==0: L=np.column_stack([year_fe(w@x).ravel() for w in Ws]); c=np.corrcoef(L.T)[np.triu_indices(len(Ws),1)]; o+=[c.min(),c.max(),year_fe(Ws[2]@x).std()/year_fe(Ws[0]@x).std()]
    else: o+=[np.nan]*3
    return o
if __name__=='__main__':
    print('lattice n h | coverage % / length relative to known: known, best fit, envelope, test and keep, all matrices, calibrated | correlations between the spatial lags (one sample)')
    for name,R in [q for q in(('states',2000),('counties',500),('nuts',1000)) if q[0] in os.environ.get('LATT','states,counties,nuts')] if 'cross' in PART else ():
        for h in(0,1,2,4,8):
            O=np.array(Parallel(1)(delayed(one)(s,name,h) for s in range(reps(R))),float); m=np.nanmean(O,0); print(name,len(lattice(name)[0]),h,'|',' '.join('%.1f/%.2f'%(100*m[2*i],m[2*i+1]/m[1]) for i in range(6)),'| %.2f to %.2f'%(m[12],m[13]),flush=True)
    if 'panel' in PART:
        print('panels, 5 periods, unit and period effects | lattice units h | coverage % / length in rough standard errors: known, best fit, envelope, all matrices, calibrated | correlations between the lags after removing the effects; s.d. of the 1/distance lag relative to the contiguity lag')
        for name,R in [q for q in(('states',1000),('nuts',3000)) if q[0] in os.environ.get('LATT','states,counties,nuts')]:
            for h in(0,2,4,8):
                O=np.array(Parallel(1)(delayed(panel)(s,name,h) for s in range(reps(R))),float); m=np.nanmean(O,0); print(name,len(lattice(name)[0]),h,'|',' '.join('%.1f/%.2f'%(100*m[2*i],m[2*i+1]) for i in range(5)),'| %.2f to %.2f; %.2f'%(m[10],m[11],m[12]),flush=True)
