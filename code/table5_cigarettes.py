# Table 5: first differences, year effects, state-specific error variances
import numpy as np; from cigdata import *; from calib import Cal
H=['contiguity','1/d^2.94','1/d^2.94, not row-norm.']; F=['contiguity','5 nearest','1/d','1/d^2']
def prep(k,use):
    W=mats(k); p,m=z['p'][k],z['m'][k]; return p,m,[(W[u]@p,W[u]@m) for u in use]
def trans(a,r,s): return ((a[:,1:]-r*a[:,:-1])/s[:,None]).ravel()                                       # quasi-difference, then weight by state
def design(p,m,VV,r,s):
    N,T=p.shape; I=np.repeat(np.eye(N),T-1,0)/np.repeat(s,T-1)[:,None]; Tm=np.tile(np.eye(T-1),(N,1))/np.repeat(s,T-1)[:,None]
    return np.c_[I,Tm,trans(p,r,s),trans(m,r,s)],[np.c_[trans(a,r,s),trans(b,r,s)] for a,b in VV]
def fit(y,p,m,VV,it=6):                                                                                # first differences (r=1); innovation s.d. by state from the model with all matrices
    N,T=y.shape; r=1.; s=np.ones(N); d=lambda a:a[:,1:]-a[:,:-1]
    for _ in range(it):
        Z,Vs=design(p,m,VV,r,s); Z=Z[:,N:]; A=np.c_[Z,np.column_stack(Vs)]; b=np.linalg.lstsq(A,trans(y,r,s),rcond=None)[0]; c=b[T-1:]
        e=d(y)-c[0]*d(p)-c[1]*d(m)-sum(c[2+2*j]*d(a)+c[3+2*j]*d(q) for j,(a,q) in enumerate(VV)); w=1/s**2; e=e-(w@e)/w.sum(); s=np.sqrt((e**2).mean(1)); s=s/np.exp(np.log(s).mean())
    return r,s
def infer(y,p,m,VV,rng,B=299,grid=41,gi=0,rs=None):
    r,s=rs or fit(y,p,m,VV); Z,Vs=design(p,m,VV,r,s); Z=Z[:,y.shape[0]:]; S,Sig,Om,n,df=stats(trans(y,r,s),Z,Vs,'iid'); g=np.eye(2)[gi]; P=Prob(Sig,Om,len(Vs),2,g); R=P.run(S,rng,B); I,kc,kb=intervals(R,n); C=Cal([P.Li@Sig[:,2*j:2*j+2] for j in range(len(Vs))],g); a,b,_,pc=C.interval(P.Li@S,rng,B,grid); I['cal']=np.array([a,b])/n**.5; return I,R,n,r,s,pc
if __name__=='__main__':
    from scipy.stats import chi2
    for dr in((),('District of Columbia',)):
        k=data(dr); y=z['y'][k]
        for use in(H,F,H+['5 nearest','1/d^2']):
            p,m,VV=prep(k,use)
            for gi,nm in((0,'price'),(1,'income')):
                I,R,n,r,s,pc=infer(y,p,m,VV,np.random.default_rng(1),4999,121,gi); Z,Vs=design(p,m,VV,r,s); Z=Z[:,y.shape[0]:]; own=[np.linalg.lstsq(np.c_[Z,v],trans(y,r,s),rcond=None)[0][Z.shape[1]-2].round(3) for v in Vs]; print('own',own) if gi==0 else 0; print(dr,len(use),nm,'rho %.3f'%r,'est',(R['est']/n**.5).round(3),'se',(R['se']/n**.5).round(3),'Q-gap',(R['Q'].max()-R['Q']).round(1),'|',{a:b.round(3).tolist() for a,b in I.items() if a!='boot'},pc,'overid',R['over'].round(1),chi2.sf(R['over'],2*len(use)-2).round(5),'pc',R['pc'].round(4),flush=True)
            if len(use)==3: print('  state sd: DC %.2f, median %.2f, max others %.2f'%(s[[i for i,q in enumerate(k) if names[q]=='District of Columbia'][0]] if not dr else np.nan,np.median(s),np.sort(s)[-2]), [names[k[i]] for i in np.argsort(-s)[:4]])
