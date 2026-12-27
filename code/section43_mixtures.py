# Section 4.3 / Table "mixtures": the true matrix is a mixture of the candidates. Gaussian model of Theorem 3 (three candidates, one regressor).
# With one regressor the critical values depend only on the candidate and on r, so they are computed once per design on a grid of r.
from common import *
import numpy as np
from calib import Cal,mixture_list
def run(kap,h,lam,etas,R,B=1999,seed=1):
    rng=np.random.default_rng(seed); J=3; V=np.linalg.cholesky(np.full((J,J),kap)+(1-kap)*np.eye(J)); As=[V[j][:,None] for j in range(J)]; lam=np.array(lam,float); mu=h*(lam@V); known=3.92/np.linalg.norm(lam@V)
    X=mu+rng.normal(size=(R,J)); rs=np.arange(h-10,h+10.001,.1); i0=int(np.argmin(abs(rs-h))); E=rng.normal(size=(B,J)); out=[]
    for eta in etas:
        C=Cal(mixture_list(As,eta),[1.]); crit=np.array([max(np.quantile(C.T(E+r*m,r),.95,method='higher') for U,m,_,_ in C.C) for r in rs])      # largest critical value over the list, at each r
        acc=np.array([C.T(X,r)<=c for r,c in zip(rs,crit)])                                                                                        # grid x samples
        lo=np.where(acc.any(0),rs[acc.argmax(0)],np.nan); hi=np.where(acc.any(0),rs[len(rs)-1-acc[::-1].argmax(0)],np.nan); out.append((100*acc[i0].mean(),np.nanmean(hi-lo+.1)/known,100*np.mean((acc[0]|acc[-1]))))
    A=V.T; est=np.linalg.solve(A,X.T).sum(0); se=np.sqrt(np.linalg.inv(A.T@A).sum()); out.append((100*np.mean(abs(est-h)<=1.96*se),3.92*se/known,0.))
    over=np.array([((X**2).sum(1)-(X@a[:,0])**2) for a in As]).min(0); from scipy.stats import chi2; return out,100*np.mean(over>chi2.ppf(.95,J-1))
if __name__=='__main__':
    etas=(0,.1,.25); print('correlation h truth | coverage (%) / length relative to the interval for the known mixture: list as given, list with mixtures up to 0.10, up to 0.25, all matrices | specification test rejects every candidate (%)')
    for kap,h,lam in [(.3,8,(1,0,0)),(.3,8,(.9,.1,0)),(.3,8,(.85,.1,.05)),(.3,8,(.75,.25,0)),(.3,8,(.5,.5,0)),(.3,4,(.75,.25,0)),(.3,12,(.9,.1,0)),(.3,0,(.75,.25,0)),(.7,8,(.9,.1,0)),(.7,8,(.75,.25,0)),(.7,8,(.5,.5,0))]:
        o,rej=run(kap,h,lam,etas,reps(5000)); print(kap,h,lam,'|','  '.join('%.1f/%.2f'%(a,b) for a,b,c in o),'| %.1f'%rej,' (grid end reached in %.1f%% of samples at most)'%max(c for a,b,c in o),flush=True)
