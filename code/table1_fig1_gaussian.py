from common import *
# Scalar case k=1: smallest expected length of any valid confidence set, attained by calibrated averaging. K exchangeable.
import numpy as np; from scipy.stats import norm
A1=.01; zc=norm.ppf(1-(1-.95/(1-A1))/2); z=norm.ppf(.975); g=np.random.default_rng(7)
def run(J,kap,N=60000,M=20000):
    K=np.full((J,J),kap)+np.eye(J)*(1-kap); L=np.linalg.cholesky(K); w=np.linalg.solve(K,np.ones(J)); sa=(np.ones(J)@w)**.5; step=.05; grid=np.arange(0,16+step,step)
    E0=g.normal(size=(N,J))@L.T
    def lstat(S,r): # log of flat-weight statistic: sum_j exp(S_j^2/2) / sum_j exp(r S_j - r^2/2)
        a=S**2/2; b=r*S-r*r/2; ma=a.max(1); mb=b.max(1); return ma+np.log(np.exp(a-ma[:,None]).sum(1))-mb-np.log(np.exp(b-mb[:,None]).sum(1))
    cv=np.array([np.quantile(lstat(E0+r*K[0],r),.95) for r in grid]); c=lambda r:np.interp(abs(r),grid,cv)
    out=[]; hs=np.arange(0,8.01,.5)
    E=g.normal(size=(M,J))@L.T; rs=np.arange(-6,6.01,.1)
    for h in hs:
        S=E+h*K[0]; hit=np.zeros((M,)); ln=np.zeros(M); 
        for d in rs: ln+=(lstat(S,h+d)<=c(h+d))*.1
        cov=(lstat(S,h)<=c(h)).mean(); j=abs(S).argmax(1); best=(abs(S[np.arange(M),j]-h)<=z).mean()
        # conditional set, k=1: simulate the conditional quantile on a grid of S_j by quadrature-free Monte Carlo
        X=g.normal(size=(4000,J))@L.T; keep=np.ones((M,J),bool)
        for q in range(J):
            H=X-X[:,q:q+1]*K[:,q]; sg=np.linspace(0,12,121); o=[i for i in range(J) if i!=q]; ct=np.array([np.quantile(((H[:,o]+s*K[o,q])**2).max(1),1-A1) for s in sg]); D=(S[:,o]**2).max(1); keep[:,q]=(D<=S[:,q]**2)|(D<=np.interp(abs(S[:,q]),sg,ct))
        lo=np.where(keep,S,9e9).min(1)-zc; hi=np.where(keep,S,-9e9).max(1)+zc; out.append((h,ln.mean()/(2*z),cov,((lo<=h)&(h<=hi)).mean(),(hi-lo).mean()/(2*z),sa,best,(S.max(1)-S.min(1)+2*z).mean()/(2*z)))
    return np.array(out),grid,cv
R={}
for J,kap in((2,.5),(3,.3),(3,.7),(3,.9),(6,.7)):
    o,gr,cv=run(J,kap,reps(60000),reps(20000)); R[f'{J}_{kap}']=o; print(f'J={J} kap={kap}: h, optimal len, cov, conditional cov, len, all-W len, best cov, envelope len'); print(o[::2].round(3))
np.savez(RES+('fig1.npz' if FRAC==1 else 'fig1_quick.npz'),**R)
