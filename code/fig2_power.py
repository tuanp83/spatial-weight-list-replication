# Figure 2: coverage and probability of excluding zero against the size of the spillover, Gaussian model of Theorem 3 (k = 1).
# Same design and critical values as table1_fig1_gaussian.py. One process, one thread. Writes results/fig2_power.npz and .txt.
import os, sys
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[v]='1'
import numpy as np; from scipy.stats import norm
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results','')
os.makedirs(OUT,exist_ok=True)
z=norm.ppf(.975)
def run(J,kap,N=60000,M=20000,seed=11):
    g=np.random.default_rng(seed)
    K=np.full((J,J),kap)+np.eye(J)*(1-kap); L=np.linalg.cholesky(K); w=np.linalg.solve(K,np.ones(J)); sa=(np.ones(J)@w)**.5
    def lstat(S,r):
        a=S**2/2; b=r*S-r*r/2; ma=a.max(1); mb=b.max(1); return ma+np.log(np.exp(a-ma[:,None]).sum(1))-mb-np.log(np.exp(b-mb[:,None]).sum(1))
    E0=g.normal(size=(N,J))@L.T; c0=np.quantile(lstat(E0,0.),.95)          # gia tri toi han tai r=0 (k=1: chung cho moi ung vien)
    grid=np.arange(0,8.01,.25); cv=np.array([np.quantile(lstat(E0+r*K[0],r),.95) for r in grid])
    E=g.normal(size=(M,J))@L.T; out=[]
    for h in np.arange(0,8.01,.25):
        S=E+h*K[0]; j=abs(S).argmax(1); Sb=S[np.arange(M),j]
        cov_cal=(lstat(S,h)<=np.interp(h,grid,cv)).mean(); cov_best=(abs(Sb-h)<=z).mean()
        rej_known=(abs(S[:,0])>z).mean(); rej_best=(abs(Sb)>z).mean(); rej_cal=(lstat(S,0.)>c0).mean()
        rej_env=((S.min(1)>z)|(S.max(1)<-z)).mean(); rej_all=(abs(S@w)/sa>z).mean()
        out.append((h,cov_cal,cov_best,rej_known,rej_best,rej_cal,rej_env,rej_all))
    return np.array(out)
R={f'{J}_{kap}':run(J,kap) for J,kap in((3,.3),(3,.7),(6,.7),(2,.5),(3,.9))}
np.savez(OUT+'fig2_power.npz',**R)
with open(OUT+'fig2_power.txt','w') as f:
    for k,o in R.items():
        print(f'J_kappa={k}: h, do phu TBHC, do phu khop nhat, loai 0: biet W, khop nhat, TBHC, khoang bao, gop moi ma tran',file=f); print(o[::4].round(3),file=f)
print(open(OUT+'fig2_power.txt').read())
