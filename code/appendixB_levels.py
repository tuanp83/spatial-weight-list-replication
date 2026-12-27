# Appendix B: cigarette panel in levels, homoskedastic and state-clustered covariance
import numpy as np; from cigdata import *; from calib import Cal
def cal(drop,use,cov,sub=None):
    k=data(drop); W=mats(k); y,p,m=[z[a][k] for a in 'ypm']; N,T=y.shape; dm=lambda a:(a-a.mean(0)-a.mean(1,keepdims=True)+a.mean()).ravel(); G=np.repeat(np.arange(N),T); X=np.c_[dm(p),dm(m)]; Vs=[np.c_[dm(W[u]@p),dm(W[u]@m)] for u in use]; S,Sig,Om,n,df=stats(dm(y),X,Vs,cov,G,N+T-1); rng=np.random.default_rng(1); out={}
    for r,nm in((0,'price'),(1,'income')):
        g=np.eye(2)[r]; P=Prob(Sig,Om,len(use),2,g); C=Cal([P.Li@Sig[:,2*j:2*j+2] for j in range(len(use))],g); a,b,_,pc=C.interval(P.Li@S,rng,4999,121); R=P.run(S,rng,4999,True); I,kc,kb=intervals(R,n); print(drop,cov,len(use),nm,'est',(R['est']/n**.5).round(3),'se',(R['se']/n**.5).round(3),'| best',I['best'].round(3),'allW',I['allW'].round(3),'calibrated',(np.array([a,b])/n**.5).round(3),pc,'envelope',I['envelope'].round(3),'overid',R['over'].round(1),'df',2*(len(use)-1),'pc',R['pc'].round(4),flush=True)
    # own price with best, all-W
    V=np.column_stack(Vs); 
    for lab,q in [(u,Vs[i]) for i,u in enumerate(use)]+[('allW',V)]:
        Zz=np.c_[X,q]; b=np.linalg.lstsq(Zz,dm(y),rcond=None)[0]; u=dm(y)-Zz@b; Q=np.linalg.inv(Zz.T@Zz); cl=np.array([Zz[G==i].T@u[G==i] for i in range(N)]); s=np.sqrt(np.diag(Q@(cl.T@cl)@Q)*N/(N-1)); print('    own price',lab,b[0].round(3),'cl se',s[0].round(3),'loglik %.1f'%(-n/2*np.log(u@u/n)))
H=['contiguity','1/d^2.94','1/d^2.94, not row-norm.']; F=['contiguity','5 nearest','1/d','1/d^2']
for dr in((),('District of Columbia',)):
    for cov in('iid','cl'):
        for use in(H,F): cal(dr,use,cov)
