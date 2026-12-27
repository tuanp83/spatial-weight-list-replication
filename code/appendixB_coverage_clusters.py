# Semi-synthetic: cigarette panel design, 46 clusters, AR(1) errors within state; cluster-robust covariance
import numpy as np,time; from cigdata import *; from calib import Cal; from joblib import Parallel,delayed
H=['contiguity','1/d^2.94','1/d^2.94, not row-norm.']; F=['contiguity','5 nearest','1/d','1/d^2']; k=data(()); Wm=mats(k); y0,p,m=[z[a] for a in 'ypm']; N,T=y0.shape; dm=lambda a:(a-a.mean(0)-a.mean(1,keepdims=True)+a.mean()).ravel(); G=np.repeat(np.arange(N),T); X=np.c_[dm(p),dm(m)]
def one(s,use,tr,th,rho=.85,sd=.04):
    g=np.random.default_rng([8,s,tr]); Vs=[np.c_[dm(Wm[u]@p),dm(Wm[u]@m)] for u in use]; e=np.zeros((N,T)); e[:,0]=g.normal(size=N)*sd/(1-rho**2)**.5
    for t in range(1,T): e[:,t]=rho*e[:,t-1]+sd*g.normal(size=N)
    y=X@[-1.,.6]+Vs[tr]@[th,-.1]+dm(e); S,Sig,Om,n,df=stats(y,X,Vs,'cl',G,N+T-1); gg=np.eye(2)[0]; P=Prob(Sig,Om,len(use),2,gg); R=P.run(S,g,299); I,kc,kb=intervals(R,n); C=Cal([P.Li@Sig[:,2*j:2*j+2] for j in range(len(use))],gg); a,b,_,pc=C.interval(P.Li@S,g,299); f=lambda q:[q[0]<=th<=q[1],q[1]-q[0]]
    kn=(R['est'][tr]+np.array([-1,1])*1.96*R['se'][tr])/n**.5; return f(kn)+f(I['best'])+f(I['envelope'])+f(I['allW'])+f(np.array([a,b])/n**.5)
for use in(H,F):
    for tr in range(len(use)):
        for th in(0.,-.2 if use[tr][-5:]!='norm.' else .03):
            t=time.time(); o=np.mean(Parallel(1)(delayed(one)(s,use,tr,th) for s in range(reps(500))),0); print(len(use),use[tr],th,'| cov/len known, best, envelope, allW, calibrated:',' '.join('%.1f/%.3f'%(100*o[2*i],o[2*i+1]) for i in range(5)),'%.0fs'%(time.time()-t),flush=True)
