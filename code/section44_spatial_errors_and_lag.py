# Section 4.4: what happens outside the model. (a) Spatially correlated errors: SLX is right, u = (I - lam W0)^-1 eps. Covariance matrix iid, heteroskedasticity-robust, or spatial HAC with two bandwidths.
# (b) A spatial lag of the outcome: y = rho W0 y + X b + theta W0 x1 + u, estimated as SLX. Three targets: theta, the true average indirect effect, and theta + rho b1 (Proposition 3).
# Design "Neighbors" of Table 2: 4 nearest neighbors (true), 10 nearest, inverse distance over 15; two regressors. Adapted from a check written for a simulated referee report.
from common import *
import numpy as np,sys,time
from scipy.stats import norm,chi2
from joblib import Parallel,delayed
from calib import Cal
from wlib import stats,Prob,intervals
from table3_regression_samples import knn,inv
z95=norm.ppf(.975)
def layout(n):
    g=np.random.default_rng([99,n]); P=g.random((n,2)); D=((P[:,None]-P)**2).sum(2)**.5; W10=knn(P,10); return [knn(P,4),W10,inv(P,15)],W10,D
def bandwidth(D,m): return np.sort(D,1)[:,m].mean()                                                  # distance within which a unit has m neighbors on average
def one(s,n,rho,lam,h,cov,m,p=2):
    Ws,Wx,D=layout(n); W0=Ws[0]; g=np.random.default_rng([11,s,n,int(rho*100),int(lam*100),int(h*10)])
    X=g.normal(size=(n,p)); X=X+.5*Wx@X; Z=np.c_[np.ones(n),X]; V=[w@X for w in Ws]
    Q=np.linalg.qr(np.c_[Z,V[0][:,1:]])[0]; v=V[0][:,0]; v=v-Q@(Q.T@v); th=h/np.linalg.norm(v); b=np.array([1.,.5])
    eps=g.normal(size=n); u=np.linalg.solve(np.eye(n)-lam*W0,eps) if lam else eps; A=np.linalg.inv(np.eye(n)-rho*W0) if rho else np.eye(n)
    y=A@(X@b+th*V[0][:,0]+u); Sm=A@(b[0]*np.eye(n)+th*W0); IE=(Sm.sum()-np.trace(Sm))/n; loc=th+rho*b[0]
    S,Sig,Om,n_,df=stats(y,Z,V,cov,dist=D,bw=bandwidth(D,m) if cov=='shac' else None); e1=np.eye(p)[0]; P=Prob(Sig,Om,3,p,e1); R=P.run(S,g,299); I,kc,kb=intervals(R,n)
    a,b_,_,_=Cal([P.Li@Sig[:,j*p:(j+1)*p] for j in range(3)],e1).interval(P.Li@S,g,299); I['cal']=np.array([a,b_])/n**.5; I['known']=np.array([R['est'][0]-z95*R['se'][0],R['est'][0]+z95*R['se'][0]])/n**.5
    o=[]
    for q in('known','best','envelope','allW','cal'): o+=[I[q][0]<=t<=I[q][1] for t in(th,IE,loc)]+[I[q][1]-I[q][0]]
    return o+[th,IE,loc,float((chi2.sf(R['over'],2*p)<.05).all())]
if __name__=='__main__':
    part=sys.argv[1] if len(sys.argv)>1 else 'all'; K=('known','best','envelope','allW','cal')
    if part in('a','all'):
        print('(a) spatially correlated errors | n lam h covariance (neighbors in the bandwidth) | coverage %: known best envelope allW calibrated | length calibrated/known | specification test rejects every candidate %')
        for n in(300,900):
            for lam in(0.,.4,.7):
                for h in(0,2):
                    for cov,m in(('iid',0),('hc',0),('shac',int(2*n**(1/3))),('shac',int(4*n**(1/3)))):
                        if n==900 and (h==2 or cov=='hc'): continue
                        O=np.array(Parallel(1)(delayed(one)(s,n,0.,lam,h,cov,m) for s in range(reps(1000 if n==300 else 400))),float).mean(0); print(n,lam,h,cov,m,'|',' '.join('%.1f'%(100*O[4*i]) for i in range(5)),'| %.2f | %.1f'%(O[19]/O[3],100*O[23]),flush=True)
    if part in('b','all'):
        print('(b) spatial lag of the outcome, iid covariance | n rho h | theta, indirect effect, theta+rho*b1 | coverage % of theta / indirect effect / theta+rho*b1: known | all matrices | calibrated | specification test rejects every candidate %')
        for n,rho,h in [(300,r,h) for r in(0.,.1,.2,.4) for h in(0,2,4)]+[(900,.1,2),(900,.2,2),(900,.4,2)]:
            O=np.array(Parallel(1)(delayed(one)(s,n,rho,0.,h,'iid',0) for s in range(reps(1000 if n==300 else 400))),float).mean(0); f=lambda i:'%.1f/%.1f/%.1f'%(100*O[4*i],100*O[4*i+1],100*O[4*i+2]); print(n,rho,h,'| %.3f %.3f %.3f |'%(O[20],O[21],O[22]),f(0),'|',f(3),'|',f(4),'| %.1f'%(100*O[23]),flush=True)
