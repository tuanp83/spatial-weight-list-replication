# Semi-synthetic check on the cigarette design: innovations with state-specific s.d.; r = AR coefficient of the errors
from table5_cigarettes import *; from joblib import Parallel,delayed; import time
k=data(()); y=z['y'][k]
def one(s,use,tr,th,r,sds):
    g=np.random.default_rng([9,s,tr,int(100*r)]); p,m,VV=prep(k,use); N,T=p.shape; u=.03*sds[:,None]*g.normal(size=(N,T)); e=np.zeros((N,T)); e[:,0]=u[:,0]*3
    for t in range(1,T): e[:,t]=r*e[:,t-1]+u[:,t]
    I,R,n,_,_,_=infer(-.9*p+.4*m+th*VV[tr][0]+0*m+e,p,m,VV,g); kn=(R['est'][tr]+np.array([-1,1])*1.96*R['se'][tr])/n**.5; f=lambda q:[q[0]<=th<=q[1],q[1]-q[0]]; return f(kn)+f(I['best'])+f(I['envelope'])+f(I['allW'])+f(I['cal'])
if __name__=='__main__':
    for use in(H,F):
        p,m,VV=prep(k,use); sds=fit(y,p,m,VV)[1]
        for tr in range(len(use)):
            for th,r in((0.,1.),(.1 if use[tr][-5:]!='norm.' else -.01,1.),(0.,.9)):
                t=time.time(); o=np.mean(Parallel(1)(delayed(one)(s,use,tr,th,r,sds) for s in range(reps(400))),0); print(len(use),use[tr],th,'AR',r,'| known, best, envelope, allW, calibrated:',' '.join('%.1f/%.3f'%(100*o[2*i],o[2*i+1]) for i in range(5)),'%.0fs'%(time.time()-t),flush=True)
