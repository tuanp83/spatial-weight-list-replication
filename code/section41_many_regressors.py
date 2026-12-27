# Table 8 (Appendix E): Gaussian model with several regressors. 6 seeds x 334 = 2,004 samples in every row.
from common import *
import numpy as np,time,sys; from scipy.stats import norm; from joblib import Parallel,delayed; from calib import Cal
z=norm.ppf(.975)
def job(seed,J,k,kap,h,R,other=0.):
    g=np.random.default_rng([3,seed,J,k,int(kap*100),int(h*10),int(other*10)]); K=np.full((J,J),kap)+np.eye(J)*(1-kap); Sg=np.kron(K,np.eye(k)); L=np.linalg.cholesky(Sg); Li=np.linalg.inv(L); As=[Li@Sg[:,j*k:(j+1)*k] for j in range(J)]; e1=np.eye(k)[0]; C=Cal(As,e1); d=np.full(k,other); d[0]=h; o=np.zeros(6); w=np.linalg.solve(K,np.ones(J)); sa=(np.ones(J)@w)**.5
    for _ in range(R):
        x=As[0]@d+g.normal(size=J*k); a,b,hole,pc=C.interval(x,g); S=(L@x).reshape(J,k); al=S[:,0]@w; o+=[a<=h<=b,(b-a)/(2*z),pc>1,abs(al-h)<=z*sa,sa,C.margin(x,h,g.normal(size=(499,J*k)))>=0]
    return o/R
if __name__=='__main__':
    print('J k kap h other | calibrated cov len, share with holes | all-W cov len | exact set cov')
    for a in((3,1,.7,0,0),(3,2,.7,0,0),(3,2,.7,2,0),(3,2,.7,2,2.),(3,2,.3,2,0),(3,2,.7,6,0),(3,12,.7,0,0),(3,12,.7,2,0),(3,12,.7,2,1.),(3,30,.7,2,0),(3,30,.3,2,0),(3,30,.3,2,.7),(6,12,.7,2,0)):
        t=time.time(); J,k,kap,h,ot=a; R=reps(334); o=np.mean(Parallel(1)(delayed(job)(s,J,k,kap,h,R,ot) for s in range(6)),0); print(*a,'| %.1f %.3f %.2f | %.1f %.3f | %.1f'%(100*o[0],o[1],o[2],100*o[3],o[4],100*o[5]),'%.0fs'%(time.time()-t),flush=True)
