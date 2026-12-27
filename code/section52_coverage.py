# Section 5.2: coverage with the actual covariates and matrices; residuals of each province multiplied by a random sign.
# Default: few-cluster correction (CR2 covariance, effective number of clusters, covariance matrix redrawn in the calibration). CORR=0 in the environment gives the uncorrected version of the earlier drafts.
import os
from vietnam import *
from joblib import Parallel,delayed
from scipy.stats import t as tdist
CORR=os.environ.get('CORR','1')=='1'; kw=dict(cov='cr2',nu='eff') if CORR else dict(cov='cl',nu=None)
L=list(W.values()); ee=residuals(region_fe); _,R0,n0,own0=infer(y,[x],L,region_fe,np.random.default_rng(1),199,31,cov='cl',nu=None); se=R0['se']/n0**.5; K=('known','best','envelope','allW','calibrated')
NUS=('design','eff') if CORR else (None,)                                                              # both versions of the degrees of freedom on the same samples: from the design (default of the paper) and from the residuals (draft v11)
def one(s,j,h):
    o=[]
    for nu in NUS:
        g=np.random.default_rng([s,j,h]); sg=g.choice([-1,1],N)[:,None]; de=h*se[j]; I,R,n,_=infer(own0[j]*x+de*(L[j]@x)+ee*sg*np.sqrt(N/(N-1)),[x],L,region_fe,g,299,31,**{**kw,'nu':nu}); z=tdist.ppf(.975,R['nu']) if R['nu'] else Z95; I['known']=(R['est'][j]+np.array([-1,1])*z*R['se'][j])/n**.5
        o+=[f for q in K for f in((I[q][0]<=de<=I[q][1]),I[q][1]-I[q][0])]+[R['nu'] or 0]
    return o
if __name__=='__main__':
    print('few-cluster correction:',CORR,'| coverage (%) / absolute length')
    for j,nm in enumerate(W):
        for h in(0,2,4):
            O=np.array(Parallel(1)(delayed(one)(s,j,h) for s in range(reps(1000))),float).mean(0).reshape(len(NUS),-1)
            for nu,o in zip(NUS,O): print(f'degrees of freedom {nu} | true matrix {nm}, spillover {h} s.e.:','  '.join('%s %.1f/%.3f'%(q,100*o[2*i],o[2*i+1]) for i,q in enumerate(K)),' mean degrees of freedom %.0f'%o[-1],flush=True)
