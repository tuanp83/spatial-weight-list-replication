from common import *
# Gaussian model, exchangeable: Sigma = K x I_k, K = (1-kap)I + kap 11'. psi = first coordinate of delta = h. other coordinates zero
import numpy as np, time; from scipy.stats import norm; from joblib import Parallel,delayed
A1=.01; zc=norm.ppf(1-(1-.95/(1-A1))/2); z=norm.ppf(.975)
def job(seed,J,k,kap,h,R,B=499):
    g=np.random.default_rng([seed,J,k,int(kap*100),int(h*10)]); K=np.full((J,J),kap)+np.eye(J)*(1-kap); L=np.linalg.cholesky(K); w=np.linalg.solve(K,np.ones(J)); sa=(np.ones(J)@w)**.5; o=np.zeros(14)
    for _ in range(R):
        S=L@g.normal(size=(J,k)); S[:,0]+=h*K[:,0]; q=(S**2).sum(1); keep={'b':[],'c':[]}
        E=np.einsum('lm,bmk->blk',L,g.normal(size=(B,J,k)))
        for j in range(J):
            D=np.delete(q,j).max()-q[j]
            if D<=0: keep['b'].append(j); keep['c'].append(j); continue
            M=K[:,j][:,None]*S[j]
            for t in 'bc':
                T=M+(E if t=='b' else E-K[:,j][None,:,None]*E[:,j:j+1,:]); Q=(T**2).sum(2)
                if (1+(np.delete(Q,j,1).max(1)-Q[:,j]>=D).sum())/(B+1)>A1: keep[t].append(j)
        e=S[:,0]; a=e@w; b=q.argmax(); I=[(e[b]-z,e[b]+z),(e.min()-z,e.max()+z)]+[(e[keep[t]].min()-zc,e[keep[t]].max()+zc) for t in 'bc']+[(a-z*sa,a+z*sa)]
        o+=np.r_[[x for lo,hi in I for x in(lo<=h<=hi,(hi-lo)/(2*z))],0 not in keep['b'],0 not in keep['c'],len(keep['b']),len(keep['c'])]
    return o/R
if __name__=='__main__':
    print('J k kap h | best cov/len | envelope | bootstrap | conditional | all-W | reject W0 boot, cond | kept boot, cond')
    for J,k,kap,h in((3,1,.7,0),(3,1,.7,1),(3,3,.7,0),(3,3,.7,2),(3,13,.7,2),(3,31,.7,2),(3,13,.3,2),(3,31,.3,2),(3,101,.3,2),(6,31,.3,2),(3,3,.7,6),(3,3,.3,6),(3,31,.3,6),(3,3,.3,10)):
        o=np.mean(Parallel(1)(delayed(job)(s,J,k,kap,h,reps(500)) for s in range(8)),0); print(J,k,kap,h,'|',' | '.join('%.1f %.2f'%(100*o[2*i],o[2*i+1]) for i in range(5)),'| %.1f %.1f | %.2f %.2f'%(100*o[10],100*o[11],o[12],o[13]),flush=True)
