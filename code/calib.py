"""Calibrated averaging. Model x ~ N(A_j d, I) for one unknown j; psi = g'd. T_r = -log of the likelihood-weighted average of the J normal kernels exp(-(psi_j-r)^2/(2 se_j^2)) at r (no 1/se_j factor, so that the critical values of all candidates share one strong-spillover limit).
For each j: critical value = conditional 95% quantile of T_r given the sufficient statistic of the nuisance part of d under (W_j, psi=r). r is kept if T_r <= c_j(r) for some j.
Two options. mixture_list(As, eta): a longer list for the case that the true matrix may be (1-rho) W_j + rho * (a mixture of the other candidates) with rho <= eta. interval(..., nu=): few clusters, see student()."""
import warnings
import numpy as np
from scipy.stats import t as _t
_tq=lambda nu:_t.ppf(.9995,nu)                                                                       # the search grid is wider when the draws are Student
def mixture_list(As,eta,steps=2):
    """The candidates plus mixtures (1-rho) A_j + rho * (another candidate, or the average of the others), rho = eta/steps, ..., eta. Calibrated averaging on this longer list covers when the truth is such a mixture."""
    J=len(As); out=list(As)
    if eta<=0 or J<2: return out
    for j in range(J):
        oth=[l for l in range(J) if l!=j]; dirs=[np.eye(J)[l] for l in oth]+([np.bincount(oth,minlength=J)/len(oth)] if len(oth)>1 else [])
        for rho in np.linspace(0,eta,steps+1)[1:]:
            for mu in dirs:
                lam=(1-rho)*np.eye(J)[j]+rho*mu
                if lam.max()>=1-eta-1e-12 and not any(np.allclose(lam,q) for q in out[J:] if isinstance(q,np.ndarray) and q.shape==lam.shape): out.append(sum(l*A for l,A in zip(lam,As)))
    return out
class Cal:
    def __init__(s,As,g):
        s.J=len(As); s.g=np.asarray(g,float); k=len(s.g); g0=s.g/np.linalg.norm(s.g); N=np.linalg.svd(g0[None])[2][1:].T; s.P=[]
        for A in As:
            Q,R=np.linalg.qr(A); h=np.linalg.solve(R.T,s.g); se=np.linalg.norm(h); v=Q@h/se      # psi_hat_j = se*(v'x), v unit
            if k>1: U=np.linalg.qr(A@N)[0]
            else: U=np.zeros((len(A),0))
            m=A@(s.g/(s.g@s.g)); m=m-U@(U.T@m)                                                     # mean per unit of r, net of the nuisance space
            s.P.append((Q,v,se,U,m))
        s.A=[np.asarray(A,float) for A in As]; s.St=None; s.N=N; s.C=[(U,m,v,se) for Q,v,se,U,m in s.P]; s.eta=0.
    def _cand(s,A):                                                                                  # what the calibration needs from a candidate: basis of the nuisance space and the mean per unit of r
        U=np.linalg.qr(A@s.N)[0] if len(s.g)>1 else np.zeros((len(A),0)); m=A@(s.g/(s.g@s.g)); Q,R=np.linalg.qr(A); h=np.linalg.solve(R.T,s.g); se=np.linalg.norm(h); return U,m-U@(U.T@m),Q@h/se,se
    def T(s,x,r):                                                                                    # x: rows, or vector
        a=np.stack([((x@Q)**2).sum(-1)/2 for Q,v,se,U,m in s.P],-1); b=np.stack([-(x@v-r/se)**2/2 for Q,v,se,U,m in s.P],-1)
        ma=a.max(-1,keepdims=True); w=a-ma; c=w+b; mc=c.max(-1,keepdims=True); return np.log(np.exp(w).sum(-1))-mc[...,0]-np.log(np.exp(c-mc).sum(-1))
    def student(s,rng,B,nu):                                                                         # few clusters: every draw also redraws the covariance matrix (Wishart, nu degrees of freedom) and is whitened with its own draw, as the data are
        d=s.A[0].shape[0]; G=rng.normal(size=(B,nu,d)); M=np.linalg.inv(np.linalg.cholesky(np.einsum('bni,bnj->bij',G,G)/nu)); P=[]
        for A in s.A:
            Q,R=np.linalg.qr(M@A); h=np.linalg.solve(np.swapaxes(R,1,2),np.broadcast_to(s.g,(B,len(s.g)))[...,None])[...,0]; se=np.linalg.norm(h,axis=1); P.append((Q,np.einsum('bik,bk->bi',Q,h)/se[:,None],se))
        s.St=(M,P)
    def Ts(s,z,r):                                                                                   # the statistic in the redrawn worlds, one row of z per draw
        M,P=s.St; x=np.einsum('bij,bj->bi',M,z); a=np.stack([(np.einsum('bi,bik->bk',x,Q)**2).sum(-1)/2 for Q,v,se in P],-1); b=np.stack([-((x*v).sum(-1)-r/se)**2/2 for Q,v,se in P],-1)
        ma=a.max(-1,keepdims=True); w=a-ma; c=w+b; mc=c.max(-1,keepdims=True); return np.log(np.exp(w).sum(-1))-mc[...,0]-np.log(np.exp(c-mc).sum(-1))
    def margin(s,x,r,E,al=.05,only=None):                                                            # >=0 : r is in the set
        t=s.T(x,r); best=-9e9
        for j,(U,m,_,_) in enumerate(s.C):
            if only is not None and j!=only: continue
            z=E+r*m
            if U.shape[1]: z=z-(E@U)@U.T+U@(U.T@x)
            best=max(best,np.quantile(s.T(z,r) if s.St is None else s.Ts(z,r),1-al,method='higher')-t)
        return best
    def interval(s,x,rng,B=499,grid=41,al=.05,nu=None):
        E=rng.normal(size=(B,len(x)))
        s.St=None
        if nu: s.student(rng,B,int(nu))
        c=np.array([v@x*se for U,m,v,se in s.C]); se=np.array([p[3] for p in s.C]); wd=3.8 if not nu else 3.8*_tq(nu)/3.29
        for attempt in range(6):                                                                     # the search range is doubled until the set lies strictly inside it
            lo,hi=(c-wd*se).min(),(c+wd*se).max(); step=min(se.min()/4,(hi-lo)/grid) if (hi-lo)/se.min()<30 else (hi-lo)/120
            rs=np.arange(lo,hi+step,step); mg=np.array([s.margin(x,r,E,al) for r in rs]); ok=np.where(mg>=0)[0]
            if len(ok)==0: i=mg.argmax(); return rs[i],rs[i],0.,0                                          # empty set: reported as a point of length 0 (never covers), flagged by 0 pieces
            a,b=ok[0],ok[-1]
            if a>0 and b<len(rs)-1: break
            wd*=2
        else: warnings.warn('calibrated averaging: the set reaches the end of the search grid; the interval may be truncated')
        L=rs[a] if a==0 else rs[a]-step*mg[a]/(mg[a]-mg[a-1]); H=rs[b] if b==len(rs)-1 else rs[b]+step*mg[b]/(mg[b]-mg[b+1]); return L,H,(b-a+1-len(ok))*step,1+(np.diff(ok)>1).sum()
