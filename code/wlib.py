"""Inference on spillovers with J candidate matrices: y = Z b + V_j d + u, exactly one V_j = W_j X is right.
S = V'My/sqrt(n) ~ N(Sig[:,j] d, Om) with d = sqrt(n) delta. psi = g'delta. All intervals returned for psi."""
import numpy as np
from scipy.stats import norm
LAST={}
A1=.01; A2=1-.95/(1-A1); Z95=norm.ppf(.975); ZC=norm.ppf(1-A2/2)
def stats(y,Z,Vs,cov='iid',groups=None,dfadj=0,Pfe=None,dist=None,bw=None):
    n=len(y); V=np.column_stack(Vs); Q,_=np.linalg.qr(Z); P=lambda a:a-Q@(Q.T@a); MV=P(V); My=P(y); S=MV.T@My/n**.5; Sig=MV.T@MV/n; c=np.linalg.lstsq(MV,My,rcond=None)[0]; u=My-MV@c; df=n-np.linalg.matrix_rank(Z)-V.shape[1]-dfadj
    if cov=='iid': Om=Sig*(u@u/df)
    elif cov=='hc': e=MV*u[:,None]; Om=e.T@e/n*n/df
    elif cov=='shac':                                                                               # spatial HAC (Kelejian and Prucha 2007): products of scores of units closer than the bandwidth bw, Bartlett weights 1-d/bw; negative eigenvalues, possible in two dimensions, are raised to a small positive number
        e=MV*u[:,None]; K=np.clip(1-dist/bw,0,None); np.fill_diagonal(K,1.); Om=e.T@(K@e)/n*n/df; w_,U_=np.linalg.eigh((Om+Om.T)/2); Om=(U_*np.clip(w_,1e-3*w_.max(),None))@U_.T
    elif cov=='cl':
        G=np.unique(groups); e=np.array([MV[groups==i].T@u[groups==i] for i in G]); Om=e.T@e/n*len(G)/(len(G)-1)
    else:                                                                                           # 'cr2': each cluster's residuals are multiplied by (I-H_gg)^(-1/2), H the hat matrix of the full regression including the absorbed effects (Pfe); pseudo-inverse because the unit effects lie within the clusters
        R=np.linalg.qr(np.column_stack([Z,MV]))[0]; H=R@R.T+(0 if Pfe is None else Pfe); G=np.unique(groups); e=[]
        for i in G:
            q=groups==i; w,U=np.linalg.eigh(np.eye(q.sum())-H[np.ix_(q,q)]); w=np.where(w>1e-8,1/np.sqrt(np.clip(w,1e-8,None)),0); e.append(MV[q].T@(U@(w*(U.T@u[q]))))
        e=np.array(e); Om=e.T@e/n
        F=np.zeros_like(MV); Pm=np.eye(n)-H                                                             # design-based degrees of freedom (Bell and McCaffrey 2002; Imbens and Kolesar 2016, working model: independent errors with one variance): Om_hat = sum_g G_g' eps eps' G_g / n with G_g = (I-H)[:,g] A_g MV_g
        for i in G:
            qg=groups==i; w,U=np.linalg.eigh(np.eye(qg.sum())-H[np.ix_(qg,qg)]); w=np.where(w>1e-8,1/np.sqrt(np.clip(w,1e-8,None)),0); F[qg]=(U*w)@(U.T@MV[qg])
        idx=[np.where(groups==i)[0] for i in G]; C=[[F[a].T@Pm[np.ix_(a,b)]@F[b] for b in idx] for a in idx]; Om0=sum(C[i][i] for i in range(len(G)))/n; w0,U0=np.linalg.eigh(Om0); Ri=(U0/np.sqrt(np.clip(w0,1e-12*w0.max(),None)))@U0.T
        trB2=sum(((Ri@C[i][j]@Ri)**2).sum() for i in range(len(G)) for j in range(len(G)))/n**2; dd=e.shape[1]; LAST['nu_design']=int(min(len(G)-1,max(dd+1,np.floor(dd/trB2))))     # tr(Om0^-1 Om_hat) has mean d and variance 2 tr(B^2) under the working model; a Wishart with nu degrees of freedom has variance 2d/nu
        q=np.einsum('gi,ij,gj->g',e,np.linalg.pinv(Om),e); d=e.shape[1]; LAST['nu_min']=int(min(len(G)-1,max(4,(3*(e**2).sum(0)**2/(e**4).sum(0)).min()))); LAST['nu']=int(min(len(G)-1,max(d+1,np.floor((d+2)/d*q.sum()**2/(q**2).sum()))))      # effective number of clusters: Satterthwaite degrees of freedom of the trace of Om in its own metric, q_g = s_g' Om^-1 s_g; (d+2)/d is the fourth-moment factor of a d-variate normal, so equal normal clusters give about G; the value does not depend on how the candidates are written; at least d+1 so that the redrawn covariance matrix can be inverted (nu_min: the earlier, basis-dependent version of draft v10)
    return S,Sig,Om,n,df
class Prob:
    def __init__(s,Sig,Om,J,k,g):
        s.J,s.k,s.g=J,k,g; s.Sig,s.Om=Sig,Om; L=np.linalg.cholesky((Om+Om.T)/2); s.L=L; s.B=[]; s.Li=np.linalg.inv(L)
        for j in range(J):
            A=s.Li@Sig[:,j*k:(j+1)*k]; q,r=np.linalg.qr(A); s.B.append((q,np.linalg.inv(r)))        # whitened design: x=Li S ~ N(A_j d, I)
        s.se=[float(np.linalg.norm(b[1].T@g)) for b in s.B]                                          # s.e. of g'd_j
        G=np.tile(g,J); Si=np.linalg.inv(Sig); s.a=Si.T@G; s.seA=float((s.a@Om@s.a)**.5)
        s.F=[s.L[j*k:(j+1)*k].T@np.linalg.cholesky(np.linalg.inv(Sig[j*k:(j+1)*k,j*k:(j+1)*k])) for j in range(J)]   # x -> chol(Sjj^-1)'S_j
        s.o=[np.linalg.solve(Sig[j*k:(j+1)*k,j*k:(j+1)*k],g) for j in range(J)]; s.seo=np.array([float((a@Om[j*k:(j+1)*k,j*k:(j+1)*k]@a)**.5) for j,a in enumerate(s.o)])   # least-squares estimate of g'd_j and its robust s.e.
    def fit(s,x): return np.stack([((x@f)**2).sum(-1) for f in s.F],-1)                              # reduction in the residual sum of squares, x = whitened S (rows)
    def run(s,S,rng,B=999,boot=False,a1=A1):
        x=s.Li@S; Q=s.fit(x); k=s.k; est=np.array([a@S[j*k:(j+1)*k] for j,a in enumerate(s.o)]); J=s.J; pc=np.ones(J); pb=np.ones(J); E=rng.normal(size=(B,len(x)))
        for j in range(J):
            D=np.delete(Q,j).max()-Q[j]
            if D<=0: continue
            q=s.B[j][0]; m=q@(q.T@x); T=s.fit(m+E-(E@q)@q.T); pc[j]=(1+(np.delete(T,j,1).max(1)-T[:,j]>=D).sum())/(B+1)
            if boot: T=s.fit(m+E); pb[j]=(1+(np.delete(T,j,1).max(1)-T[:,j]>=D).sum())/(B+1)
        over=np.array([x@x-((x@q)**2).sum() for q,_ in s.B]); return dict(over=over,est=est,se=s.seo,Q=Q,pc=pc,pb=pb,all=(s.a@S,s.seA))
def intervals(r,n,z=Z95,zc=ZC,a1=A1,nu=None):
    if nu: from scipy.stats import t as _t; z=_t.ppf(.975,nu); zc=_t.ppf(1-A2/2,nu)                 # few clusters: Student quantiles with nu degrees of freedom
    e,se=r['est'],r['se']; h=lambda k,z:(min(e[k]-z*se[k]),max(e[k]+z*se[k])); b=[int(r['Q'].argmax())]; J=list(range(len(e))); kc=[j for j in J if r['pc'][j]>a1]; kb=[j for j in J if r['pb'][j]>a1]; a,sa=r['all']
    o=dict(best=h(b,z),envelope=h(J,z),boot=h(kb,zc),cond=h(kc,zc),allW=(a-z*sa,a+z*sa)); return {k:np.array(v)/n**.5 for k,v in o.items()},kc,kb
