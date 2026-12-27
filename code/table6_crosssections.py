# Table 6: six cross-sections (spData), six candidate matrices
from common import *
import numpy as np; from wlib import stats,Prob as PG,intervals; from calib import Cal; from scipy.stats import chi2; import scipy.sparse as sp
def rown(W): W=sp.csr_matrix(W); s=np.asarray(W.sum(1)).ravel(); return sp.diags(1/s)@W
def cand(xy,names):
    n=len(xy); D=np.sqrt(((xy[:,None].astype(np.float32)-xy[None].astype(np.float32))**2).sum(-1)).astype(float); np.fill_diagonal(D,np.inf); nn=np.sort(D,1)[:,0]; D=np.maximum(D,.1*np.median(nn[nn>0])); np.fill_diagonal(D,np.inf); o=np.argsort(D,1); I=np.arange(n)[:,None]; out={}
    d15=D[np.arange(n),o[:,14]]
    for m in names:
        if m[:3]=='knn': k=int(m[3:]); W=np.zeros((n,n)); W[I,o[:,:k]]=1
        else:  # inverse distance (power q) within the radius of the 15th neighbour
            q=float(m[3:] or 1); W=np.zeros((n,n)); W[I,o[:,:15]]=1/D[I,o[:,:15]]**q
        out[m]=rown(W)
    return out
C=['knn4','knn6','knn8','knn10','inv1','inv2']; z=np.load(DATA+'crosssections.npz'); S={str(z[f'{i}_name']):(z[f'{i}_xy'],z[f'{i}_y'],dict(zip(z[f'{i}_vars'],z[f'{i}_X'].T))) for i in range(6)}
tot=np.zeros(6,int); rng=np.random.default_rng(1)
for nm,(xy,y,Xd) in S.items():
    X=np.column_stack([np.asarray(v,float) for v in Xd.values()]); X=(X-X.mean(0))/X.std(0); y=np.asarray(y,float).ravel(); y=(y-y.mean())/y.std(); Ws=cand(xy,C); n,p=X.shape; V=[np.asarray(Ws[c]@X) for c in C]; s_,Sig,Om,n,df=stats(y,np.c_[np.ones(n),X],V,'iid'); c=np.zeros(6,int); names=list(Xd); L=[]
    for i in range(p):
        P=PG(Sig,Om,6,p,np.eye(p)[i]); R=P.run(s_,rng,1999); I,kc,_=intervals(R,n); q=Cal([P.Li@Sig[:,j*p:(j+1)*p] for j in range(6)],np.eye(p)[i]); a,b,_,pc=q.interval(P.Li@s_,rng,1999,81); I['cal']=np.array([a,b])/n**.5; sg=lambda v:int(v[0]>0 or v[1]<0); anyw=int((abs(R['est']/R['se'])>1.96).any()); r=[sg(I['best']),anyw,sg(I['cal']),sg(I['allW']),sg(I['envelope']),sg(I['cond'])]; c+=r; L.append((names[i],{k:I[k].round(3).tolist() for k in('best','cal','allW')},r))
    tot+=c; print(nm,n,p,'best',C[int(R['Q'].argmax())],'kept',len(kc),'overid p',chi2.sf(R['over'],5*p).round(3),'signif best/any/calibrated/allW/envelope/testkeep',c); [print('   ',*l) for l in L if l[2][0]!=l[2][2]]
print('total',tot)
