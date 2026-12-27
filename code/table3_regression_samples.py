from common import *
import numpy as np,sys,time; from scipy.stats import norm; from joblib import Parallel,delayed; from calib import Cal; from wlib import stats,Prob,intervals
z95=norm.ppf(.975)
def rn(w): return w/w.sum(1,keepdims=True)
def knn(P,m):
    D=((P[:,None]-P)**2).sum(2)**.5; np.fill_diagonal(D,np.inf); W=np.zeros(D.shape); i=np.argsort(D,1)[:,:m]; np.put_along_axis(W,i,1.,1); return rn(W)
def inv(P,m,a=1):
    D=((P[:,None]-P)**2).sum(2)**.5; np.fill_diagonal(D,np.inf); W=np.zeros(D.shape); i=np.argsort(D,1)[:,:m]; np.put_along_axis(W,i,1/np.take_along_axis(D,i,1)**a,1); return rn(W)
def layout(kind,n):
    g=np.random.default_rng([99,n]); P=g.random((n,2)); W10=knn(P,10)
    if kind=='near': return [knn(P,4),W10,inv(P,15)],W10
    if kind=='nets': return [knn(g.random((n,2)),5) for _ in range(3)],None
    if kind=='out6': return [knn(P,4),W10,inv(P,15),knn(P,6)],W10
    if kind=='out20': return [knn(P,4),knn(P,6),inv(P,15,2),knn(P,20)],W10
def one(s,kind,n,p,h,err,cov,meth):
    Ws,Wx=layout(kind,n); g=np.random.default_rng([5,s,n,p,int(h*10)]); X=g.normal(size=(n,p)); X=X if Wx is None else X+.5*Wx@X; J=3; tr=0 if len(Ws)==3 else 3; Z=np.c_[np.ones(n),X]; V=[w@X for w in Ws]
    Q=np.linalg.qr(np.c_[Z,V[tr][:,1:]])[0]; v=V[tr][:,0]; v=v-Q@(Q.T@v); th=h/np.linalg.norm(v); b=np.full(p,.5); b[0]=1; u=g.normal(size=n) if err=='n' else g.normal(size=n)*np.sqrt(.5+.5*X[:,0]**2/X[:,0].var()); y=X@b+th*V[tr][:,0]+u
    S,Sig,Om,n,df=stats(y,Z,V[:J],cov); e1=np.eye(p)[0]; P=Prob(Sig,Om,J,p,e1); R=P.run(S,g,299,'boot' in meth); I,kc,kb=intervals(R,n); C=Cal([P.Li@Sig[:,j*p:(j+1)*p] for j in range(J)],e1)
    a,b_,_,pc=C.interval(P.Li@S,g,299); I['cal']=np.array([a,b_])/n**.5
    if tr==0: I['known']=np.array([R['est'][0]-z95*R['se'][0],R['est'][0]+z95*R['se'][0]])/n**.5
    else: I['known']=I['best']
    kn=I['known'][1]-I['known'][0]; o=[]
    for m in('best','envelope','boot','cond','allW','cal','known'): o+=[I[m][0]<=th<=I[m][1],(I[m][1]-I[m][0])]
    return o+[0 not in kb,0 not in kc,pc>1,min(R['over'])]
D=[('near',300,2,h,'n','iid',1000) for h in(0,1,2,4,8)]+[('near',100,2,2,'n','iid',1000),('near',900,2,2,'n','iid',1000),('near',300,2,2,'h','hc',1000),('nets',300,2,0,'n','iid',1000),('nets',300,2,2,'n','iid',1000),('nets',300,2,6,'n','iid',1000),('near',300,12,2,'n','iid',1000),('nets',300,12,2,'n','iid',1000),('nets',300,30,0,'n','iid',1000),('nets',300,30,2,'n','iid',1000),('nets',900,30,2,'n','iid',1000),('near',300,30,2,'n','iid',1000),('out6',300,2,4,'n','iid',1000),('out6',900,2,12,'n','iid',1000),('out20',900,2,12,'n','iid',1000)]
if __name__=='__main__':
    print('kind n p h err | cov/len: best envelope boot cond allW cal known | rej W0 boot cond | holes')
    for d in D:
        t=time.time(); O=np.array(Parallel(1)(delayed(one)(s,*d[:6],('boot',)) for s in range(reps(d[6]))),float); m=O.mean(0); L=m[13]; print(*d,'|',' '.join('%.1f/%.2f'%(100*m[2*i],m[2*i+1]/L) for i in range(7)),'| %.1f %.1f | %.2f'%(100*m[14],100*m[15],m[16]),'%.0fs'%(time.time()-t),flush=True)
