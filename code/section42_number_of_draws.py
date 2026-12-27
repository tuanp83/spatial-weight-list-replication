# Excess length with 299 and 4,999 draws
from common import *
import table3_regression_samples as mc,numpy as np; from calib import Cal; from wlib import *
Ws,Wx=mc.layout('near',300); n,p=300,2
for h in (4,16):
  out={B:[] for B in(299,4999)}
  for s in range(reps(160)):
    g=np.random.default_rng([5,s,n,p,h*10]); X=g.normal(size=(n,p)); X=X+.5*Wx@X; Z=np.c_[np.ones(n),X]; V=[w@X for w in Ws]; Q=np.linalg.qr(np.c_[Z,V[0][:,1:]])[0]; v=V[0][:,0]; v=v-Q@(Q.T@v); y=X@[1,.5]+h/np.linalg.norm(v)*V[0][:,0]+g.normal(size=n)
    S,Sig,Om,_,_=stats(y,Z,V); e=np.eye(p)[0]; P=Prob(Sig,Om,3,p,e); C=Cal([P.Li@Sig[:,j*p:(j+1)*p] for j in range(3)],e)
    for B in out: a,b,_,_=C.interval(P.Li@S,g,B,121 if B>999 else 41); out[B].append((b-a)/(2*Z95*P.seo[0]))
  print(h,{B:float(np.mean(q).round(3)) for B,q in out.items()},flush=True)
