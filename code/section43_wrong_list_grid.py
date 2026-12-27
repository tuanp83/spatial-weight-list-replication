# Wrong-list design 'out6' (true matrix: 6 nearest neighbors, not in the list {4 nearest, 10 nearest, inverse distance over
# the 15 nearest}). Coverage and length of the procedures, power of the specification test, conditional coverage when the test
# does not reject, and lists augmented with mixtures C_theta (Table 3). Usage: python section43_wrong_list_grid.py n h reps thetas. One process.
import sys,time,numpy as np
from scipy.stats import chi2,norm
import table3_regression_samples as t3
from wlib import stats,Prob,intervals
from calib import Cal,mixture_list
z95=norm.ppf(.975)
def one(s,n,h,thetas,p=2):
    Ws,Wx=t3.layout('out6',n); g=np.random.default_rng([5,s,n,p,int(h*10)]); X=g.normal(size=(n,p)); X=X+.5*Wx@X; J=3; tr=3; Z=np.c_[np.ones(n),X]; V=[w@X for w in Ws]
    Q=np.linalg.qr(np.c_[Z,V[tr][:,1:]])[0]; v=V[tr][:,0]; v=v-Q@(Q.T@v); th=h/np.linalg.norm(v); b=np.full(p,.5); b[0]=1; u=g.normal(size=n); y=X@b+th*V[tr][:,0]+u
    S,Sig,Om,n,df=stats(y,Z,V[:J],'iid'); e1=np.eye(p)[0]; P=Prob(Sig,Om,J,p,e1); R=P.run(S,g,299); I,kc,kb=intervals(R,n); As=[P.Li@Sig[:,j*p:(j+1)*p] for j in range(J)]; xw=P.Li@S
    a,b_,_,pc=Cal(As,e1).interval(xw,g,299); I['cal']=np.array([a,b_])/n**.5; o={'cal_pieces':pc}
    for t in thetas: a,b_,_,pc=Cal(mixture_list(As,t),e1).interval(xw,g,299); I[f'mix{t}']=np.array([a,b_])/n**.5; o[f'mix{t}_pieces']=pc
    S1,Sig1,Om1,_,_=stats(y,Z,[V[tr]],'iid'); est=np.linalg.solve(Sig1,S1)[0]; Vi=np.linalg.inv(Sig1); se=float(np.sqrt((Vi@Om1@Vi)[0,0])); I['known']=np.array([est-z95*se,est+z95*se])/n**.5
    for m,q in I.items(): o[m+'_cov']=float(q[0]<=th<=q[1]); o[m+'_len']=float(q[1]-q[0])
    o['spec_min']=float(min(R['over'])); return o
if __name__=='__main__':
    n=int(sys.argv[1]); h=float(sys.argv[2]); N=int(sys.argv[3]); thetas=tuple(float(a) for a in sys.argv[4].split(',')) if len(sys.argv)>4 and sys.argv[4] else ()
    t=time.time(); O=[one(s,n,h,thetas) for s in range(N)]; keys=[k for k in O[0] if k.endswith('_cov')]; M={k:np.array([o[k] for o in O]) for k in O[0]}
    p=chi2.sf(M['spec_min'],4); kn=M['known_len'].mean()
    print(f'out6 n={n} h={h:g} samples={N} thetas={thetas} time={time.time()-t:.0f}s')
    print('  coverage (%) / mean length relative to known W:','  '.join('%s %.1f/%.2f'%(k[:-4],100*M[k].mean(),M[k[:-4]+'_len'].mean()/kn) for k in keys))
    print('  empty sets (pieces=0):',{k:int((M[k]==0).sum()) for k in M if k.endswith('_pieces')},' sets with holes (pieces>1):',{k:int((M[k]>1).sum()) for k in M if k.endswith('_pieces')})
    for a in (.05,.01):
        keep=p>=a; print('  spec test at %.0f%%: rejects every candidate in %.1f%% of samples; among the %d samples not rejected, coverage (%%):'%(100*a,100*(1-keep.mean()),keep.sum()),'  '.join('%s %.1f'%(k[:-4],100*M[k][keep].mean()) if keep.any() else '' for k in keys))
    sys.stdout.flush()
