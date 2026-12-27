# Appendix B, two further lists for the cigarette panel (first differences, as in table5_cigarettes.py).
# (i) The four row-normalized matrices plus the matrix 1/d^2.94 divided by ONE number, scaled so that its average row sum is one (Section 2.1 allows this).
# (ii) A list of distance-decay exponents, 1/d^g with g = 0.5, 1, 2, 3, 4, 5, row-normalized: the discrete counterpart of estimating the exponent.
import numpy as np; from cigdata import *; from table5_cigarettes import *; from scipy.stats import chi2
def dist(k):
    xy=z['xy'][k]; R=np.radians(xy); la=R[:,1]; lo=R[:,0]; h=np.sin((la[:,None]-la)/2)**2+np.cos(la)[:,None]*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2; D=2*3959*np.arcsin(np.sqrt(h)); np.fill_diagonal(D,np.inf); return D
for dr in((),('District of Columbia',)):
    k=data(dr); y=z['y'][k]; p,m=z['p'][k],z['m'][k]; W=mats(k); D=dist(k); G=(.5,1,2,3,4,5)
    L1={a:W[a] for a in F+['1/d^2.94, not row-norm.']}; L2={'1/d^%g'%g:(1/D**g)/(1/D**g).sum(1,keepdims=True) for g in G}
    for nm,L in(('four row-normalized matrices and 1/d^2.94 with one scale',L1),('exponents',L2)):
        VV=[(w@p,w@m) for w in L.values()]; I,R,n,r,s,pc=infer(y,p,m,VV,np.random.default_rng(1),4999,121,0)
        print('without D.C.' if dr else 'all units','|',nm,'| row sums of the candidates: max/mean',[round(float(w.sum(1).max()/w.sum(1).mean()),1) for w in L.values()]); print('   estimates',dict(zip(L,(R['est']/n**.5).round(3).tolist())),'std. err.',(R['se']/n**.5).round(3).tolist(),'best fit:',list(L)[int(R['Q'].argmax())])
        print('   intervals',{a:b.round(3).tolist() for a,b in I.items() if a!='boot'},'specification test p',chi2.sf(R['over'],2*len(L)-2).round(3).tolist(),flush=True)
