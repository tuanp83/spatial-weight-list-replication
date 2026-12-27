"""Cigarette panel (46 states, 1963-1992) and its candidate matrices."""
from common import *
import numpy as np; from wlib import *; z=np.load(DATA+'cigarettes.npz'); names=list(z['names'])
def data(drop=()):
    k=[i for i in range(46) if names[i] not in drop]; return k
def mats(k):
    xy=z['xy'][k]; R=np.radians(xy); la=R[:,1]; lo=R[:,0]; h=np.sin((la[:,None]-la)/2)**2+np.cos(la)[:,None]*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2; D=2*3959*np.arcsin(np.sqrt(h)); np.fill_diagonal(D,np.inf); N=len(k); rn=lambda w:w/w.sum(1,keepdims=True); C=(z['cont'][np.ix_(k,k)]>0)*1.; K=np.zeros((N,N))
    for i in range(N): K[i,np.argsort(D[i])[:5]]=1
    g=2.938; w=1/D**g; return {'contiguity':rn(C),'5 nearest':rn(K),'1/d':rn(1/D),'1/d^2':rn(1/D**2),'1/d^2.94':rn(w),'1/d^2.94, not row-norm.':w*N/w.sum()}
