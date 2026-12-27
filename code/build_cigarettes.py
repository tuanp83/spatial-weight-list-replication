# Builds data/cigarettes.npz. Usage: python build_cigarettes.py us_states.rda Cigar.rda  (from the R packages spData and plm)
import sys
from common import *
import rdata, numpy as np, pandas as pd, warnings, pyreadr; warnings.filterwarnings('ignore')
from shapely.geometry import MultiPolygon, Polygon
d=rdata.conversion.convert(rdata.parser.parse_file(sys.argv[1]),default_encoding='utf8')['us_states']
P={n:MultiPolygon([Polygon(q[0]) for q in g]).buffer(0) for n,g in zip(d.NAME,d.geometry)}
A="Alabama,Alaska,Arizona,Arkansas,California,Colorado,Connecticut,Delaware,District of Columbia,Florida,Georgia,Hawaii,Idaho,Illinois,Indiana,Iowa,Kansas,Kentucky,Louisiana,Maine,Maryland,Massachusetts,Michigan,Minnesota,Mississippi,Missouri,Montana,Nebraska,Nevada,New Hampshire,New Jersey,New Mexico,New York,North Carolina,North Dakota,Ohio,Oklahoma,Oregon,Pennsylvania,Rhode Island,South Carolina,South Dakota,Tennessee,Texas,Utah,Vermont,Virginia,Washington,West Virginia,Wisconsin,Wyoming".split(',')
c=pyreadr.read_r(sys.argv[2])['Cigar']; ids=[int(i) for i in c.state.unique()]; nm=[A[i-1] for i in ids]; assert all(n in P for n in nm); print(len(nm),'missing',sorted(set(P)-set(nm)))
g=[P[n] for n in nm]; N=len(g); xy=np.array([[q.centroid.x,q.centroid.y] for q in g]); R=np.radians(xy); la=R[:,1]; lo=R[:,0]
h=np.sin((la[:,None]-la)/2)**2+np.cos(la)[:,None]*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2; D=2*3959*np.arcsin(np.sqrt(h)); np.fill_diagonal(D,np.inf)
C=np.zeros((N,N))
for i in range(N):
    for j in range(i):
        z=g[i].buffer(.02).intersection(g[j].buffer(.02)).area; C[i,j]=C[j,i]=z>.0045   # corner contacts have area about 0.0016-0.003
print('neighbours',C.sum(1).astype(int).tolist()); print([ (nm[i],[nm[j] for j in np.where(C[i])[0]]) for i in (nm.index('Utah'),nm.index('Arizona'),nm.index('Rhode Island'),nm.index('Michigan'),nm.index('District of Columbia'),nm.index('Washington'),nm.index('Tennessee'),nm.index('Maine'),nm.index('Delaware'))])
K=np.zeros((N,N)); 
for i in range(N): K[i,np.argsort(D[i])[:5]]=1
rn=lambda w:w/w.sum(1,keepdims=True); W={'cont':rn(C),'knn5':rn(K),'d1':rn(1/D),'d2':rn(1/D**2),'d3':rn(1/D**3)}
y=np.log(c.sales.values.reshape(N,30)); p=np.log((c.price/c.cpi).values.reshape(N,30)); m=np.log((c.ndi/c.cpi).values.reshape(N,30)); np.savez(DATA+'cigarettes.npz',y=y,p=p,m=m,names=nm,xy=xy,**W)
