# Builds data/nuts2.npz from the NUTS-2 regions (version 2021, scale 1:20 million, projection EPSG:3035) of Eurostat/GISCO, as distributed in
# https://github.com/eurostat/Nuts2json (file pub/v2/2021/3035/20M/nutsrg_2.json; (c) EuroGeographics for the administrative boundaries).
# Kept: regions that touch at least one other region (islands and overseas regions drop out) and belong to the largest connected block. Usage: python build_nuts2.py path/to/nutsrg_2.json
import json,sys,numpy as np
from shapely.geometry import shape
from shapely.strtree import STRtree
from scipy.sparse.csgraph import connected_components
F=json.load(open(sys.argv[1]))['features']; ids=[f['properties']['id'] for f in F]; G=[shape(f['geometry']).buffer(0) for f in F]; n=len(G); B=[g.buffer(2000) for g in G]      # coordinates in meters; a 2 km buffer closes the gaps left by the generalization
C=np.zeros((n,n)); T=STRtree(B)
for i in range(n):
    for j in T.query(B[i]):
        if i!=j and B[i].intersects(B[j]): C[i,j]=C[j,i]=1
lab=connected_components(C)[1]; big=np.bincount(lab).argmax(); k=np.where((lab==big)&(C.sum(1)>0))[0]
xy=np.array([[G[i].centroid.x,G[i].centroid.y] for i in k])/1000      # km
np.savez_compressed(sys.argv[2],ids=np.array([ids[i] for i in k]),xy=xy,cont=C[np.ix_(k,k)].astype(np.int8))
print(len(k),'regions; neighbors per region: mean %.1f, max %d'%(C[np.ix_(k,k)].sum(1).mean(),C[np.ix_(k,k)].sum(1).max()),'| extent',xy.min(0).round(0),xy.max(0).round(0),'| dropped',sorted(set(ids)-set(ids[i] for i in k)))
