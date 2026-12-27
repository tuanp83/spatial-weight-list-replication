# Smallest correlation between the spatial lags (after removing unit and period effects) in the design of Table S4,
# same draws of locations and covariates as section52_number_of_clusters.py (h = 0). 200 maps per G. One process.
import numpy as np
from vietnam import year_fe
T = 6
def mats(xy):      # chep tu section52_number_of_clusters.py (tep do khong co khoi __main__, nhap vao se chay ca mo phong)
    d=np.linalg.norm(xy[:,None]-xy[None],axis=2); np.fill_diagonal(d,np.inf); o=np.argsort(d,1); rn=lambda A:A/A.sum(1,keepdims=True); G=len(xy)
    kn=lambda k:rn(np.array([np.isin(np.arange(G),o[i,:k]).astype(float) for i in range(G)])); w3=np.array([np.where(np.isin(np.arange(G),o[i,:15]),1/d[i],0) for i in range(G)]); return [kn(4),kn(10),rn(w3)]
for G in (20, 40, 80, 160):
    mn = []
    for s in range(200):
        g = np.random.default_rng([7, s, G, 0]); xy = g.uniform(size=(G, 2)); Ws = mats(xy); x = g.normal(size=(G, T)); x = x + .5 * Ws[1] @ x; x = x + g.normal(size=(G, 1))
        L = np.column_stack([year_fe(w @ x).ravel() for w in Ws]); c = np.corrcoef(L.T); mn.append(c[np.triu_indices(3, 1)].min())
    print('G %d | tuong quan nho nhat giua cac tre: trung vi %.2f, khoang 10-90%% [%.2f; %.2f]' % (G, np.median(mn), *np.percentile(mn, [10, 90])), flush=True)
