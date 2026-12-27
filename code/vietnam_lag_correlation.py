# Smallest correlation between the spatial lags (after removing province and region-by-year effects) for the list of four matrices (Table 7)
# and the list of seven matrices (Table S5), same covariate as the first column. One process.
import numpy as np
from vietnam import W, W7, x, region_fe
for name, Ws in (('bon ma tran', W), ('bay ma tran', W7)):
    L = np.column_stack([region_fe(w @ x).ravel() for w in Ws.values()]); c = np.corrcoef(L.T); k = len(Ws)
    print('%s | tuong quan nho nhat %.2f, lon nhat %.2f' % (name, c[np.triu_indices(k, 1)].min(), c[np.triu_indices(k, 1)].max()), flush=True)
