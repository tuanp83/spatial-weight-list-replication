# Degrees of freedom from the design in the panel design on the 46 U.S. states (Table S6): same draws as section45_real_lattices.panel, only nu is computed. One process.
import numpy as np
from section45_real_lattices import lattice, T
from vietnam import year_fe, proj_fe
from wlib import stats, LAST
Ws = lattice('states'); G = len(Ws[0]); nus = []
for s in range(50):
    g = np.random.default_rng([22, s, G, 0]); x = g.normal(size=(G, T)); x = x + .5 * Ws[1] @ x + g.normal(size=(G, 1)); sc = np.exp(.75 * g.normal(size=(G, 1))); e = g.normal(size=(G, T))
    for t in range(1, T): e[:, t] = .5 * e[:, t - 1] + np.sqrt(.75) * e[:, t]
    y = .5 * x + sc * e; gg = np.repeat(np.arange(G), T); v = lambda a: year_fe(a).ravel()
    stats(v(y), np.column_stack([v(x)]), [np.column_stack([v(w @ x)]) for w in Ws], 'cr2', gg, Pfe=proj_fe(year_fe, year_fe(y).shape)); nus.append(LAST['nu_design'])
print('46 bang, 5 thoi ky: nu tu thiet ke, trung vi %d, nho nhat %d, lon nhat %d (50 mau); so ung vien J = %d' % (np.median(nus), min(nus), max(nus), len(Ws)))
