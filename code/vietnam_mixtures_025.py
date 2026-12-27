# List augmented with mixtures up to theta = 0.25 for the first two columns of Table 7 (same set-up and seed as table4_vietnam.py,
# few-cluster version with degrees of freedom from the design). The calibrated-averaging interval it prints must equal Table 7 (check). One process.
from vietnam import *
kw = dict(cov='cr2', nu='design')
k = [i for i, a in enumerate(Y) if a not in (2020, 2021)]
for name, yy, xs in (('column 1: region-by-year effects', y, [x]), ('column 2: without 2020-2021', y[:, k], [x[:, k]])):
    I, R, n, own = infer(yy, xs, list(W.values()), region_fe, np.random.default_rng(1), reps(4999), 121, etas=(.25,), **kw)
    print(f'## {name} (n = {n}, nu {R["nu"]})')
    print('   calibrated averaging', np.round(I['calibrated'], 3).tolist(), '| mix 0.25', np.round(I['mix 0.25'], 3).tolist(),
          '| length ratio mix 0.25 / calibrated %.2f' % ((I['mix 0.25'][1] - I['mix 0.25'][0]) / (I['calibrated'][1] - I['calibrated'][0])), flush=True)
