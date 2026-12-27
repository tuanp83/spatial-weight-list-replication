# -*- coding: utf-8 -*-
"""Effect on a bordering province when one province improves its governance score by one standard deviation.
Under candidate j, the effect on province i of a change in province l is (W_j)_{il} * psi. Averaging over bordering pairs (i, l)
gives wbar_j * psi. The union over j of wbar_j times the conventional interval of candidate j has coverage at least 95% (same argument
as the envelope). The conventional interval of each matrix (few-cluster corrected) is read from results/table4.txt. One process."""
import ast, re, os
import numpy as np
import vietnam as V

HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
txt = open(os.environ.get('T4', HERE + '../results/table4.txt')).read().split('## ')
def conv(start):
    b = [s for s in txt if s.startswith(start)][0]
    return ast.literal_eval(re.search(r'conventional interval for each matrix (\{.*?\})', b).group(1))

P = V.C > 0
print('so cap (i, l) giap ranh, co thu tu:', int(P.sum()), '| so tinh giap ranh trung binh %.2f (nho nhat %d, lon nhat %d)' % (P.sum(1).mean(), P.sum(1).min(), P.sum(1).max()))
wbar = {k: float(W[P].mean()) for k, W in V.W.items()}
print('trong so trung binh tren cac cap giap ranh:', {k: round(v, 4) for k, v in wbar.items()})
for col in ('column 1', 'column 2'):
    ci = conv(col); lo, hi = [], []
    for k in V.W:
        a, b = ci[k]; lo.append(wbar[k] * a); hi.append(wbar[k] * b)
        print('  %s | %-10s khoang psi [%.3f; %.3f] -> tinh giap ranh [%.4f; %.4f]' % (col, k, a, b, wbar[k] * a, wbar[k] * b))
    print('%s | hop theo ung vien: [%.4f; %.4f]' % (col, min(lo), max(hi)))
