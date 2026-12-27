# Long-run length: h = 16 and 30
from common import *
import table3_regression_samples as mc,numpy as np; from joblib import Parallel,delayed
for d in(('near',300,2,16,'n','iid',400),('near',300,2,30,'n','iid',400),('near',300,12,30,'n','iid',200),('nets',300,12,16,'n','iid',200)):
    O=np.array(Parallel(1)(delayed(mc.one)(s,*d[:6],('boot',)) for s in range(reps(d[6]))),float); m=O.mean(0); print(*d,'|',' '.join('%.1f/%.3f'%(100*m[2*i],m[2*i+1]/m[13]) for i in range(7)),flush=True)
