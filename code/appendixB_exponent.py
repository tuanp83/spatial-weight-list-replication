# Appendix B: the parametric alternative on the cigarette panel. W(g) = 1/d^g, row-normalized, with the exponent g estimated by nonlinear least squares on a grid (first differences, year effects, state weights as in table5_cigarettes.py, taken from the list of six exponents).
# Reported: the estimate of g and its profile confidence set; the spillover of price at the estimated g with the conventional interval that treats g as known;
# the union of the conventional 95.96% intervals over the 99% confidence set for g (the continuous counterpart of test and keep); and calibrated averaging on the six-exponent list for comparison.
import numpy as np; from cigdata import *; from table5_cigarettes import *
from scipy.stats import chi2,norm
GR=np.round(np.arange(.5,8.01,.05),2)                                                                    # below 0.5 the lag is close to the national average, which the year effects absorb
def dist(k):
    xy=z['xy'][k]; R=np.radians(xy); la=R[:,1]; lo=R[:,0]; h=np.sin((la[:,None]-la)/2)**2+np.cos(la)[:,None]*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2; D=2*3959*np.arcsin(np.sqrt(h)); np.fill_diagonal(D,np.inf); return D
for dr in((),('District of Columbia',)):
    k=data(dr); y=z['y'][k]; p,m=z['p'][k],z['m'][k]; D=dist(k); W=lambda g:(1/D**g)/(1/D**g).sum(1,keepdims=True)
    rs=fit(y,p,m,[(W(g)@p,W(g)@m) for g in(.5,1,2,3,4,5)]); r,s=rs; out=[]
    for g in GR:
        Z,Vs=design(p,m,[(W(g)@p,W(g)@m)],r,s); Z=Z[:,y.shape[0]:]; A=np.c_[Z,Vs[0]]; yy=trans(y,r,s); b=np.linalg.lstsq(A,yy,rcond=None)[0]; u=yy-A@b; n=len(yy); V=np.linalg.inv(A.T@A)*(u@u)/(n-A.shape[1]); i=Z.shape[1]; out.append((u@u,b[i],V[i,i]**.5))
    rss,est,se=np.array(out).T; j=rss.argmin(); lr=n*np.log(rss/rss[j]); Z0=design(p,m,[(W(1.)@p,W(1.)@m)],r,s)[0][:,y.shape[0]:]; u0=yy-Z0@np.linalg.lstsq(Z0,yy,rcond=None)[0]
    c95=GR[lr<=chi2.ppf(.95,1)]; k99=lr<=chi2.ppf(.99,1); zc=norm.ppf(1-(1-.95/.99)/2)
    print('without D.C.' if dr else 'all units','| exponent: estimate %.2f, 95%% profile set %.2f to %.2f (grid %.1f to %.1f), share of the grid in the 99%% set %.2f'%(GR[j],c95.min(),c95.max(),GR[0],GR[-1],k99.mean()))
    print('   likelihood-ratio statistic for no spillover at all against the best exponent (2 coefficients and the exponent): %.1f'%(n*np.log(u0@u0/rss[j])))
    print('   price spillover at the estimated exponent %.3f (%.3f), conventional interval [%.3f, %.3f]; union over the 99%% set for the exponent [%.3f, %.3f]'%(est[j],se[j],est[j]-1.96*se[j],est[j]+1.96*se[j],(est-zc*se)[k99].min(),(est+zc*se)[k99].max()))
    print('   price spillover along the grid: exponent',GR[::30].tolist(),'estimate',est[::30].round(3).tolist(),'std. err.',se[::30].round(3).tolist(),flush=True)
