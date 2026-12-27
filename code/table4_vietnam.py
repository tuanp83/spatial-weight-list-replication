# Table 4 and the checks reported in Section 5.3. Default: few-cluster version of every interval (see vietnam.infer). CORR=0 gives the large-sample version of the earlier drafts.
import os
from vietnam import *
from scipy.stats import t as tdist
CORR=os.environ.get('CORR','1')=='1'; kw=dict(cov='cr2',nu=os.environ.get('NU','design')) if CORR else dict(cov='cl',nu=None)      # NU=eff: degrees of freedom from the residuals, as in draft v11
NAME=dict(best='best fit',envelope='envelope',cond='test and keep',allW='all matrices',calibrated='calibrated averaging')
def show(name,yy,xs,Ws=W,fe=region_fe,extra=(),etas=()):
    I,R,n,own=infer(yy,xs,list(Ws.values()),fe,np.random.default_rng(1),reps(4999),121,extra,etas=etas,**kw); J=len(Ws); print(f'## {name} (n = {n}, effective clusters {R["nu"]})'); f=lambda a:np.round(a,3).tolist()
    print('   least squares estimates',dict(zip(Ws,f(R['est']/n**.5)))); print('   std. err.',f(R['se']/n**.5),' own score',f(own),' best fit:',list(Ws)[int(R['Q'].argmax())]); print('   minimum-distance estimates',f(R['md'][0]),'std. err.',f(R['md'][1]))
    z=tdist.ppf(.975,R['nu']) if R['nu'] else Z95; print('   conventional interval for each matrix',{w:f([(e-z*q)/n**.5,(e+z*q)/n**.5]) for w,e,q in zip(Ws,R['est'],R['se'])})
    print('   intervals',{NAME.get(k,k):f(v) for k,v in I.items()}); print('   specification test, p-values',chi2.sf(R['over'],(J-1)*len(xs)).round(4).tolist(),flush=True); return I
print('few-cluster correction:',CORR)
k=[i for i,a in enumerate(Y) if a not in(2020,2021)]; g18=np.log(pv('grdp_pc',list(range(2018,2025)))); E=(.05,.1,.2)
show('column 1: region-by-year effects',y,[x],etas=E); show('column 2: without 2020-2021',y[:,k],[x[:,k]],etas=E); show('column 3: 2018-2024, GRDP control',y[:,2:],[x[:,2:]],extra=(g18,)); show('column 4: year effects',y,[x],fe=year_fe)
show('2018-2024 without the GRDP control',y[:,2:],[x[:,2:]]); show('index of the same year',y,[pv('q',Y)]); show('seven matrices',y,[x],W7); show('first differences, year effects',y,[x],fe=diff_fe)
for nm,fe in(('year effects',year_fe),('region-by-year effects',region_fe)): print("Moran's I of the residuals,",nm,dict(zip(Y,np.round(moran(residuals(fe),W['5 nearest']),2).tolist())))
print('s.d. of the spatial lags after removing the effects',{a:round(float(region_fe(w@x).std()),3) for a,w in W.items()})
Lg=np.column_stack([region_fe(w@x).ravel() for w in W.values()]); cc=np.corrcoef(Lg.T); print('correlations of the four spatial lags after removing the effects\n',cc.round(2),'smallest eigenvalue %.3f'%np.linalg.eigvalsh(cc).min())
# own coefficient with its clustered standard error, and a check of strict exogeneity: the score of the NEXT year should not matter (years 2016-2023, for which it exists)
def ols_cl(yv,X,G):
    b=np.linalg.lstsq(X,yv,rcond=None)[0]; u=yv-X@b; Xi=np.linalg.inv(X.T@X); s=np.array([X[G==i].T@u[G==i] for i in np.unique(G)]); V=Xi@(s.T@s)@Xi*len(s)/(len(s)-1); return b,np.sqrt(np.diag(V))
G=np.repeat(np.arange(63),9); v=lambda a:region_fe(a).ravel()
for nm,w in W.items(): b,s=ols_cl(v(y),np.c_[v(x),v(w@x)],G); print(f'own score with {nm}: %.3f (%.3f)'%(b[0],s[0]))
Y7=Y[:8]; lead=pv('q',[a+1 for a in Y7]); v7=lambda a:region_fe(a).ravel(); G7=np.repeat(np.arange(63),8)
for nm,w in W.items(): b,s=ols_cl(v7(y[:,:8]),np.c_[v7(x[:,:8]),v7(w@x[:,:8]),v7(lead),v7(w@lead)],G7); print(f'strict exogeneity, {nm}: next year own score %.3f (%.3f), next year neighbors %.3f (%.3f)'%(b[2],s[2],b[3],s[3]))
L=list(W.values()); out=[]
for i in range(63):      # leave out one province: its observations are dropped, but it still counts as a neighbor
    q=np.arange(63)!=i; I,R,n,_=infer(y,[x],L,lambda a,q=q:region_fe(a,reg[q]),np.random.default_rng(1),reps(999),61,rows=q,**kw); out.append(I['calibrated'])
out=np.array(out); print('leave one province out: lower end %.3f to %.3f, upper end %.3f to %.3f; zero excluded for'%(out[:,0].min(),out[:,0].max(),out[:,1].min(),out[:,1].max()),[prov[i] for i in range(63) if out[i,0]>0 or out[i,1]<0])
