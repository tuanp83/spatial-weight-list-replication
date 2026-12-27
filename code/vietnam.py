"""Vietnamese panel: 63 provinces, 2016-2024. Data, candidate matrices, fixed effects and one call that returns all intervals."""
from common import *
import json,numpy as np,pandas as pd
from shapely.geometry import shape; from shapely.ops import unary_union
from scipy.stats import chi2
from wlib import *; from calib import Cal,mixture_list
D=pd.read_csv(DATA+'provinces_panel.csv'); prov=sorted(D.id.unique()); N=63
G={k:unary_union([shape(s).buffer(0) for s in v]) for k,v in json.load(open(DATA+'provinces_geometry.json')).items()}; c=np.array([[G[p].centroid.x,G[p].centroid.y] for p in prov]); r=np.pi/180
def dist(a,b): h=np.sin((b[1]-a[1])*r/2)**2+np.cos(a[1]*r)*np.cos(b[1]*r)*np.sin((b[0]-a[0])*r/2)**2; return 2*6371*np.arcsin(h**.5)
d=np.array([[dist(a,b) for b in c] for a in c]); np.fill_diagonal(d,np.inf)
C=np.array([[float(i!=j and G[p].buffer(.02).intersects(G[q])) for j,q in enumerate(prov)] for i,p in enumerate(prov)])
rn=lambda A:A/A.sum(1,keepdims=True); kn=lambda k:np.array([(row<=np.sort(row)[k-1]).astype(float) for row in d])
W={'contiguity':rn(C),'5 nearest':rn(kn(5)),'1/d':rn(1/d),'1/d^2':rn(1/d**2)}
w2=(((C@C)>0)&(C==0)).astype(float); np.fill_diagonal(w2,0); W7={**W,'3 nearest':rn(kn(3)),'7 nearest':rn(kn(7)),'neighbors of neighbors':rn(C+w2)}
D['q']=D[[f'pci_{i}' for i in range(1,11)]].mean(axis=1); D['q']=D.groupby('year').q.transform(lambda a:(a-a.mean())/a.std())     # governance score, standardized within the year
pv=lambda col,ys:D.pivot(index='id',columns='year',values=col).loc[prov,ys].values.astype(float)
Y=list(range(2016,2025)); y=np.log(pv('firms_new',Y)/pv('pop',Y)); x=pv('q',[a-1 for a in Y])
REG={'Red River Delta':'ha-noi vinh-phuc bac-ninh quang-ninh hai-duong hai-phong hung-yen thai-binh ha-nam nam-dinh ninh-binh','Northern midlands and mountains':'ha-giang cao-bang bac-kan tuyen-quang lao-cai yen-bai thai-nguyen lang-son bac-giang phu-tho dien-bien lai-chau son-la hoa-binh','North Central and Central coast':'thanh-hoa nghe-an ha-tinh quang-binh quang-tri thua-thien-hue da-nang quang-nam quang-ngai binh-dinh phu-yen khanh-hoa ninh-thuan binh-thuan','Central Highlands':'kon-tum gia-lai dak-lak dak-nong lam-dong','South East':'binh-phuoc tay-ninh binh-duong dong-nai ba-ria-vung-tau ho-chi-minh-city','Mekong River Delta':'long-an tien-giang ben-tre tra-vinh vinh-long dong-thap an-giang kien-giang can-tho hau-giang soc-trang bac-lieu ca-mau'}
rg={p:k for k,v in REG.items() for p in v.split()}; reg=np.array([rg[p] for p in prov])
def year_fe(a): return a-a.mean(1,keepdims=True)-a.mean(0)+a.mean()                      # province and year effects
def region_fe(a,reg=reg):                                                                # province and region-by-year effects
    o=a.copy()
    for g in sorted(set(reg)): o[reg==g]-=o[reg==g].mean(0)
    return o-o.mean(1,keepdims=True)
def diff_fe(a): b=a[:,1:]-a[:,:-1]; return b-b.mean(0)                                     # first differences and year effects
_post_diff=lambda b:b-b.mean(0)
POST={diff_fe:_post_diff}                                                                                    # what an effect removes after it has changed the shape of the data (first differences): used to build the projection on the absorbed effects
def proj_fe(fe,shape):
    post=POST.get(fe,fe); n=shape[0]*shape[1]; M=np.empty((n,n))
    for i in range(n): b=np.zeros(n); b[i]=1; M[:,i]=post(b.reshape(shape)).ravel()
    return np.eye(n)-M
def infer(yy,xs,Ws,fe,rng,B=4999,grid=121,extra=(),cov='cr2',nu='eff',etas=(),rows=None):
    """yy, xs: 63 x T arrays; own covariates xs and their lags through each matrix; covariance clustered by province. The first lag is the parameter of interest.
    cov='cr2', nu='eff': few-cluster version (default). cov='cl', nu=None: large-sample version. etas: also return the intervals that allow mixtures of the candidates up to these weights. rows: provinces kept as observations (all of them still count as neighbors)."""
    cut=(lambda a:a) if rows is None else (lambda a:a[rows]); T=fe(cut(yy)).shape[1]; G=len(cut(yy)); g=np.repeat(np.arange(G),T); v=lambda a:fe(cut(a)).ravel(); Z=np.column_stack([v(a) for a in list(xs)+list(extra)]); k=len(xs); Vs=[np.column_stack([v(w@a) for a in xs]) for w in Ws]
    S,Sig,Om,n,df=stats(v(yy),Z,Vs,cov,g,Pfe=proj_fe(fe,fe(cut(yy)).shape) if cov=='cr2' else None); nu=G-1 if nu=='G-1' else LAST['nu'] if nu=='eff' else LAST['nu_design'] if nu=='design' else nu
    e=np.eye(k)[0]; P=Prob(Sig,Om,len(Ws),k,e); R=P.run(S,rng,B); R['nu']=nu; I,_,_=intervals(R,n,nu=nu); I.pop('boot'); As=[P.Li@Sig[:,k*j:k*j+k] for j in range(len(Ws))]; C=Cal(As,e); xw=P.Li@S
    a,b,_,_=C.interval(xw,rng,B,grid,nu=nu); I['calibrated']=np.array([a,b])/n**.5; R['md']=(np.array([q[1]@xw*q[2] for q in C.P])/n**.5,np.array([q[2] for q in C.P])/n**.5)       # minimum-distance estimates used inside calibrated averaging, and their standard errors
    for eta in etas: a,b,_,_=Cal(mixture_list(As,eta),e).interval(xw,rng,B,grid,nu=nu); I[f'mix {eta}']=np.array([a,b])/n**.5
    own=[np.linalg.lstsq(np.c_[Z,u],v(yy),rcond=None)[0][0] for u in Vs]
    return I,R,n,own
def moran(e,w): return [float(e[:,t]@w@e[:,t]/(e[:,t]@e[:,t])) for t in range(e.shape[1])]
def residuals(fe): Z=np.column_stack([fe(a).ravel() for a in [x]+[w@x for w in W.values()]]); u=fe(y).ravel(); return (u-Z@np.linalg.lstsq(Z,u,rcond=None)[0]).reshape(N,-1)
