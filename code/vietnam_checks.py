# Further checks for the Vietnam application: (1) three treatments of few clusters for the four columns of Table 7 and the lengths of the intervals
# (Table 8); (2) specification test in Hotelling-F form with degrees of freedom from the design; (3) lagged outcome, long difference,
# joint strict-exogeneity test with CR2 and F. One process.
from vietnam import *
from scipy.stats import t as tdist, f as fdist
f3=lambda a:np.round(np.asarray(a,float),3).tolist()
k=[i for i,a in enumerate(Y) if a not in(2020,2021)]; g18=np.log(pv('grdp_pc',list(range(2018,2025))))
COLS=[('cot 1: vung-nam',dict(yy=y,xs=[x])),('cot 2: khong 2020-2021',dict(yy=y[:,k],xs=[x[:,k]])),('cot 3: 2018-2024, GRDP',dict(yy=y[:,2:],xs=[x[:,2:]],extra=(g18,))),('cot 4: hieu ung nam',dict(yy=y,xs=[x],fe=year_fe))]
VER=[('khong hieu chinh',dict(cov='cl',nu=None)),('nu tu thiet ke',dict(cov='cr2',nu='design')),('nu tu phan du',dict(cov='cr2',nu='eff'))]
def spec(yy,xs,Ws,fe=region_fe,extra=()):
    """thong ke kiem dinh dac ta tung ung vien, p theo chi2 va theo Hotelling-F voi nu tu thiet ke (CR2)"""
    T=fe(yy).shape[1]; G=yy.shape[0]; g=np.repeat(np.arange(G),T); v=lambda a:fe(a).ravel(); Z=np.column_stack([v(a) for a in list(xs)+list(extra)]); kk=len(xs); Vs=[np.column_stack([v(w@a) for a in xs]) for w in Ws]
    S,Sig,Om,n,df=stats(v(yy),Z,Vs,'cr2',g,Pfe=proj_fe(fe,fe(yy).shape)); nu=LAST['nu_design']; P=Prob(Sig,Om,len(Ws),kk,np.eye(kk)[0]); R=P.run(S,np.random.default_rng(1),9); q=(len(Ws)-1)*kk
    T2=R['over']; F=(nu-q+1)/(nu*q)*T2; return dict(nu=nu,q=q,T2=f3(T2),p_chi2=np.round(chi2.sf(T2,q),4).tolist(),p_F=np.round(fdist.sf(F,q,nu-q+1),4).tolist())
print('### (1) ba phien ban cho bon cot (B = 4999, cung hat giong voi table4_vietnam.py; khoang "mix 0.1" lech nhe so voi Bang 7 vi thu tu dung so ngau nhien khac)')
for nm,c in COLS:
    for vn,kw in VER:
        etas=(0.1,) if nm.startswith('cot 1') or nm.startswith('cot 2') else ()
        I,R,n,own=infer(c['yy'],c['xs'],list(W.values()),c.get('fe',region_fe),np.random.default_rng(1),reps(4999),121,c.get('extra',()),etas=etas,**kw)
        L={a:round(float(b[1]-b[0]),3) for a,b in I.items()}
        print(f'## {nm} | {vn} | nu = {R["nu"]}, n = {n}'); print('   khoang',{a:f3(b) for a,b in I.items()}); print('   do dai',L,' TBHC/KB = %.2f, TBHC/HQG = %.2f'%(L['calibrated']/L['envelope'],L['calibrated']/L['allW']),flush=True)
print('\n### (2) kiem dinh dac ta, p theo chi2 va Hotelling-F (nu tu thiet ke)')
SP=[('cot 1',y,[x],W,region_fe,()),('cot 2',y[:,k],[x[:,k]],W,region_fe,()),('cot 3',y[:,2:],[x[:,2:]],W,region_fe,(g18,)),('cot 4',y,[x],W,year_fe,()),
    ('2018-2024 khong GRDP',y[:,2:],[x[:,2:]],W,region_fe,()),('chi so cung nam',y,[pv('q',Y)],W,region_fe,()),('bay ma tran',y,[x],W7,region_fe,()),('sai phan bac nhat',y,[x],W,diff_fe,())]
for nm,yy,xs,Ws,fe,ex in SP: print('  ',nm,spec(yy,xs,list(Ws.values()),fe,ex),flush=True)
print('\n### (3a) dac ta co tre bien ket qua (2017-2024, hieu ung tinh va vung-nam; thien lech Nickell voi T = 8)')
Y8=list(range(2017,2025)); i8=[Y.index(a) for a in Y8]; ylag=np.log(pv('firms_new',[a-1 for a in Y8])/pv('pop',[a-1 for a in Y8]))
for vn,kw in VER[1:2]:
    I,R,n,own=infer(y[:,i8],[x[:,i8]],list(W.values()),region_fe,np.random.default_rng(1),reps(4999),121,(ylag,),**kw); print(f'   {vn}, nu = {R["nu"]}, n = {n}'); print('   uoc luong',f3(R['est']/n**.5),'se',f3(R['se']/n**.5)); print('   khoang',{a:f3(b) for a,b in I.items()}); print('   dac ta',spec(y[:,i8],[x[:,i8]],list(W.values()),region_fe,(ylag,)),flush=True)
print('\n### (3b) sai phan dai 2016 -> 2024 (63 tinh, hieu ung vung, CR2 = HC2)')
def reg_only(a):
    o=a.copy()
    for g in sorted(set(reg)): o[reg==g]-=o[reg==g].mean(0)
    return o
yl=(y[:,-1]-y[:,0])[:,None]; xl=(x[:,-1]-x[:,0])[:,None]
for vn,kw in VER[1:2]:
    I,R,n,own=infer(yl,[xl],list(W.values()),reg_only,np.random.default_rng(1),reps(4999),121,**kw); print(f'   {vn}, nu = {R["nu"]}, n = {n}'); print('   uoc luong',f3(R['est']/n**.5),'se',f3(R['se']/n**.5)); print('   khoang',{a:f3(b) for a,b in I.items()}); print('   dac ta',spec(yl,[xl],list(W.values()),reg_only),flush=True)
print('\n### (3c) ngoai sinh chat, kiem dinh dong thoi diem nam sau cua chinh tinh va cac tinh khac (2016-2023, CR2, Hotelling-F, nu tu thiet ke)')
Y7=Y[:8]; lead=pv('q',[a+1 for a in Y7]); G7=np.repeat(np.arange(63),8)
for nm,w in W.items():
    v=lambda a:region_fe(a).ravel(); S,Sig,Om,n,df=stats(v(y[:,:8]),np.c_[v(x[:,:8]),v(w@x[:,:8])],[np.c_[v(lead),v(w@lead)]],'cr2',G7,Pfe=proj_fe(region_fe,(63,8))); nu=LAST['nu_design']; T2=float(S@np.linalg.solve(Om,S)); q=2; F=(nu-q+1)/(nu*q)*T2
    b=np.linalg.solve(Sig,S)/n**.5; se=np.sqrt(np.diag(np.linalg.inv(Sig)@Om@np.linalg.inv(Sig)))/n**.5
    print(f'   {nm}: he so nam sau (chinh tinh, tinh khac) {f3(b)} se {f3(se)}; T2 = {T2:.2f}, nu = {nu}, F = {F:.2f}, p = {fdist.sf(F,q,nu-q+1):.3f}',flush=True)
print('\nfew-cluster: k = 1 trong moi dac ta tren, nen buoc lay dieu kien tren tham so nhieu cua calib.Cal khong hoat dong (U rong).')
