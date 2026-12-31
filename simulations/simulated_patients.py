"""Simulated patients of Oxford size and a fast version of the shape-matched test.

SLOTS holds the usable seconds and beta level (dB) of the 13 Oxford patients; CASES the simulated conditions.
Needs numba. The fast test follows the same steps as shape_test in figures_code/coupling_tests.py.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures_code"))
import numpy as np, numba as nb_
from scipy.fft import rfft, irfft, ifft
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt, hilbert, welch
from coupling_tests import FS, TESTS, Bands, bandpass, cut_len, excess

BETA = (13, 30)

def sel(f, a, b):
    return (f >= a) & (f <= b)

def phase(x, fs, band):
    return np.angle(hilbert(sosfiltfilt(butter(3, band, btype="band", fs=fs, output="sos"), x)))

def beta_measure(x, good, fs):
    """Same formulas as the Düsseldorf signal check: beta above its background, and whether it looks like tremor harmonics."""
    n = int(2 * fs)
    P = [welch(x[i:i + n], fs, nperseg=n)[1] for i in range(0, len(x) - n + 1, n // 2) if good[i:i + n].all()]
    f, P = np.fft.rfftfreq(n, 1 / fs), np.mean(P, axis=0)
    S2 = median_filter(P, size=int(2 / (f[1] - f[0])) | 1, mode="nearest")
    k = sel(f, 7, 14)
    f_lo = f[k][np.argmin(S2[k] * f[k])]
    p_lo, p_hi = S2[f == f_lo][0], np.median(P[sel(f, 36, 46)])
    B = p_lo * (np.maximum(f, 1e-6) / f_lo) ** (np.log(p_hi / p_lo) / np.log(41 / f_lo))
    k = sel(f, *BETA)
    r = P[k].sum() / B[k].sum() - 1
    k = sel(f, 3.5, 7.5)
    ft = f[k][np.argmax(P[k] * f[k])]
    tremor = 10 * np.log10(P[f == ft][0] / np.median(P[sel(f, ft - 2.5, ft - 1.5) | sel(f, ft + 1.5, ft + 2.5)]))
    ph, lock = phase(x, fs, (ft - 1, ft + 1)), []
    for q in range(2, 9):
        if BETA[0] <= q * ft <= BETA[1]:
            lock.append(np.abs(np.mean(np.exp(1j * (phase(x, fs, (q * ft - 1, q * ft + 1)) - q * ph))[good])))
    return dict(beta_over=r, beta_db=10 * np.log10(r) if r > 0 else -np.inf, tremor_beta=bool(max(lock, default=0) > .3 and tremor > 3))

def nb(rng,n,b): z=hilbert(bandpass(rng.standard_normal(n),b)); return z/np.abs(z).mean()
def pink(rng,n,e=.75):
    f=np.fft.rfftfreq(n,1/FS); x=irfft((rng.standard_normal(f.size)+1j*rng.standard_normal(f.size))/np.maximum(f,.5)**e,n); return x/x.std()
def put(n,pk,w,amp):
    o=np.zeros(n)
    for p,a in zip(pk,amp):
        i=np.arange(len(w))+p-50; k=(i>=0)&(i<n); o[i[k]]+=a*w[k]
    return o

J=dict(nopython=True,fastmath=True,cache=True)
@nb_.jit(**J)
def follow(er,ei,v,k0,k1):
    n=len(v); pr=np.ones(n,np.float32); pi=np.zeros(n,np.float32); tot=0.0
    for k in range(1,k1+1):
        sr=np.float32(0); si=np.float32(0)
        for i in range(n):
            a=pr[i]*er[i]-pi[i]*ei[i]; b=pr[i]*ei[i]+pi[i]*er[i]; pr[i]=a; pi[i]=b
            sr+=v[i]*a; si+=v[i]*b
        if k>=k0: tot+=sr*sr+si*si
    return 2/n*tot
@nb_.jit(**J)
def horner(Er,Ei,cr,ci,A):
    n=len(Er); hr=np.zeros(n,np.float32); hi=np.zeros(n,np.float32)
    for k in range(len(cr)-1,-1,-1):
        a=cr[k]; b=ci[k]
        for i in range(n):
            x=hr[i]+a; y=hi[i]+b
            hr[i]=x*Er[i]-y*Ei[i]; hi[i]=x*Ei[i]+y*Er[i]
    o=np.empty(n,np.float32)
    for i in range(n): o[i]=A[i]*(hr[i]*Er[i]-hi[i]*Ei[i])
    return o
@nb_.jit(**J)
def shift(X,out,i0,i1,w,gain):
    c=np.exp(-1j*w*i0); s=np.exp(-1j*w)
    for i in range(i0,i1):
        out[i]+=gain*X[i]*c; c*=s
class Fast:
    def __init__(s,n,good,slow,fast):
        s.B=Bands(n); s.n=n; s.m=n//2; step=2
        keep=good.copy(); keep[:3*FS]=keep[-3*FS:]=False; s.keep=np.flatnonzero(keep[::step]); s.a,s.b=s.keep[0],s.keep[-1]+1; s.whole=len(s.keep)==s.b-s.a
        s.bands=[slow,fast,(.7,4),(fast[0]/2,fast[1]/2),(fast[0]/3,fast[1]/3)]
        s.G=[]
        for b in s.bands:
            g=s.B.gain(b)[:s.m//2]; nz=np.flatnonzero(g>g.max()*1e-9); i,j=nz[0],nz[-1]+1; s.G.append((i,j,(g[i:j]/step).astype('f4')))
        s.k0=max(2,int(np.ceil(fast[0]/slow[1]))); s.k1=int(fast[1]/slow[0]); s.slow,s.fast=slow,fast
    def an(s,X):
        F=np.zeros((5,s.m),np.complex64)
        for r,(i,j,g) in enumerate(s.G): F[r,i:j]=X[i:j]*g
        z=ifft(F,axis=1,overwrite_x=True)
        return z[:,s.a:s.b] if s.whole else z[:,s.keep]
    def measures(s,X):
        z=s.an(X); re,im=z.real,z.imag; a=np.sqrt(re*re+im*im)
        y=np.log(a[1]); y=y-y.mean(dtype='f8').astype('f4'); y/=np.sqrt(np.vdot(y,y))
        v=re[1]-re[1].mean(dtype='f8').astype('f4'); v=v/np.sqrt(np.vdot(v,v)); er=np.ascontiguousarray(re/a); ei=np.ascontiguousarray(im/a)
        return np.log(np.array([follow(er[0],ei[0],y,1,1),follow(er[0],ei[0],v,s.k0,s.k1),follow(er[2],ei[2],v,s.k0,s.k1),follow(er[3],ei[3],v,2,2),follow(er[4],ei[4],v,3,3)],float)+1e-9)
    def artificial(s,x,rng,n):
        slow,fast,B=s.slow,s.fast,s.B; X=rfft(x); f=B.f
        top=4.0 if slow[1]>2 else 2.5; edges=[top]+[e for e in (4,8,13,30) if e>top]+[FS]
        nl=int(np.searchsorted(f,top)); ed=[int(np.searchsorted(f,e)) for e in edges]
        low=X[:nl]; d=B.analytic(X,slow); A=np.abs(d).astype('f4'); u=d/np.abs(d); Er=u.real.astype('f4'); Ei=u.imag.astype('f4')
        K=np.arange(2,int(fast[1]/slow[0])+1); i0,i1=np.searchsorted(f,fast[0]),np.searchsorted(f,fast[1]); total=np.sum(np.abs(X[i0:i1])**2); df=2*np.pi*f[1]
        for _ in range(n):
            w,share,decay=rng.uniform(.3,1),rng.uniform(0,1)**2*.9,rng.uniform(0,2)
            if rng.random()<.3: share=0.0
            ang=K*rng.uniform(-np.pi,np.pi)+rng.uniform(-np.pi,np.pi)+rng.uniform(0,1)*rng.standard_normal(len(K)); c=K**-decay*np.exp(1j*ang)
            O=rfft(horner(Er,Ei,c.real.astype('f4'),c.imag.astype('f4'),A)).astype(complex); O[:nl]=0
            O*=np.sqrt(share*total/np.sum(np.abs(O[i0:i1])**2)); left=np.sqrt(1-share)
            for p,q in zip(ed[:-1],ed[1:]): shift(X,O,p,q,df*rng.uniform(10,s.n/FS-10),left)
            r=rng.random(len(X))[:nl]
            O[:nl]+=w*low+np.sqrt(1-w**2)*low*np.exp(2j*np.pi*r)
            yield O.astype(np.complex64)
def fast_test(x,good,name,rng,n_art=300):
    slow,fast=TESTS[name]; x,good=cut_len(x,good); F=Fast(len(x),good,slow,fast)
    obs=F.measures(rfft(x).astype(np.complex64)); sims=np.array([F.measures(O) for O in F.artificial(x,rng,n_art)])
    z,null,ok=excess(obs,sims); return dict(z=z,matched=ok,p=(1+np.sum(null>=z))/(1+len(null)),real=obs[0]),null

# 13 Oxford patients: usable seconds and beta above background (dB), from the user's loader output
SLOTS=dict(G23=(128.9,9.8),G28=(180.6,3.6),G30=(133.7,10.8),G31=(112.7,-.9),G32=(141.1,4.4),G33=(239.5,-1.4),G34=(239.5,-.2),K11=(113.3,-3.8),K6=(157.4,-2.7),K7=(151.9,-1.5),K8=(180.5,-9.0),XG37=(133.9,3.9),XG39=(129.7,7.9))
# share of 1-45 Hz power removed with the heartbeat in the 17 Duesseldorf OFF patients (%)
CUT=np.array([1.797,.99,17.239,5.624,17.636,1.48,4.606,10.938,4.445,87.76,3.476,2.485,8.293,9.304,54.772,2.603,13.438])
S6=[.5,.3,.2,.15,.1]; LONG=[.6*k**-.7 for k in range(1,28)]
# coupling, harmonics, varying shape, heartbeat
CASES=dict(none=(0,[],0,''),spiky=(0,LONG,0,''),varying=(0,LONG,1,''),none_pulse=(0,[],0,'p'),spiky_pulse=(0,LONG,0,'p'),none_spike=(0,[],0,'ps'),spiky_spike=(0,LONG,0,'ps'),k30=(.3,[],0,''),k30_pulse=(.3,[],0,'p'))
def beats(rng,n):
    rr=60/rng.uniform(65,100); t=[rng.uniform(0,.8)]
    while t[-1]<n/FS: t.append(t[-1]+rr*(1+.03*np.sin(2*np.pi*.25*t[-1])+.02*rng.standard_normal()))
    return (np.array(t)*FS).astype(int)
def pulse_wave(rng):
    """Slow pulse wave like those in the Duesseldorf figure: 0.05-0.35 s after the beat, 50-150 ms wide, often with an opposite second lobe, sometimes a steep edge"""
    t=np.arange(-.25,.75,1/FS); m=rng.uniform(.02,.3); g=lambda m,s:np.exp(-(t-m)**2/2/s**2)
    s=np.exp(rng.uniform(np.log(.03),np.log(.12))); w=g(m,s)-rng.uniform(0,1)*g(m+rng.uniform(1.5,3)*s+.05,s*rng.uniform(1,1.8))
    if rng.random()<.3: w=np.where(t<m,np.exp(-(t-m)**2/2/.025**2),w)
    return w*np.hanning(len(t))**.3
def qrs(rng):
    t=np.arange(-.25,.75,1/FS); g=lambda m,s:np.exp(-(t-m)**2/2/s**2)
    return g(0,.012)-.35*g(.03,.012)-.2*g(-.03,.01)
def patient(rng,case,slot,cal):
    k,hs,var,ht=CASES[case]; T,_=SLOTS[slot]; n=int(T*FS); x=pink(rng,n); sd=lambda b:bandpass(x,b).std()
    d=nb(rng,n,(1,2.5)); ph=np.angle(d); a0,b0=rng.uniform(-3.14,3.14,2) if hs else (0,0)
    g=np.exp(.6*nb(rng,n,(.05,.5)).real) if var else 1
    sh=sum(a*np.cos((q+2)*ph+q*a0+b0) for q,a in enumerate(hs)) if hs else 0
    out=x+1.2*sd((1,2.5))*np.abs(d)*(np.cos(ph)+rng.uniform(.3,1)*g*sh)
    s=rng.uniform(-3.14,3.14)
    for b,amp in zip(((4.5,7.5),(9,12),(15,28)),(1.2,1.2,cal[slot])): out=out+amp*sd(b)*(1+k*np.cos(ph-s))*nb(rng,n,b).real
    if ht:
        bp=lambda q:bandpass(q,(1,45)); pk=beats(rng,n); amp=1+.15*rng.standard_normal(len(pk)); h=put(n,pk,pulse_wave(rng),amp)
        share=np.clip(rng.choice(CUT)-.9,.1,None)/100                    # about 0.9% is removed even without any heartbeat
        out0=out; out=out+rng.choice([-1,1])*h*np.sqrt(share/(1-share)*bp(out).var()/bp(h).var())
        if 's' in ht: out=out+put(n,pk,qrs(rng),amp)*rng.uniform(0,3)*rng.choice([-1,1])*out0.std()
    return out
def calibrate():
    c={}
    for s,(T,db) in SLOTS.items():
        lo=[]
        for a in (.3,.6,1.2,2.4,4.8,7):
            r=[beta_measure(patient(np.random.default_rng([9,i]),'none',s,{s:a}),np.ones(int(T*FS),bool),FS)['beta_over'] for i in range(6)]; lo.append(np.median(r))
        lo=np.maximum.accumulate(lo); c[s]=float(np.exp(np.interp(10**(db/10),lo,np.log([.3,.6,1.2,2.4,4.8,7]))))
    return c
def job(case,study,i,slot,cal):
    rng=np.random.default_rng([study,i,list(CASES).index(case),77]); x=patient(rng,case,slot,cal); g=np.ones(len(x),bool)
    b=beta_measure(x,g,FS)['beta_db']; r=[]
    for t in TESTS:
        o,null=fast_test(x,g,t,rng); r.append((case,study,slot,t,o['z'],o['matched'],o['p'],b,null.astype('f4')))
    return r
