"""Comodulogram with the same coupling measure as the standard test."""
import numpy as np
from scipy.fft import rfft, irfft
from coupling_tests import Bands, cut_len
FS=200
FP=np.arange(1.0,4.01,.25); FA=np.arange(5.,41.,1.)
def comod(x,good,fps=FP,fas=FA):
    """R2 of log amplitude on phase, its chance mean and SD (all circular shifts of at least 10 s)."""
    x,good=cut_len(np.asarray(x,float),good); B=Bands(len(x)); X=rfft(x)
    keep=good.copy(); keep[:600]=keep[-600:]=False; keep=keep[::2]; f=B.f
    out=np.full((3,len(fas),len(fps)),np.nan); Q=[]
    for fp in fps:
        ph=np.angle(B.analytic(X,(fp-.4,fp+.4),2))[keep]
        A=np.column_stack([np.cos(ph),np.sin(ph)]); A-=A.mean(0); q=np.linalg.qr(A)[0].T; Q.append([rfft(v) for v in q])
    n=keep.sum(); lo=1000
    for i,fa in enumerate(fas):
        for hw in (3.,5.):
            use=[j for j,fp in enumerate(fps) if (3. if fp<=2 else 5.)==hw and fa-hw>=fp+.4]
            if not use or fa-hw<1: continue
            y=np.log(np.abs(B.analytic(X,(fa-hw,fa+hw),2))[keep]); y-=y.mean(); F=np.conj(rfft(y)); s=np.sum(y**2)
            for j in use:
                r=sum(irfft(v*F,n)**2 for v in Q[j])/s; nl=r[lo:n-lo]; out[:,i,j]=r[0],nl.mean(),nl.std()
    return out
def group(maps):
    """Group z for a stack of maps (patients, 3, fa, fp): mean of R2/SD against its chance mean, as in the standard test."""
    M=np.asarray(maps); return np.sum((M[:,0]-M[:,1])/M[:,2],0)/np.sqrt(len(M))
