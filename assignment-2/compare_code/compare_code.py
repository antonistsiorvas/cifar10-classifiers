# Section 3.6 of the report: loops vs NumPy in SMO, and svm.py vs the version of the language model (svm_llm.py)
# Run from the repo root: python assignment-2/compare_code/compare_code.py
import sys,time,numpy as np
from pathlib import Path
R=Path(__file__).resolve().parents[2]; sys.path[:0]=[str(R),str(R/'assignment-2'),str(Path(__file__).parent)]
from common.cifar10 import load_cifar10
import svm, svm_llm
x,y,_,_=load_cifar10()
# same split as assignment-2/data.py
rng=np.random.default_rng(42); v=[]
for c in range(10): v.extend(rng.choice(np.flatnonzero(y==c),500,replace=False))
v=np.sort(v); t=np.setdiff1d(np.arange(len(y)),v)
def sel(i):
    i=i[(y[i]==3)|(y[i]==5)]; return x[i].astype(np.float32)/255,y[i]
X,Y=sel(t); Xv,Yv=sel(v); del x
g=0.005139630480322833
s=time.perf_counter(); m=svm.SVM('rbf',1.0,gamma=g); pr=m.fit_pair(X,Y,3,5); a=time.perf_counter()-s
s=time.perf_counter(); L=svm_llm.SVM('rbf',1.0,gamma=g).fit(X,Y); b=time.perf_counter()-s
f1=m.decision(Xv,pr); p,q,sv,co,bb=L.models[0]; f2=svm_llm.rbf(Xv,sv,g)@co+bb
print('mine',a,len(pr[2]),'llm',b,len(sv),'maxdiff',abs(f1-f2).max(),'val',np.mean(np.where(f1>=0,3,5)==Yv),np.mean(np.where(f2>0,3,5)==Yv))
K=svm.rbf(X,X,g); yy=np.where(Y==3,1,-1)
def vec(n):
    C=1.;al=np.zeros(len(yy));F=-yy.astype(float)
    s=time.perf_counter()
    for _ in range(n):
        u=((yy>0)&(al<C))|((yy<0)&(al>0)); d=((yy>0)&(al>0))|((yy<0)&(al<C))
        i=np.argmin(np.where(u,F,np.inf)); j=np.argmax(np.where(d,F,-np.inf))
        eta=max(K[i,i]+K[j,j]-2*K[i,j],1e-12); tt=(F[j]-F[i])/eta
        tt=min(tt,C-al[i] if yy[i]>0 else al[i], al[j] if yy[j]>0 else C-al[j])
        al[i]+=yy[i]*tt; al[j]-=yy[j]*tt; F+=tt*(K[i]-K[j])
    return (time.perf_counter()-s)/n,al
def loop(n):
    C=1.;alpha=np.zeros(len(yy));F=-yy.astype(float);y=yy
    s=time.perf_counter()
    for _ in range(n):
        best_i=np.inf;best_j=-np.inf
        for k in range(len(F)):
            if ((y[k]>0 and alpha[k]<C) or (y[k]<0 and alpha[k]>0)):
                if F[k]<best_i: best_i=F[k]; i=k
            if ((y[k]>0 and alpha[k]>0) or (y[k]<0 and alpha[k]<C)):
                if F[k]>best_j: best_j=F[k]; j=k
        eta=max(K[i,i]+K[j,j]-2*K[i,j],1e-12); tt=(F[j]-F[i])/eta
        tt=min(tt,C-alpha[i] if y[i]>0 else alpha[i], alpha[j] if y[j]>0 else C-alpha[j])
        alpha[i]+=y[i]*tt; alpha[j]-=y[j]*tt
        for k in range(len(F)): F[k]+=tt*(K[i,k]-K[j,k])
    return (time.perf_counter()-s)/n,alpha
for r in range(2):
    a,A=vec(200); b,B=loop(200); print('per iter vec',a,'loop',b,'ratio',b/a,'same alpha',np.allclose(A,B))
# number of iterations to converge
C=1.;n=0;al=np.zeros(len(yy));F=-yy.astype(float)
while True:
    u=((yy>0)&(al<C))|((yy<0)&(al>0)); d=((yy>0)&(al>0))|((yy<0)&(al<C))
    i=np.argmin(np.where(u,F,np.inf)); j=np.argmax(np.where(d,F,-np.inf))
    if F[j]-F[i]<1e-3: break
    eta=max(K[i,i]+K[j,j]-2*K[i,j],1e-12); tt=(F[j]-F[i])/eta
    tt=min(tt,C-al[i] if yy[i]>0 else al[i], al[j] if yy[j]>0 else C-al[j])
    al[i]+=yy[i]*tt; al[j]-=yy[j]*tt; F+=tt*(K[i]-K[j]); n+=1
print('iters',n,'at bound',(al>=C).sum(),'free',((al>1e-8)&(al<C)).sum())
