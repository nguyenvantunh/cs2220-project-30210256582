"""Bisection, secant and Newton methods with convergence histories."""
import numpy as np

def bisection(f,a,b,tol=1e-12,max_iter=300,residual_tol=1e-12):
    fa,fb=f(a),f(b)
    if fa*fb>0: raise ValueError('bracket must change sign')
    hist=[]; previous=None
    for it in range(1,max_iter+1):
        c=(a+b)/2; fc=f(c); hist.append((c,abs(fc)))
        step=abs(c-previous) if previous is not None else float('inf')
        residual_ok=(residual_tol is None or abs(fc)<residual_tol)
        if residual_ok and (b-a)/2<tol and step<tol: return c,hist,True
        if c==a or c==b:
            best=min([(a,abs(fa)),(b,abs(fb)),(c,abs(fc))],key=lambda q:q[1])[0]
            return best,hist,(residual_tol is None or abs(f(best))<residual_tol)
        if fa*fc<=0: b,fb=c,fc
        else:a,fa=c,fc
        previous=c
    return c,hist,False

def secant(f,x0,x1,tol=1e-12,max_iter=200):
    hist=[]
    for _ in range(max_iter):
        f0,f1=f(x0),f(x1)
        if abs(f1-f0)<1e-15: break
        x2=x1-f1*(x1-x0)/(f1-f0); hist.append((x2,abs(f(x2))))
        if abs(f(x2))<tol and abs(x2-x1)<tol:return x2,hist,True
        x0,x1=x1,x2
    return x1,hist,False

def newton(f,df,x0,tol=1e-12,max_iter=100):
    hist=[]; x=float(x0)
    for _ in range(max_iter):
        d=df(x)
        if abs(d)<1e-15: break
        xn=x-f(x)/d; hist.append((xn,abs(f(xn))))
        if abs(f(xn))<tol and abs(xn-x)<tol:return xn,hist,True
        x=xn
    return x,hist,False

def first_roots(model,count=5):
    # Correct root intervals: first (0,pi/2), then (m*pi,m*pi+pi/2).
    roots=[]; gamma=model.gamma
    for m in range(count):
        a=1e-9 if m==0 else m*np.pi+1e-9
        b=(m+0.5)*np.pi-1e-9
        z,h,ok=bisection(model.residual,a,b,residual_tol=None if gamma>100 else 1e-12)
        if not ok: raise RuntimeError(f'root did not converge in interval {m}')
        roots.append(z)
    return np.asarray(roots)

def convergence_order(history,root):
    e=np.array([abs(v-root) for v,_ in history]); out=[]
    for a,b,c in zip(e[:-2],e[1:-1],e[2:]):
        if min(a,b,c)>1e-14 and abs(np.log(b/a))>1e-12:
            out.append(float(np.log(c/b)/np.log(b/a)))
    return float(np.median(out[-4:])) if out else float('nan')

class RootFinderSuite:
    """Bound root-finding methods for one model's impedance residual."""
    def __init__(self, model):
        self.model=model
    def bisection(self,a,b,**kwargs): return bisection(self.model.residual,a,b,**kwargs)
    def secant(self,x0,x1,**kwargs): return secant(self.model.residual,x0,x1,**kwargs)
    def newton(self,x0,**kwargs): return newton(self.model.residual,self.model.residual_derivative,x0,**kwargs)
