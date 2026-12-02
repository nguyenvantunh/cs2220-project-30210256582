"""Polynomial interpolation and illustrative microphone calibration."""
import numpy as np

def calibration_db(f):
    f=np.asarray(f,float); x=np.log10(f)
    roll=-6.0*np.exp(-f/42.0)
    peak=3.2*np.exp(-0.5*((x-np.log10(9000.0))/0.105)**2)
    return roll+peak

def nodes_for(lo,hi,degree,rule):
    n=degree+1
    if rule=='uniform_hz': return np.linspace(lo,hi,n)
    a,b=np.log10(lo),np.log10(hi)
    if rule=='uniform_log': return np.logspace(a,b,n,base=10)
    if rule=='chebyshev_log':
        x=(a+b)/2+(b-a)/2*np.cos((2*np.arange(n)+1)*np.pi/(2*n))
        return 10**np.sort(x)
    raise ValueError(rule)

def lagrange(x,y,xq):
    x=np.asarray(x,float);y=np.asarray(y,float); q=np.asarray(xq,float); out=np.zeros_like(q)
    for i in range(len(x)):
        basis=np.ones_like(q)
        for j in range(len(x)):
            if j!=i:basis*=((q-x[j])/(x[i]-x[j]))
        out+=y[i]*basis
    return out

def newton_coefficients(x,y):
    c=np.asarray(y,float).copy(); x=np.asarray(x,float)
    for j in range(1,len(x)):
        c[j:]=(c[j:]-c[j-1:-1])/(x[j:]-x[:len(x)-j])
    return c

def newton_eval(x,c,xq):
    q=np.asarray(xq,float); v=np.zeros_like(q)+c[-1]
    for k in range(len(c)-2,-1,-1):v=c[k]+(q-x[k])*v
    return v

class InterpolatorSuite:
    """Lagrange and Newton forms over a fixed calibration node set."""
    def __init__(self,nodes,values):
        self.nodes=np.asarray(nodes,float);self.values=np.asarray(values,float)
        self.coefficients=newton_coefficients(self.nodes,self.values)
    def lagrange(self,xq): return lagrange(self.nodes,self.values,xq)
    def newton(self,xq): return newton_eval(self.nodes,self.coefficients,xq)
