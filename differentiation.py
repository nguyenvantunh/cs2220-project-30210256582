"""Filter phase, group delay, finite differences, and Taylor approximation."""
import numpy as np

def phase(w,Q,fc=1000.0):
    w0=2*np.pi*fc
    return -np.unwrap(np.arctan2(np.asarray(w)*w0/Q,w0*w0-np.asarray(w)**2))

def phase_scalar(w,Q,fc=1000.0):
    w0=2*np.pi*fc
    return -np.arctan2(w*w0/Q,w0*w0-w*w)

def group_delay_exact(w,Q,fc=1000.0):
    w0=2*np.pi*fc; a=w0*w0-w*w; b=w*w0/Q
    ap=-2*w; bp=w0/Q
    return (a*bp-b*ap)/(a*a+b*b)

def finite_group_delay(w,Q,h,kind='central',fc=1000.0):
    p=phase_scalar
    if kind=='forward': d=(p(w+h,Q,fc)-p(w,Q,fc))/h
    elif kind=='backward':d=(p(w,Q,fc)-p(w-h,Q,fc))/h
    elif kind=='central':d=(p(w+h,Q,fc)-p(w-h,Q,fc))/(2*h)
    else:raise ValueError(kind)
    return -d

def taylor_phase(w,w0,Q,order=3,fc=1000.0):
    # Derivative coefficients via symmetric finite differences at stable small step.
    h=max(1e-3,abs(w0)*1e-5); f=phase_scalar; p0=f(w0,Q,fc)
    d1=(f(w0+h,Q,fc)-f(w0-h,Q,fc))/(2*h)
    d2=(f(w0+h,Q,fc)-2*p0+f(w0-h,Q,fc))/h**2
    d3=(f(w0+2*h,Q,fc)-2*f(w0+h,Q,fc)+2*f(w0-h,Q,fc)-f(w0-2*h,Q,fc))/(2*h**3)
    dx=np.asarray(w)-w0; v=p0+d1*dx
    if order>=2:v+=0.5*d2*dx**2
    if order>=3:v+=(d3/6)*dx**3
    return v

class DifferentiationAnalyzer:
    """Group-delay and Taylor-error tools for a fixed second-order filter."""
    def __init__(self,Q,fc=1000.0): self.Q=float(Q);self.fc=float(fc)
    def exact_group_delay(self,omega): return group_delay_exact(omega,self.Q,self.fc)
    def finite_group_delay(self,omega,h,kind='central'): return finite_group_delay(omega,self.Q,h,kind,self.fc)
    def taylor_phase(self,omega,center,order=3): return taylor_phase(omega,center,self.Q,order,self.fc)
