"""Custom direct and stationary iterative linear solvers."""
import time
import numpy as np

def gaussian_elimination(A, b, tol=1e-14):
    M=np.array(A,dtype=float,copy=True); y=np.array(b,dtype=float,copy=True); n=len(y)
    for k in range(n-1):
        p=k+int(np.argmax(np.abs(M[k:,k])))
        if abs(M[p,k])<tol: raise np.linalg.LinAlgError('near-zero pivot')
        if p!=k: M[[k,p]]=M[[p,k]]; y[[k,p]]=y[[p,k]]
        for i in range(k+1,n):
            q=M[i,k]/M[k,k]; M[i,k:]-=q*M[k,k:]; y[i]-=q*y[k]
    if abs(M[-1,-1])<tol: raise np.linalg.LinAlgError('near-zero pivot')
    x=np.zeros(n)
    for i in range(n-1,-1,-1): x[i]=(y[i]-M[i,i+1:]@x[i+1:])/M[i,i]
    return x

def lu_factor(A, tol=1e-14):
    U=np.array(A,dtype=float,copy=True); n=U.shape[0]; L=np.eye(n); P=np.eye(n)
    for k in range(n-1):
        p=k+int(np.argmax(np.abs(U[k:,k])))
        if abs(U[p,k])<tol: raise np.linalg.LinAlgError('near-zero pivot')
        if p!=k:
            U[[k,p]]=U[[p,k]]; P[[k,p]]=P[[p,k]]
            if k: L[[k,p],:k]=L[[p,k],:k]
        for i in range(k+1,n):
            L[i,k]=U[i,k]/U[k,k]; U[i,k:]-=L[i,k]*U[k,k:]
    return P,L,U

def lu_solve(A,b):
    P,L,U=lu_factor(A); rhs=P@np.asarray(b,float); n=len(rhs); y=np.zeros(n); x=np.zeros(n)
    for i in range(n): y[i]=rhs[i]-L[i,:i]@y[:i]
    for i in range(n-1,-1,-1): x[i]=(y[i]-U[i,i+1:]@x[i+1:])/U[i,i]
    return x

def stationary(A,b,method='jacobi',omega=1.0,tol=1e-10,max_iter=400):
    A=np.asarray(A,float); b=np.asarray(b,float); n=len(b); x=np.zeros(n); D=np.diag(A)
    if np.any(np.abs(D)<1e-15): raise np.linalg.LinAlgError('zero diagonal')
    for it in range(1,max_iter+1):
        old=x.copy()
        if method=='jacobi':
            x=(b-(A-np.diag(D))@old)/D
        else:
            for i in range(n):
                gs=(b[i]-A[i,:i]@x[:i]-A[i,i+1:]@old[i+1:])/A[i,i]
                x[i]=(1-omega)*old[i]+omega*gs
        if not np.all(np.isfinite(x)) or np.max(np.abs(x))>1e100: return x,it,False
        if np.linalg.norm(A@x-b,ord=np.inf)<=tol*(np.linalg.norm(b,ord=np.inf)+1): return x,it,True
    return x,max_iter,False

def solve_report(A,b):
    methods=[]
    for name,fn in [('Gaussian pivot',lambda:gaussian_elimination(A,b)),('LU pivot',lambda:lu_solve(A,b))]:
        t=time.perf_counter(); x=fn(); elapsed=(time.perf_counter()-t)*1000
        methods.append((name,x,'direct',np.linalg.norm(A@x-b),elapsed,True))
    for name,method,w in [('Jacobi','jacobi',1.0),('Gauss-Seidel','gs',1.0),('SOR','sor',1.55)]:
        t=time.perf_counter(); x,it,ok=stationary(A,b,method,w,max_iter=400); elapsed=(time.perf_counter()-t)*1000
        methods.append((name,x,it,np.linalg.norm(A@x-b),elapsed,ok))
    return methods

class LinearSolverSuite:
    """Object-oriented facade over the custom direct and iterative solvers."""
    def gaussian(self, A, b): return gaussian_elimination(A,b)
    def lu(self, A, b): return lu_solve(A,b)
    def jacobi(self, A, b, **kwargs): return stationary(A,b,method='jacobi',**kwargs)
    def gauss_seidel(self, A, b, **kwargs): return stationary(A,b,method='gs',**kwargs)
    def sor(self, A, b, omega=1.55, **kwargs): return stationary(A,b,method='sor',omega=omega,**kwargs)
    def compare(self, A, b): return solve_report(A,b)
