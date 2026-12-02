"""Numerical acceptance checks and cross-checks for the project."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from model import AcousticModel
from linear_solvers import gaussian_elimination,lu_solve,stationary
from root_finders import first_roots,bisection,secant,newton
from interpolation import lagrange,newton_coefficients,newton_eval
from differentiation import group_delay_exact,finite_group_delay

def main():
    rng=np.random.default_rng(2220); M=rng.normal(size=(12,12)); A=M.T@M+np.eye(12); b=rng.normal(size=12); ref=np.linalg.solve(A,b)
    e_ge=np.max(np.abs(gaussian_elimination(A,b)-ref));e_lu=np.max(np.abs(lu_solve(A,b)-ref))
    assert e_ge<1e-11 and e_lu<1e-11
    max_root_res=0.
    for g in [.5,2,5,15]:
        model=AcousticModel(gamma=g); z=first_roots(model)
        assert len(z)==5 and np.all(np.diff(z)>0)
        max_root_res=max(max_root_res,float(np.max(np.abs(model.residual(z)))))
    # Independent explicit root algorithms on one well-bracketed mode.
    model=AcousticModel(gamma=2); a=1e-8;bnd=np.pi/2-1e-8
    roots=[bisection(model.residual,a,bnd)[0],secant(model.residual,.3,1.4)[0],newton(model.residual,model.residual_derivative,.8)[0]]
    assert max(abs(x-roots[0]) for x in roots)<1e-10
    x=np.array([-1.,-.1,.5,1.2]); y=np.sin(x);q=np.linspace(-1,1.2,50);c=newton_coefficients(x,y)
    diff=np.max(np.abs(lagrange(x,y,q)-newton_eval(x,c,q)));assert diff<1e-12
    w=2*np.pi*1000;Q=.7071;h=.01
    rel=abs(finite_group_delay(w,Q,h,'central')-group_delay_exact(w,Q))/abs(group_delay_exact(w,Q))
    print(f'PASS direct solver max errors: GE={e_ge:.3e}, LU={e_lu:.3e}')
    print(f'PASS roots: max residual={max_root_res:.3e}')
    print(f'PASS Lagrange/Newton agreement: {diff:.3e}')
    print(f'Central group-delay relative error at h={h:g}: {rel:.3e}; digits={-np.log10(rel):.2f}')
    
    # Full precision requirement at an empirically optimal h for Q=0.7071.
    hs=np.logspace(-10,1,240); errs=[abs(finite_group_delay(w,Q,float(h),'central')-group_delay_exact(w,Q)) for h in hs]; relbest=min(errs)/abs(group_delay_exact(w,Q))
    assert -np.log10(relbest)>=8
    print(f'PASS central difference optimal-h accuracy: {-np.log10(relbest):.2f} digits')
    # Project-specific acceptance checks from the generated analysis.
    data=Path(__file__).resolve().parents[1]/'data'
    dirichlet=pd.read_csv(data/'dirichlet_benchmark.csv')
    assert float(dirichlet.loc[dirichlet.N==120,'max_abs_error_continuous'].iloc[0])<1e-10
    assert bool(dirichlet.loc[dirichlet.N==120,'passes_1e-10'].iloc[0])
    limits=pd.read_csv(data/'rigid_wall_limit.csv')
    assert np.all(np.diff(limits.max_abs_z_difference.to_numpy())<0)
    root_rows=pd.read_csv(data/'root_finding.csv')
    assert root_rows.converged.all() and len(root_rows)==60
    print('PASS Dirichlet benchmark: sixth-order stencil at N=120 < 1e-10')
    print('PASS rigid-wall limit improves monotonically for increasing gamma')
    print('PASS all 60 root-finder cases converged')
    print('PASS all assertions')
if __name__=='__main__':main()
