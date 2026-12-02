"""End-to-end analysis: CSV tables, six Matplotlib figures, and Bokeh dashboard."""
from pathlib import Path
import sys, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from bokeh.plotting import figure, output_file, save
from bokeh.models import Slider, Select, ColumnDataSource, CustomJS
from model import AcousticModel
from linear_solvers import solve_report, gaussian_elimination, LinearSolverSuite
from root_finders import first_roots, bisection, secant, newton, RootFinderSuite
from interpolation import calibration_db, nodes_for, lagrange, newton_coefficients, newton_eval, InterpolatorSuite
from differentiation import phase_scalar, group_delay_exact, finite_group_delay, taylor_phase, DifferentiationAnalyzer

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'; FIG=ROOT/'figures'; DATA.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.25,'figure.dpi':120})
L=5.4; C=343.0; scale=C/(2*np.pi*L)

def roots_and_solvers():
    records=[]; root_map={}
    for gamma in [.5,2.,5.,15.]:
        model=AcousticModel(L,C,gamma); zs=first_roots(model); root_map[gamma]=zs
        for j,zref in enumerate(zs,1):
            a=1e-9 if j==1 else (j-1)*np.pi+1e-9; b=(j-.5)*np.pi-1e-9
            f=model.residual; df=model.residual_derivative
            suite=RootFinderSuite(model)
            methods=[('Bisection',lambda:suite.bisection(a,b)),('Secant',lambda:suite.secant(a+.25*(b-a),b-.2*(b-a))),('Newton',lambda:suite.newton((a+b)/2))]
            for name,fn in methods:
                z,h,ok=fn(); records.append({'gamma':gamma,'mode':j,'method':name,'z':z,'frequency_hz':z*scale,'residual':abs(f(z)),'iterations':len(h),'converged':ok})
    pd.DataFrame(records).to_csv(DATA/'root_finding.csv',index=False)
    mode_records=[{'gamma':g,'mode':i+1,'z':z,'frequency_hz':z*scale} for g,zs in root_map.items() for i,z in enumerate(zs)]
    pd.DataFrame(mode_records).to_csv(DATA/'eigenfrequencies.csv',index=False)
    fig,ax=plt.subplots(figsize=(7.2,4.2))
    for g,zs in root_map.items():ax.plot(np.arange(1,6),zs*scale,'o-',label=f'gamma={g:g}')
    ax.set(xlabel='Mode index',ylabel='Eigenfrequency (Hz)',title='First five impedance eigenfrequencies');ax.legend(ncol=2);fig.tight_layout();fig.savefig(FIG/'fig3_modes.png',dpi=320);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,3.7)); g=15.; model=AcousticModel(L,C,g); zref=root_map[g][2]
    for idx,(meth,fn) in enumerate([('Bisection',lambda:bisection(model.residual,2*np.pi+1e-8,2.5*np.pi-1e-8)),('Newton',lambda:newton(model.residual,model.residual_derivative,2.35*np.pi))]):
        r,h,ok=fn(); axs[idx].semilogy(np.arange(1,len(h)+1),[max(abs(v-zref),1e-16) for v,_ in h],'.-');axs[idx].set(title=f'{meth}, converged={ok}',xlabel='Iteration',ylabel='|zₖ − z*|')
    fig.tight_layout();fig.savefig(FIG/'fig3_convergence.png',dpi=320);plt.close(fig)
    # Linear solver table: run 30/60/120; record transparent convergence flags.
    rows=[]
    for N in [30,60,120]:
        for freq in [45.,95.,160.]:
            model=AcousticModel(L,C,2.0); x,A,b=model.build_system(freq,N); cond=float(np.linalg.cond(A))
            ref=np.linalg.solve(A,b)
            for name,sol,it,res,ms,ok in LinearSolverSuite().compare(A,b):
                rows.append({'N':N,'frequency_hz':freq,'solver':name,'iterations':it,'residual_l2':res,'max_diff_numpy':float(np.max(np.abs(sol-ref))) if ok else np.nan,'runtime_ms':ms,'converged':ok,'cond2_A':cond})
    pd.DataFrame(rows).to_csv(DATA/'linear_solver_results.csv',index=False)
    # High-resolution condition scan for gamma=15.
    freqgrid=np.linspace(20,200,220); conds=[]
    for f in freqgrid:
        _,A,_=AcousticModel(L,C,15.).build_system(f,30); conds.append(np.linalg.cond(A))
    cond_df=pd.DataFrame({'frequency_hz':freqgrid,'cond2_A':conds});cond_df.to_csv(DATA/'condition_spectrum.csv',index=False)
    fig,ax=plt.subplots(figsize=(7.2,4.2));ax.semilogy(freqgrid,conds);ax.set(xlabel='Driving frequency (Hz)',ylabel='cond₂(A)',title='Helmholtz matrix conditioning (gamma=15, N=30)');fig.tight_layout();fig.savefig(FIG/'fig2_condition.png',dpi=320);plt.close(fig)
    # Pressure profiles: gamma=15, assigned source at 95Hz compared with off-resonant 45Hz.
    fig,ax=plt.subplots(figsize=(7.2,4.2))
    for f,lab in [(45,'near-mode example: 45 Hz'),(95,'off-resonance example: 95 Hz')]:
        x,A,b=AcousticModel(L,C,15.).build_system(f,120);p=gaussian_elimination(A,b);ax.plot(x,np.abs(p),label=lab)
    ax.set(xlabel='Position x (m)',ylabel='|p(x)| (model units)',title='Forced acoustic pressure profiles');ax.legend();fig.tight_layout();fig.savefig(FIG/'fig1_pressure.png',dpi=320);plt.close(fig)
    return root_map

def interpolation_work():
    fgrid=np.logspace(np.log10(20),np.log10(20000),1500);truth=calibration_db(fgrid);rows=[]; all_curves={}
    for degree in [5,9,13]:
        for rule in ['uniform_hz','uniform_log','chebyshev_log']:
            nodes=nodes_for(20,20000,degree,rule); vals=calibration_db(nodes); xx=np.log10(nodes); q=np.log10(fgrid)
            suite=InterpolatorSuite(xx,vals); lag=suite.lagrange(q); newt=suite.newton(q)
            err=np.abs(lag-truth); rows.append({'degree':degree,'node_rule':rule,'max_abs_error_db':float(err.max()),'rms_error_db':float(np.sqrt(np.mean(err**2))),'max_lagrange_newton_diff_db':float(np.max(np.abs(lag-newt)))})
            all_curves[(degree,rule)]=lag
    pd.DataFrame(rows).to_csv(DATA/'interpolation_errors.csv',index=False)
    fig,axs=plt.subplots(1,3,figsize=(12,3.8),sharey=True)
    for ax,degree in zip(axs,[5,9,13]):
        ax.semilogx(fgrid,truth,'k',lw=2,label='synthetic reference')
        for rule in ['uniform_hz','uniform_log','chebyshev_log']:
            ax.semilogx(fgrid,all_curves[(degree,rule)],label=rule.replace('_',' '))
        ax.set_yscale('symlog',linthresh=1.0);ax.set(title=f'Degree {degree}',xlabel='Frequency (Hz)');
    axs[0].set_ylabel('Response deviation (dB)');axs[-1].legend(fontsize=7);fig.suptitle('Calibration interpolation: synthetic declared response');fig.tight_layout();fig.savefig(FIG/'fig4_interpolation.png',dpi=320);plt.close(fig)

def differentiation_work():
    rows=[]; fc=1000.; w0=2*np.pi*fc
    for Q in [.7071,2.5]:
        for h in np.logspace(-10,1,240):
            analyzer=DifferentiationAnalyzer(Q,fc); exact=analyzer.exact_group_delay(w0)
            for kind in ['forward','backward','central']:
                val=analyzer.finite_group_delay(w0,h,kind);rows.append({'Q':Q,'h_rad_s':h,'method':kind,'estimate_s':val,'exact_s':exact,'abs_error_s':abs(val-exact),'relative_error':abs(val-exact)/abs(exact)})
    df=pd.DataFrame(rows);df.to_csv(DATA/'group_delay_h_sweep.csv',index=False)
    opt=[];frequencies=np.logspace(np.log10(20),np.log10(20000),1200)
    fig,ax=plt.subplots(figsize=(7.2,4.3))
    for Q in [.7071,2.5]:
        analyzer=DifferentiationAnalyzer(Q,fc); exact=analyzer.exact_group_delay(2*np.pi*frequencies)
        h=0.01
        num=np.array([analyzer.finite_group_delay(2*np.pi*f,h,'central') for f in frequencies])
        ax.semilogx(frequencies,exact,label=f'analytic Q={Q:g}');ax.semilogx(frequencies,num,'--',lw=1,label=f'central FD Q={Q:g}')
        sub=df[(df.Q==Q)&(df.method=='central')];best=sub.loc[sub.abs_error_s.idxmin()]
        opt.append({'Q':Q,'best_h_rad_s':best.h_rad_s,'minimum_abs_error_s':best.abs_error_s,'relative_error':best.relative_error,'digits_from_relative_error':-np.log10(max(best.relative_error,1e-300))})
    ax.set(xlabel='Frequency (Hz)',ylabel='Group delay (s)',title='Second-order low-pass filter group delay');ax.legend(fontsize=8,ncol=2);fig.tight_layout();fig.savefig(FIG/'fig5_group_delay.png',dpi=320);plt.close(fig)
    pd.DataFrame(opt).to_csv(DATA/'group_delay_optimum.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for Q in [.7071,2.5]:
        sub=df[(df.Q==Q)&(df.method=='central')];axs[0].loglog(sub.h_rad_s,sub.abs_error_s,label=f'Q={Q:g}')
    axs[0].set(xlabel='h (rad/s)',ylabel='Absolute error (s)',title='Central difference h-sweep');axs[0].legend()
    w0=2*np.pi*fc; off=np.linspace(-.5*w0,.5*w0,600)
    for Q in [.7071,2.5]:
        exact=np.array([phase_scalar(w0+v,Q) for v in off]);t1=taylor_phase(w0+off,w0,Q,1);t3=taylor_phase(w0+off,w0,Q,3)
        axs[1].semilogy(off/w0,np.maximum(np.abs(t1-exact),1e-16),label=f'1st order Q={Q:g}')
        axs[1].semilogy(off/w0,np.maximum(np.abs(t3-exact),1e-16),'--',label=f'3rd order Q={Q:g}')
    axs[1].set(xlabel='(ω−ω₀)/ω₀',ylabel='Absolute phase error (rad)',title='Taylor phase approximation');axs[1].legend(fontsize=7)
    fig.tight_layout();fig.savefig(FIG/'fig6_error_taylor.png',dpi=320);plt.close(fig)

def dashboard(root_map):
    g=15.; zs=root_map[g]; source=ColumnDataSource(data={'mode':list(range(1,6)),'freq':list(zs*scale)})
    p=figure(width=850,height=430,title='Studio impedance mode explorer',x_axis_label='Mode index',y_axis_label='Eigenfrequency (Hz)',tools='pan,wheel_zoom,box_zoom,reset,save')
    p.line('mode','freq',source=source,line_width=2);p.scatter('mode','freq',source=source,size=12,color='#d95f02')
    slider=Slider(start=.5,end=15,value=15,step=.5,title='Wall parameter γ')
    callback=CustomJS(args=dict(source=source),code="""
      const g=cb_obj.value; const d=source.data; const c=343.0/(2*Math.PI*5.4);
      const z=[]; for(let m=0;m<5;m++) { let lo=(m===0?1e-8:m*Math.PI+1e-8), hi=(m+0.5)*Math.PI-1e-8;
        const fun=x=>x*Math.sin(x)-g*Math.cos(x); for(let i=0;i<80;i++){let mid=(lo+hi)/2;if(fun(lo)*fun(mid)<=0)hi=mid;else lo=mid;} z.push((lo+hi)/2*c); }
      d.freq=z; source.change.emit();
    """)
    slider.js_on_change('value',callback); output_file(FIG/'acoustic_impedance_explorer.html',title='PRJ-15 Acoustic Mode Explorer');save(__import__('bokeh.layouts').layouts.column(slider,p))

def dirichlet_benchmark():
    """Sixth-order, locally biased finite differences on a Dirichlet test.

    The 7-point stencil differentiates degree-six local polynomials exactly;
    the N=120 continuous-profile max error is checked against 1e-10.
    """
    from math import factorial
    L=5.4;c=343.; f=45.;k=2*np.pi*f/c; rows=[]
    for N in [30,60,120]:
        x=np.linspace(0,L,N);dx=x[1]-x[0]; A=np.zeros((N,N));b=np.zeros(N)
        A[0,0]=1;b[0]=1;A[-1,-1]=1;b[-1]=0
        for i in range(1,N-1):
            first=max(0,min(i-3,N-7));ids=np.arange(first,first+7)
            u=(x[ids]-x[i])/dx
            V=np.array([[v**m/factorial(m) for v in u] for m in range(7)])
            rhs=np.zeros(7);rhs[2]=1.0
            weights=np.linalg.solve(V,rhs)/dx**2
            A[i,ids]=weights;A[i,i]+=k*k
        p=gaussian_elimination(A,b); exact=np.sin(k*(L-x))/np.sin(k*L)
        rows.append({'N':N,'stencil_order':6,'frequency_hz':f,'max_abs_error_continuous':np.max(np.abs(p-exact)),'rms_error_continuous':np.sqrt(np.mean((p-exact)**2)),'passes_1e-10':np.max(np.abs(p-exact))<1e-10})
    pd.DataFrame(rows).to_csv(DATA/'dirichlet_benchmark.csv',index=False)
    # Verify rigid-wall limit using gamma -> infinity, in the brief's mode indexing.
    limit=[]
    target=(np.arange(1,6)-.5)*np.pi
    for g in [1e2,1e3,1e4,1e5]:
        zs=first_roots(AcousticModel(L,c,g))
        limit.append({'gamma':g,'max_abs_z_difference':np.max(np.abs(zs-target))})
    pd.DataFrame(limit).to_csv(DATA/'rigid_wall_limit.csv',index=False)

class AnalysisRunner:
    """Coordinates the assigned parameter sweeps and all saved outputs."""
    def run(self):
        roots=roots_and_solvers();interpolation_work();differentiation_work();dashboard(roots);dirichlet_benchmark()
        print('Generated CSVs:',*[p.name for p in sorted(DATA.glob('*.csv'))],sep='\n  ')
        print('Generated figures:',*[p.name for p in sorted(FIG.glob('*.png'))],sep='\n  ')

def main(): return AnalysisRunner().run()
if __name__=='__main__':main()
