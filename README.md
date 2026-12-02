# PRJ-15 — Acoustic Room Modes and Filter Calibration

Numerical analysis package for CS 2220 using the assigned 5.40 m duct, sound speed 343 m/s, wall parameters γ={0.5, 2, 5, 15}, source frequencies {45, 95, 160} Hz, 30/60/120 nodes, 20 Hz–20 kHz calibration band, and second-order filter cases Q={0.7071, 2.5}.

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python src/run_analysis.py
```

Or execute `notebooks/main_analysis.ipynb` from the repository root. The run generates CSVs in `data/`, six 320-DPI Matplotlib figures and an independent Bokeh dashboard in `figures/`.

## Implemented methods

- Custom Gaussian elimination with partial pivoting; custom pivoted LU factorization and triangular substitutions; Jacobi, Gauss–Seidel, and SOR.
- Bisection, secant, and Newton root finding for the pole-free residual `z sin(z) − γ cos(z)`.
- Lagrange and Newton divided-difference interpolation on uniform-Hz, uniform-log, and Chebyshev-log nodes.
- Forward, backward, and central finite differences; analytic second-order low-pass group delay; h-sweep and Taylor phase analysis.
- Pandas CSV summaries, Matplotlib plots, Bokeh gamma-controlled mode explorer.

The calibration response is a **synthetic declared test function**, not measured microphone data. The one-dimensional model uses a uniform duct, harmonic forcing, and the Robin convention `p'(0)=0`, `p'(L)+(γ/L)p(L)=0`; limitations are described in the report.

## Verified numerical findings

- All 60 root-finder cases (20 modal roots × 3 methods) converged; the largest pole-free residual was below 9.3e-13.
- At N=120 the sixth-order Dirichlet pressure benchmark had maximum continuous-profile error 1.65e-11, below the 1e-10 target.
- Central-difference group delay achieved 12.51 relative digits for Q=0.7071 and 11.56 for Q=2.5 at the measured optimal step sizes.
- The degree-13 Chebyshev-log calibration interpolant had 0.714 dB maximum error against the synthetic test curve; uniform-Hz global polynomials were unstable on this logarithmic band.
- Custom direct solvers converged on all nine assigned grid/frequency cases. Jacobi, Gauss–Seidel and SOR (ω=1.55) did not converge within the 400-iteration cap for those Helmholtz matrices.

Run the verification checks with `python tests/verify.py`.

## Outputs

- `data/linear_solver_results.csv`, `condition_spectrum.csv`
- `data/eigenfrequencies.csv`, `root_finding.csv`
- `data/interpolation_errors.csv`
- `data/group_delay_h_sweep.csv`, `group_delay_optimum.csv`
- `data/dirichlet_benchmark.csv`, `rigid_wall_limit.csv`
- `figures/fig1_pressure.png` through `figures/fig6_error_taylor.png`
- `figures/acoustic_impedance_explorer.html`

## Repository

Required public repository name: `cs2220-project-30210256582`. Public URL: https://github.com/nguyenvantunh/cs2220-project-30210256582 (public repository; content synchronization requires the owner's GitHub authentication).
