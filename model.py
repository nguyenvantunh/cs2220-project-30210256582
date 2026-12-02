"""One-dimensional acoustic duct model for CS2220 PRJ-15."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class AcousticModel:
    L: float = 5.40
    c: float = 343.0
    gamma: float = 2.0

    def wave_number(self, frequency_hz: float) -> float:
        return 2.0 * np.pi * frequency_hz / self.c

    def residual(self, z):
        return z * np.sin(z) - self.gamma * np.cos(z)

    def residual_derivative(self, z):
        return (1.0 + self.gamma) * np.sin(z) + z * np.cos(z)

    def build_system(self, frequency_hz: float, nodes: int = 60):
        """Centered interior Helmholtz stencil; Neumann x=0 and Robin rear wall.

        The continuous boundary conditions are p'(0)=0 and
        p'(L)+(gamma/L)p(L)=0, giving z*tan(z)=gamma for homogeneous modes.
        The rear derivative uses a second-order one-sided formula.
        """
        if nodes < 5:
            raise ValueError('nodes must be at least 5')
        x = np.linspace(0.0, self.L, nodes)
        dx = x[1] - x[0]
        k = self.wave_number(frequency_hz)
        A = np.zeros((nodes, nodes), dtype=float)
        b = np.zeros(nodes, dtype=float)
        # Interior equation p'' + k^2 p = s(x); localized, unit-peak source.
        source = np.exp(-0.5 * ((x - 0.22 * self.L) / (0.045 * self.L))**2)
        for i in range(1, nodes - 1):
            A[i, i - 1] = 1 / dx**2
            A[i, i] = -2 / dx**2 + k**2
            A[i, i + 1] = 1 / dx**2
            b[i] = source[i]
        # p'(0)=0 and p'(L)+(gamma/L)p(L)=0, second-order one-sided stencils.
        A[0, 0:3] = [-3, 4, -1]
        A[0] /= 2 * dx
        A[-1, -3:] = [1, -4, 3]
        A[-1] /= 2 * dx
        A[-1, -1] += self.gamma / self.L
        return x, A, b

    def analytic_dirichlet_profile(self, frequency_hz: float, x):
        """Reference homogeneous profile for rigid/Dirichlet check (p(0)=1,p(L)=0)."""
        k = self.wave_number(frequency_hz)
        den = np.sin(k * self.L)
        if abs(den) < 1e-12:
            raise ValueError('reference frequency is singular for the Dirichlet formula')
        return np.sin(k * (self.L - x)) / den
