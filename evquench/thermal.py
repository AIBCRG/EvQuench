"""Transient 2D heat conduction in an edge-quenched ceramic plate.

Geometry (plate face, as seen by the camera):
    x in [0, W)  periodic (the field of view is a window on a long slab)
    y in [0, H]  y = 0 is the quenched edge, y = H is insulated
The plate has thickness b; its two faces lose heat to the surroundings by
radiation + natural convection, entering the 2D equation as a volumetric sink
(fin approximation, valid because b << the in-plane length scales).

    rho cp dT/dt = div(k grad T) - (2/b) [h_rad(T)(T - Ta) + h_air (T - Ta)]

Quenched edge (Robin):   -k dT/dy = h_q(T_s, x) (T_s - T_c)

Discretisation: cell-centred finite volumes, backward Euler, properties and
boundary coefficients lagged one step (semi-implicit, unconditionally stable).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

SIGMA_SB = 5.670374419e-8


# ---------------------------------------------------------------------------
# Quench-medium heat-transfer models  h(T_surface)  [W/m^2/K]
# ---------------------------------------------------------------------------
# Representative boiling curve for a quench into sub-cooled (~20 C) water:
# natural convection -> nucleate boiling peak -> transition -> film boiling.
# (surface temperature in C, h in W/m^2/K), log-interpolated.
_WATER_BOIL_TABLE = np.array([
    [20.0, 1.0e3],
    [100.0, 3.0e3],
    [150.0, 2.5e4],
    [220.0, 4.0e4],
    [300.0, 2.0e4],
    [400.0, 8.0e3],
    [600.0, 4.0e3],
    [1200.0, 3.0e3],
])


def h_water_boiling(Ts_K):
    Tc = np.asarray(Ts_K) - 273.15
    return np.exp(np.interp(Tc, _WATER_BOIL_TABLE[:, 0], np.log(_WATER_BOIL_TABLE[:, 1])))


@dataclass
class CoolingModel:
    """Heat-transfer law at the quenched edge."""
    kind: str = "water_boiling"   # water_boiling | constant | dirichlet
    h_const: float = 2.0e4        # used when kind == constant
    T_coolant: float = 293.15
    patchiness: float = 0.10      # relative std of along-edge h variation
    patch_corr_len: float = 0.5e-3  # correlation length of that variation [m]

    def h(self, Ts):
        if self.kind == "water_boiling":
            return h_water_boiling(Ts)
        if self.kind == "constant":
            return np.full_like(np.asarray(Ts, float), self.h_const)
        if self.kind == "dirichlet":
            return np.full_like(np.asarray(Ts, float), 1.0e9)
        raise ValueError(self.kind)


PRESETS = {
    "water_quench": CoolingModel("constant", h_const=3.0e4),
    "water_boiling": CoolingModel("water_boiling"),
    "water_spray": CoolingModel("constant", h_const=1.0e4),
    "air_jet": CoolingModel("constant", h_const=4.0e2),
}


def smooth_random_field(n, dx, corr_len, std, rng):
    """1D periodic Gaussian random field with Gaussian spectrum."""
    if std <= 0:
        return np.ones(n)
    k = np.fft.rfftfreq(n, d=dx) * 2 * np.pi
    spec = np.exp(-0.25 * (k * corr_len) ** 2)
    noise = rng.standard_normal(n // 2 + 1) + 1j * rng.standard_normal(n // 2 + 1)
    f = np.fft.irfft(noise * spec, n=n)
    f = (f - f.mean()) / (f.std() + 1e-12)
    return np.clip(1.0 + std * f, 0.3, 3.0)


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------
@dataclass
class PlateGeometry:
    W: float = 10.24e-3      # periodic width  [m]
    H: float = 5.76e-3       # height          [m]
    b: float = 1.0e-3        # thickness       [m]
    nx: int = 256
    ny: int = 144

    @property
    def dx(self):
        return self.W / self.nx

    @property
    def dy(self):
        return self.H / self.ny

    def cell_centres(self):
        x = (np.arange(self.nx) + 0.5) * self.dx
        y = (np.arange(self.ny) + 0.5) * self.dy
        return x, y


class HeatSolver:
    def __init__(self, geom: PlateGeometry, mat, cooling: CoolingModel,
                 T0: float, T_ambient: float = 293.15, h_air: float = 10.0,
                 face_losses: bool = True, rng=None):
        self.g = geom
        self.mat = mat
        self.cool = cooling
        self.Ta = T_ambient
        self.h_air = h_air
        self.face_losses = face_losses
        rng = np.random.default_rng() if rng is None else rng
        self.patch = smooth_random_field(geom.nx, geom.dx, cooling.patch_corr_len,
                                         cooling.patchiness, rng)
        self.T = np.full((geom.ny, geom.nx), float(T0))   # [iy, ix]
        self.t = 0.0
        n = geom.nx * geom.ny
        self._n = n
        idx = np.arange(n).reshape(geom.ny, geom.nx)
        self._idx = idx
        # neighbour index arrays (periodic in x)
        self._east = np.roll(idx, -1, axis=1).ravel()
        self._west = np.roll(idx, 1, axis=1).ravel()

    # -- edge flux helpers ------------------------------------------------
    def surface_temperature(self):
        """Extrapolated temperature at the quenched edge y = 0 (per column)."""
        g = self.g
        k0 = self.mat.k(self.T[0])
        h = self.cool.h(self.T[0]) * self.patch
        # series resistance between first cell centre and coolant
        Rk = (g.dy / 2) / k0
        Rh = 1.0 / h
        q = (self.T[0] - self.cool.T_coolant) / (Rk + Rh)
        return self.T[0] - q * Rk

    def step(self, dt: float):
        g, m = self.g, self.mat
        T = self.T
        k = m.k(T)
        rc = m.rho * m.cp(T)
        dx, dy = g.dx, g.dy
        # face conductances (harmonic mean of k)
        kE = 2 * k * np.roll(k, -1, axis=1) / (k + np.roll(k, -1, axis=1))
        kN = np.zeros_like(k)
        kN[:-1] = 2 * k[:-1] * k[1:] / (k[:-1] + k[1:])
        aE = kE * dy / dx          # per unit thickness, conductance to east [W/m/K]
        aW = np.roll(aE, 1, axis=1)
        aN = kN * dx / dy
        aS = np.zeros_like(k)
        aS[1:] = aN[:-1]
        # quenched edge (row 0): Robin through half cell
        Ts = self.surface_temperature()
        h = self.cool.h(Ts) * self.patch
        aQ = dx / ((dy / 2) / k[0] + 1.0 / h)
        # face losses as linearised sink
        if self.face_losses:
            et = m.eps_total(T)
            hrad = et * SIGMA_SB * (T ** 2 + self.Ta ** 2) * (T + self.Ta)
            aF = 2.0 * (hrad + self.h_air) / g.b * dx * dy
        else:
            aF = np.zeros_like(T)
        cap = rc * dx * dy / dt
        diag = cap + aE + aW + aN + aS + aF
        diag[0] += aQ
        rhs = cap * T + aF * self.Ta
        rhs[0] += aQ * self.cool.T_coolant

        n = self._n
        idx = self._idx.ravel()
        rows = np.concatenate([idx, idx, idx])
        cols = np.concatenate([idx, self._east, self._west])
        vals = np.concatenate([diag.ravel(), -aE.ravel(), -aW.ravel()])
        # north/south (non periodic)
        nmask = np.zeros_like(k, bool)
        nmask[:-1] = True
        rows = np.concatenate([rows, idx[nmask.ravel()], idx[nmask.ravel()] + g.nx])
        cols = np.concatenate([cols, idx[nmask.ravel()] + g.nx, idx[nmask.ravel()]])
        vals = np.concatenate([vals, -aN[nmask].ravel(), -aN[nmask].ravel()])
        A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
        # CG preconditioned with the LU factor of a recent matrix (properties and
        # dt change slowly, so 1-3 iterations suffice); refactor when needed.
        its = [0]
        if getattr(self, "_lu", None) is not None:
            M = spla.LinearOperator((n, n), matvec=self._lu.solve)
            Tn, info = spla.cg(A, rhs.ravel(), x0=self.T.ravel(), rtol=1e-10, maxiter=30, M=M,
                               callback=lambda x: its.__setitem__(0, its[0] + 1))
        if getattr(self, "_lu", None) is None or info != 0 or its[0] > 6:
            self._lu = spla.splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True))
            Tn = self._lu.solve(rhs.ravel())
        self.T = Tn.reshape(g.ny, g.nx)
        self.t += dt
        return self.T

    def mean_T(self):
        return float(self.T.mean())


def time_schedule(t_end=1.0, dt0=2e-5, growth=1.045, dt_max=0.01):
    ts = [0.0]
    dt = dt0
    while ts[-1] < t_end - 1e-12:
        ts.append(min(ts[-1] + dt, t_end))
        dt = min(dt * growth, dt_max)
    return np.array(ts)


# ---------------------------------------------------------------------------
# Analytic reference: slab, constant properties, Robin at y=0, insulated y=H
# ---------------------------------------------------------------------------
def slab_robin_analytic(y, t, H, alpha_d, k, h, T0, Tc, n_terms=200):
    """Classical eigen-series solution (Carslaw & Jaeger) for a slab of thickness
    H, insulated at y = H, convective at y = 0. Returns T(y, t)."""
    from scipy.optimize import brentq
    Bi = h * H / k
    lam = []
    for n in range(n_terms):
        lo = n * np.pi + 1e-10
        hi = n * np.pi + np.pi / 2 - 1e-10
        lam.append(brentq(lambda z: z * np.tan(z) - Bi, lo, hi))
    lam = np.array(lam)
    C = 4 * np.sin(lam) / (2 * lam + np.sin(2 * lam))
    xi = (H - np.asarray(y)) / H            # distance from insulated face
    Fo = alpha_d * t / H ** 2
    theta = np.sum(C[:, None] * np.exp(-lam[:, None] ** 2 * Fo) * np.cos(lam[:, None] * xi[None, :]), axis=0)
    return Tc + (T0 - Tc) * theta
