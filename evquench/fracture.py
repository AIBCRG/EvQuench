"""Thermo-elastic random spring lattice with brittle bond failure.

Model
-----
* Geometrically disordered triangular lattice of central-force springs
  (spacing a, nodes perturbed by up to +-`disorder` a), periodic in x.
* The period itself is free: a macroscopic strain DOF `e` scales the periodic
  offset, so the window behaves like part of a long slab that may expand or
  contract freely (zero mean axial force), as in edge-quenched slab tests.
* Small-strain linear elasticity. Bond b between nodes p, q:
      elongation   d_b = n_b . (u_q - u_p + s_b W e x_hat)
      mech. strain eps_b = d_b / L_b - alpha * dT_b,   dT_b = mean(T_p,T_q) - T0
* A bond breaks irreversibly when eps_b > eps_c,b (tension only).
  eps_c,b = kappa * (sigma_f / E) * X_b,   X_b ~ Weibull(m), mean 1.
  kappa = N_h^(1/m) is fixed analytically so that the weakest-link uniaxial
  strength of a lattice of the simulated size equals sigma_f (no fitting to any
  thermal-shock data).
* Within one thermal time step, breaking proceeds quasi-statically: at each
  sub-iteration the most overloaded bond in every neighbourhood (radius
  `nms_radius` a) is broken and the lattice re-equilibrated (warm-started,
  AMG-preconditioned CG), until no bond is overloaded.
* Timing: a bond overloaded by the thermal load alone gets its own threshold
  crossing time (linear interpolation in the step). A bond broken only because
  of stress redistribution inherits time from the nearest bond broken earlier in
  the same step plus distance / v_crack, with v_crack = f_v * c_R.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from scipy.special import gamma


@dataclass
class LatticeConfig:
    ncol: int = 256               # nodes per row (a = W / ncol)
    disorder: float = 0.2         # node position perturbation (fraction of a)
    nms_radius: float = 2.5       # neighbourhood radius for parallel breaking (in a)
    crack_speed_frac: float = 0.4  # v_crack / c_R
    cg_rtol: float = 1e-8
    max_sub_iter: int = 3000
    max_lowrank: int = 400


class SpringLattice:
    def __init__(self, W, H, mat, T0, cfg: LatticeConfig = LatticeConfig(), rng=None):
        rng = np.random.default_rng() if rng is None else rng
        self.cfg = cfg
        self.mat = mat
        self.W, self.H, self.T0 = W, H, T0
        a = W / cfg.ncol
        self.a = a
        dyl = a * np.sqrt(3) / 2
        nr = int(np.floor(H / dyl)) + 1
        nc = cfg.ncol
        self.nr, self.nc = nr, nc
        jj, ii = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
        x = (ii + 0.5 * (jj % 2)) * a
        y = jj * dyl
        y = y * (H / y.max())            # stretch slightly so last row sits at y = H
        # geometric disorder (keep boundary rows on their lines in y)
        px = rng.uniform(-cfg.disorder, cfg.disorder, x.shape) * a
        py = rng.uniform(-cfg.disorder, cfg.disorder, y.shape) * a
        py[0, :] = 0.0
        py[-1, :] = 0.0
        self.X = np.stack([(x + px).ravel() % W, (y + py).ravel()], axis=1)
        N = nr * nc
        self.N = N
        node = (jj * nc + ii)
        # ---- bonds -------------------------------------------------------
        P, Q, S = [], [], []
        # east neighbours
        p = node.ravel()
        qi = (ii + 1) % nc
        q = (jj * nc + qi).ravel()
        s = np.where(ii.ravel() + 1 >= nc, 1, 0)
        P.append(p); Q.append(q); S.append(s)
        # upper neighbours
        for (de, do) in [(-1, 0), (0, 1)]:   # (even-row offset, odd-row offset)
            m = jj < nr - 1
            off = np.where(jj % 2 == 0, de, do)
            qi = ii + off
            s = np.zeros_like(qi)
            s[qi < 0] = -1
            s[qi >= nc] = 1
            qi = qi % nc
            q = ((jj + 1) * nc + qi)
            P.append(node[m]); Q.append(q[m]); S.append(s[m])
        self.P = np.concatenate(P)
        self.Q = np.concatenate(Q)
        self.S = np.concatenate(S).astype(float)
        d = self.X[self.Q] - self.X[self.P]
        d[:, 0] += self.S * W
        L = np.linalg.norm(d, axis=1)
        self.L = L
        self.n = d / L[:, None]
        self.mid = self.X[self.P] + 0.5 * d
        self.mid[:, 0] %= W
        nb = len(L)
        self.nb = nb
        # ---- strength ---------------------------------------------------
        m_w = mat.weibull_m
        lam = 1.0 / gamma(1 + 1 / m_w)                 # Weibull scale for mean 1
        X = lam * rng.weibull(m_w, nb)
        horiz = np.abs(self.n[:, 0]) > 0.8
        N_h = int(horiz.sum())
        self.kappa = N_h ** (1.0 / m_w)
        self.eps_c = self.kappa * (mat.sigma_f / mat.E) * X
        self.alive = np.ones(nb, bool)
        # ---- B matrix: elongation = B @ [u ; e] ---------------------------
        ndof = 2 * N + 1
        self.ndof = ndof
        r = np.arange(nb)
        rows = np.concatenate([r, r, r, r, r])
        cols = np.concatenate([2 * self.Q, 2 * self.Q + 1, 2 * self.P, 2 * self.P + 1,
                               np.full(nb, 2 * N)])
        vals = np.concatenate([self.n[:, 0], self.n[:, 1], -self.n[:, 0], -self.n[:, 1],
                               self.S * W * self.n[:, 0]])
        self.B = sp.csr_matrix((vals, (rows, cols)), shape=(nb, ndof))
        self.BT = self.B.T.tocsr()
        self.kb = 1.0 / L * a                          # spring stiffness ~ 1/L (uniform modulus)
        # rigid translations are removed by a tiny diagonal regularisation
        # (the thermal load is self-equilibrated, so it does not excite them)
        self.reg = 1e-6 * self.kb.mean()
        self._factorize()
        self.u = np.zeros(ndof)
        self.r_prev = np.zeros(nb)
        self.n_factor = 0
        # crack speed
        cs = np.sqrt(mat.E / (2 * (1 + mat.nu) * mat.rho))
        self.c_R = cs * (0.862 + 1.14 * mat.nu) / (1 + mat.nu)
        self.v_crack = cfg.crack_speed_frac * self.c_R
        self.tree = cKDTree(self.mid, boxsize=[W, H + 10 * a])
        # outputs
        self.break_time = np.full(nb, np.nan)
        self.break_cascade = np.full(nb, -1, int)
        self.break_selfdriven = np.zeros(nb, bool)
        self.n_cascades = 0
        self.dT_bond = np.zeros(nb)

    # -----------------------------------------------------------------
    def _assemble(self, alive):
        kd = sp.diags(self.kb * alive)
        K = (self.BT @ kd @ self.B).tocsr()
        return (K + self.reg * sp.identity(self.ndof, format="csr")).tocsc()

    def _factorize(self):
        K = self._assemble(self.alive)
        self.lu = spla.splu(K, permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True))
        self.n_factor = getattr(self, "n_factor", 0) + 1
        # Woodbury bookkeeping for bonds broken since this factorisation
        self.wb_bonds = []
        self.wb_Z = np.zeros((self.ndof, 0))

    def _register_breaks(self, bonds):
        """Exact low-rank update: K = K_f - U D U^T with U = B_d^T."""
        if not len(bonds):
            return
        if len(self.wb_bonds) + len(bonds) > self.cfg.max_lowrank:
            self._factorize()
            return
        U = self.B[np.asarray(bonds)].T.toarray()
        Z = self.lu.solve(U)
        self.wb_bonds.extend(int(b) for b in bonds)
        self.wb_Z = np.hstack([self.wb_Z, Z])
        Bd = self.B[np.asarray(self.wb_bonds)]
        S = np.diag(1.0 / self.kb[self.wb_bonds]) - Bd @ self.wb_Z
        self.wb_Bd = Bd
        self.wb_S = S

    def _matvec(self, v):
        out = self.BT @ ((self.kb * self.alive) * (self.B @ v))
        out += self.reg * v
        return out

    def bond_dT(self, T_nodes):
        return 0.5 * (T_nodes[self.P] + T_nodes[self.Q]) - self.T0

    def _solve(self, dT):
        """Direct solve with the LU factor of a recent stiffness matrix plus an
        exact Woodbury correction for bonds broken since that factorisation."""
        th = self.mat.alpha * dT * self.L
        F = self.BT @ ((self.kb * self.alive) * th)
        y = self.lu.solve(F)
        if self.wb_bonds:
            c = np.linalg.solve(self.wb_S, self.wb_Bd @ y)
            y = y + self.wb_Z @ c
        self.u = y
        return y

    def mech_strain(self, dT, u=None):
        u = self.u if u is None else u
        return (self.B @ u) / self.L - self.mat.alpha * dT

    def opening(self):
        """Crack opening of broken bonds [m] (elongation beyond stress-free length)."""
        el = self.B @ self.u - self.mat.alpha * self.dT_bond * self.L
        w = np.where(self.alive, 0.0, np.maximum(el, 0.0))
        return w

    # -----------------------------------------------------------------
    def step(self, T_nodes, t0, t1, allow_break=True):
        """Advance mechanics from t0 to t1 with node temperatures T_nodes (at t1).
        Returns list of bonds broken in this step."""
        dT = self.bond_dT(T_nodes)
        self.dT_bond = dT
        self._solve(dT)
        eps = self.mech_strain(dT)
        r1 = np.where(self.alive, eps / self.eps_c, 0.0)
        broken_now = []
        if allow_break and (r1 > 1).any():
            r0 = self.r_prev
            self_driven = r1 > 1
            frac = np.clip((1 - r0) / np.maximum(r1 - r0, 1e-12), 0, 1)
            t_own = t0 + frac * (t1 - t0)
            order_mid = []
            order_t = []
            order_c = []
            it = 0
            r = r1
            while (r > 1).any() and it < self.cfg.max_sub_iter:
                cand = np.flatnonzero(r > 1)
                cand = cand[np.argsort(-r[cand])]
                chosen = []
                taken_pts = []
                if len(cand) == 1:
                    chosen = [cand[0]]
                else:
                    rad = self.cfg.nms_radius * self.a
                    for b in cand:
                        if taken_pts:
                            dd = self.mid[b] - np.array(taken_pts)
                            dd[:, 0] = (dd[:, 0] + self.W / 2) % self.W - self.W / 2
                            if (np.einsum("ij,ij->i", dd, dd) < rad * rad).any():
                                continue
                        chosen.append(b)
                        taken_pts.append(self.mid[b])
                for b in chosen:
                    if self_driven[b] or not order_mid:
                        tb = t_own[b]
                        if order_mid and not self_driven[b]:
                            tb = t1
                        cas = None
                        if order_mid:
                            # merge with an existing cascade if adjacent
                            dd = np.array(order_mid) - self.mid[b]
                            dd[:, 0] = (dd[:, 0] + self.W / 2) % self.W - self.W / 2
                            dist = np.sqrt(np.einsum("ij,ij->i", dd, dd))
                            j = int(np.argmin(dist))
                            if dist[j] < 1.5 * self.a and order_t[j] <= tb:
                                cas = order_c[j]
                                tb = max(tb, order_t[j] + dist[j] / self.v_crack)
                        if cas is None:
                            cas = self.n_cascades
                            self.n_cascades += 1
                    else:
                        dd = np.array(order_mid) - self.mid[b]
                        dd[:, 0] = (dd[:, 0] + self.W / 2) % self.W - self.W / 2
                        dist = np.sqrt(np.einsum("ij,ij->i", dd, dd))
                        j = int(np.argmin(dist))
                        tb = order_t[j] + dist[j] / self.v_crack
                        cas = order_c[j]
                    tb = min(tb, t1)
                    self.alive[b] = False
                    self.break_time[b] = tb
                    self.break_cascade[b] = cas
                    self.break_selfdriven[b] = bool(self_driven[b])
                    order_mid.append(self.mid[b].copy())
                    order_t.append(tb)
                    order_c.append(cas)
                    broken_now.append(b)
                self._register_breaks(chosen)
                self._solve(dT)
                eps = self.mech_strain(dT)
                r = np.where(self.alive, eps / self.eps_c, 0.0)
                it += 1
            r1 = r
        self.r_prev = r1
        return broken_now

    # -----------------------------------------------------------------
    def crack_segments(self, bonds=None):
        """Dual (crack-face) segments of broken bonds: returns (N,2,2) endpoints."""
        b = np.flatnonzero(~self.alive) if bonds is None else np.asarray(bonds)
        tvec = np.stack([-self.n[b, 1], self.n[b, 0]], axis=1)
        half = (self.L[b] / np.sqrt(3) / 2)[:, None] * 1.05
        p0 = self.mid[b] - half * tvec
        p1 = self.mid[b] + half * tvec
        return np.stack([p0, p1], axis=1), b

    def interp_nodes(self, Tgrid, geom):
        """Bilinear interpolation of a cell-centred temperature grid onto nodes."""
        from scipy.ndimage import map_coordinates
        fx = self.X[:, 0] / geom.dx - 0.5
        fy = self.X[:, 1] / geom.dy - 0.5
        Tpad = np.concatenate([Tgrid[:, -1:], Tgrid, Tgrid[:, :1]], axis=1)
        return map_coordinates(Tpad, [np.clip(fy, 0, geom.ny - 1), fx + 1], order=1, mode="nearest")
