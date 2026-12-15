"""Event-sensor model (Prophesee EVK4 / Sony IMX636-like).

Per pixel:
  x(t) = log(r(t))                     photo-electron rate r [e-/s] (incl. dark current)
  tau(r) = tau_min + Q_tau / r         photoreceptor time constant (slow in the dark)
  dy/dt = (x - y) / tau                first-order photoreceptor/source-follower low pass
  ON event  when y - ref >= +C_on,i  ;  OFF event when y - ref <= -C_off,i  ; ref += -/+C
  C_on,i, C_off,i ~ N(C, sigma_C)      fixed-pattern threshold mismatch
  refractory period t_ref              (caps the number of events per interval)
  shot-noise events                    rate nu = f3dB/sqrt(3) exp(-C^2 / (2 sigma_log^2)),
                                       sigma_log^2 = 1 / (2 tau r)   (shot noise over tau)
  leak events                          ON, rate r_leak
  timestamps                           1 us
  event-rate controller (ERC)          random drop above a maximum rate

Between two key frames the input log-rate is linear in time, for which the
filter has the exact solution  y(u) = A + s u + D exp(-u / tau). Crossing times
are found by Newton iteration on that expression, so latency and smearing of
fast steps (crack openings) are reproduced exactly regardless of key-frame spacing.

Values marked [assumed] are typical published IMX636 figures or engineering
estimates; all are exposed and swept in the robustness study.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class SensorConfig:
    width: int = 1280
    height: int = 720
    C: float = 0.20               # nominal contrast threshold (log units)       [assumed]
    sigma_C: float = 0.03         # threshold mismatch                           [assumed]
    t_ref: float = 50e-6          # refractory period [s]                         [assumed]
    tau_min: float = 20e-6        # fastest photoreceptor time constant [s]      [assumed]
    Q_tau: float = 80.0           # tau = tau_min + Q_tau / r  [electrons]       [assumed: ~220 us latency @ ~4e5 e-/s]
    r_leak: float = 0.05          # leak (ON) event rate per pixel [Hz]          [assumed]
    noise_scale: float = 0.05     # multiplier on modelled shot-noise rate; 0.05 gives ~0.5-1 Hz/px,
                                  # in line with typical reported IMX636 background activity [assumed]
    erc_max_rate: float = 50e6    # event-rate-controller limit [ev/s]           [assumed]
    erc_bin: float = 100e-6
    t_res: float = 1e-6           # timestamp resolution


LABEL_THERMAL, LABEL_CRACK, LABEL_NOISE = 0, 1, 2


class EventSensor:
    def __init__(self, cfg: SensorConfig = SensorConfig(), rng=None):
        self.cfg = cfg
        self.rng = np.random.default_rng() if rng is None else rng
        n = cfg.width * cfg.height
        self.C_on = np.clip(self.rng.normal(cfg.C, cfg.sigma_C, n), 0.05, None)
        self.C_off = np.clip(self.rng.normal(cfg.C, cfg.sigma_C, n), 0.05, None)
        self.y = None        # filtered log intensity
        self.yc = None       # filtered crack component (for labels)
        self.ref = None
        self.x_prev = None
        self.c_prev = None
        self.r_prev = None
        self.t_prev = None
        self.chunks = []
        self.stats = dict(n_signal=0, n_noise=0, n_dropped=0)
        self.count_only = False          # if True, only per-pixel ON/OFF counts are kept
        self.cnt_on = np.zeros(n, np.int64)
        self.cnt_off = np.zeros(n, np.int64)

    def tau(self, r):
        return self.cfg.tau_min + self.cfg.Q_tau / np.maximum(r, 1e-6)

    def reset(self, t, r, r_nocrack):
        x = np.log(r).ravel()
        self.y = x.copy()
        self.ref = x.copy()
        self.x_prev = x.copy()
        self.c_prev = (x - np.log(r_nocrack).ravel())
        self.yc = self.c_prev.copy()
        self.r_prev = r.ravel().copy()
        self.t_prev = t

    # ------------------------------------------------------------------
    @staticmethod
    def _yfun(u, A, s, D, tau):
        return A + s * u + D * np.exp(-u / tau)

    def _crossings(self, idx, level, u_lo, u_hi, A, s, D, tau):
        """Newton solve y(u) = level on [u_lo, u_hi] (monotone there)."""
        y_lo = self._yfun(u_lo, A, s, D, tau)
        y_hi = self._yfun(u_hi, A, s, D, tau)
        frac = np.clip((level - y_lo) / np.where(np.abs(y_hi - y_lo) > 1e-12, y_hi - y_lo, 1e-12), 0, 1)
        u = u_lo + frac * (u_hi - u_lo)
        for _ in range(6):
            g = self._yfun(u, A, s, D, tau) - level
            dg = s - D / tau * np.exp(-u / tau)
            step = g / np.where(np.abs(dg) > 1e-15, dg, 1e-15)
            u = np.clip(u - step, u_lo, u_hi)
        return u

    def _emit_segment(self, pix, u_lo, u_hi, A, s, D, tau, t0, dt):
        """Emit threshold crossings for pixels `pix` on a monotone segment."""
        cfg = self.cfg
        y_end = self._yfun(u_hi, A, s, D, tau)
        out_t, out_p, out_pix = [], [], []
        ref = self.ref[pix]
        for pol in (1, -1):
            if pol == 1:
                Cp = self.C_on[pix]
                n = np.floor((y_end - ref) / Cp)
            else:
                Cp = self.C_off[pix]
                n = np.floor((ref - y_end) / Cp)
            n = np.maximum(n, 0).astype(np.int64)
            seg_len = np.maximum(u_hi - u_lo, 0)
            nmax = 1 + np.floor(seg_len / cfg.t_ref).astype(np.int64)
            n_emit = np.minimum(n, nmax)
            m = n > 0
            if not m.any():
                continue
            # reference moves by the full number of crossings (as in hardware the
            # pixel would fire again right after the refractory period)
            ref = np.where(m, ref + pol * n * Cp, ref)
            k = np.flatnonzero(n_emit > 0)
            if len(k) == 0:
                continue
            rep = n_emit[k]
            kk = np.repeat(k, rep)
            order = np.arange(rep.sum()) - np.repeat(np.cumsum(rep) - rep, rep) + 1
            # spread emitted crossings evenly over the n crossings when capped
            stride = np.repeat(np.maximum(n[k] // n_emit[k], 1), rep)
            lev_idx = order * stride
            level = self.ref[pix][kk] + pol * lev_idx * Cp[kk]
            u = self._crossings(None, level, u_lo[kk], u_hi[kk], A[kk], s[kk], D[kk], tau[kk])
            out_t.append(t0 + u)
            out_p.append(np.full(len(u), pol, np.int8))
            out_pix.append(pix[kk])
        self.ref[pix] = ref
        return out_t, out_p, out_pix

    def advance(self, t1, r, r_nocrack):
        """Advance from the previous key frame to t1 (rate images r, r_nocrack)."""
        cfg = self.cfg
        t0 = self.t_prev
        dt = t1 - t0
        x1 = np.log(r).ravel()
        c1 = x1 - np.log(r_nocrack).ravel()
        if dt <= 0:
            # instantaneous change of the input (crack opening at a key time)
            self.x_prev = x1
            self.c_prev = c1
            self.r_prev = r.ravel().copy()
            return
        x0 = self.x_prev
        tau = self.tau(np.sqrt(self.r_prev * r.ravel()))
        s = (x1 - x0) / dt
        A = x0 - tau * s
        D = self.y - x0 + tau * s
        ed = np.exp(-dt / tau)
        y1 = x1 - tau * s + D * ed
        # crack component filtered the same way (used only for labels)
        sc = (c1 - self.c_prev) / dt
        yc1 = c1 - tau * sc + (self.yc - self.c_prev + tau * sc) * ed
        dyc = yc1 - self.yc
        dy_tot = y1 - self.y
        # extremum inside the interval?  y'(u) = s - D/tau e^{-u/tau} = 0
        with np.errstate(divide="ignore", invalid="ignore"):
            q = s * tau / D
            u_ext = np.where((q > ed) & (q < 1), -tau * np.log(q), np.nan)
        has_ext = np.isfinite(u_ext)
        y_ext = np.where(has_ext, self._yfun(np.nan_to_num(u_ext), A, s, D, tau), y1)
        # candidate pixels: something can cross
        Cmin = np.minimum(self.C_on, self.C_off)
        cand = (np.abs(y1 - self.ref) >= Cmin) | (has_ext & (np.abs(y_ext - self.ref) >= Cmin))
        pix = np.flatnonzero(cand)
        ts, ps, pxs = [], [], []
        if len(pix):
            he = has_ext[pix]
            # segment 1: [0, u_ext] for extremum pixels, [0, dt] otherwise
            u_hi1 = np.where(he, u_ext[pix], dt)
            o = self._emit_segment(pix, np.zeros(len(pix)), u_hi1, A[pix], s[pix], D[pix], tau[pix], t0, dt)
            ts += o[0]; ps += o[1]; pxs += o[2]
            pe = pix[he]
            if len(pe):
                o = self._emit_segment(pe, u_ext[pe], np.full(len(pe), dt), A[pe], s[pe], D[pe], tau[pe], t0, dt)
                ts += o[0]; ps += o[1]; pxs += o[2]
        if ts:
            t_ev = np.concatenate(ts)
            p_ev = np.concatenate(ps)
            pix_ev = np.concatenate(pxs)
            crackish = (np.abs(dyc) > 0.5 * np.abs(dy_tot)) & (np.abs(dyc) > 0.02)
            lab = np.where(crackish[pix_ev], LABEL_CRACK, LABEL_THERMAL).astype(np.int8)
            self._store(t_ev, pix_ev, p_ev, lab)
            self.stats["n_signal"] += len(t_ev)
        # ---- noise events -------------------------------------------------
        rr = np.sqrt(self.r_prev * r.ravel())
        sig2 = 1.0 / (2 * tau * rr)
        f3 = 1.0 / (2 * np.pi * tau)
        Cm = 0.5 * (self.C_on + self.C_off)
        nu = cfg.noise_scale * f3 / np.sqrt(3) * np.exp(-Cm ** 2 / (2 * sig2))
        lam = (2 * nu + cfg.r_leak) * dt
        nn = self.rng.poisson(lam)
        k = np.flatnonzero(nn)
        if len(k):
            pix_n = np.repeat(k, nn[k])
            t_n = t0 + self.rng.random(len(pix_n)) * dt
            p_leak = cfg.r_leak / (2 * nu[pix_n] + cfg.r_leak)
            u = self.rng.random(len(pix_n))
            p_n = np.where(u < p_leak + (1 - p_leak) * 0.5, 1, -1).astype(np.int8)
            self._store(t_n, pix_n, p_n, np.full(len(pix_n), LABEL_NOISE, np.int8))
            self.stats["n_noise"] += len(pix_n)
        self.y = y1
        self.yc = yc1
        self.x_prev = x1
        self.c_prev = c1
        self.r_prev = r.ravel().copy()
        self.t_prev = t1

    def _store(self, t, pix, p, lab):
        if self.count_only:
            n = self.cnt_on.size
            self.cnt_on += np.bincount(pix[p > 0], minlength=n)
            self.cnt_off += np.bincount(pix[p < 0], minlength=n)
            return
        self.chunks.append((np.round(t / self.cfg.t_res).astype(np.int64),
                            pix.astype(np.int64), p, lab))

    def events(self):
        """Return sorted events as a structured array (after ERC)."""
        cfg = self.cfg
        if not self.chunks:
            return np.zeros(0, dtype=EVENT_DTYPE)
        t = np.concatenate([c[0] for c in self.chunks])
        pix = np.concatenate([c[1] for c in self.chunks])
        p = np.concatenate([c[2] for c in self.chunks])
        lab = np.concatenate([c[3] for c in self.chunks])
        o = np.argsort(t, kind="stable")
        t, pix, p, lab = t[o], pix[o], p[o], lab[o]
        # event-rate controller
        binw = int(round(cfg.erc_bin / cfg.t_res))
        cap = cfg.erc_max_rate * cfg.erc_bin
        b = t // binw
        counts = np.bincount(b - b.min())
        over = counts > cap
        if over.any():
            keep_p = np.minimum(1.0, cap / np.maximum(counts, 1))[b - b.min()]
            keep = self.rng.random(len(t)) < keep_p
            self.stats["n_dropped"] = int((~keep).sum())
            t, pix, p, lab = t[keep], pix[keep], p[keep], lab[keep]
        ev = np.zeros(len(t), dtype=EVENT_DTYPE)
        ev["t"] = t
        ev["x"] = pix % cfg.width
        ev["y"] = pix // cfg.width
        ev["p"] = p
        ev["label"] = lab
        return ev


EVENT_DTYPE = np.dtype([("t", np.int64), ("x", np.uint16), ("y", np.uint16),
                        ("p", np.int8), ("label", np.int8)])
