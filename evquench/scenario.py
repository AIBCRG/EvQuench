"""Scenario runner.

Two stages, so that optics/sensor studies can replay the same physics:

1. simulate_physics(cfg) -> PhysicsTrace
   heat flow + thermo-elastic lattice fracture; records the temperature field at
   every thermal step and a list of *key instants* (thermal steps plus the
   instants just before / after each crack burst) with the crack openings.
2. observe(trace, ObsConfig) -> Observation
   renders every key instant (radiometry + optics) and drives the event sensor
   (and stores a region of interest for the frame-camera twin).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
import numpy as np

from .materials import get_material, Material
from .thermal import PlateGeometry, HeatSolver, CoolingModel, PRESETS, time_schedule
from .fracture import SpringLattice, LatticeConfig
from .radiometry import Radiometer, OpticsConfig, FilterConfig, LedConfig
from .render import Renderer
from .sensor import EventSensor, SensorConfig


# ---------------------------------------------------------------------------
@dataclass
class PhysicsConfig:
    material: str = "alumina"
    T0_C: float = 800.0
    cooling: str = "water_quench"          # preset name or "h=<value>"
    t_end: float = 0.3
    seed: int = 0
    ncol: int = 256
    dt_max: float = 0.01
    max_keys_per_step: int = 6
    mat_override: object = None             # optional Material instance


def make_cooling(name):
    if name in PRESETS:
        c = PRESETS[name]
        return CoolingModel(c.kind, c.h_const)
    if name.startswith("h="):
        return CoolingModel("constant", h_const=float(name[2:]))
    raise ValueError(name)


@dataclass
class PhysicsTrace:
    cfg: PhysicsConfig
    mat: Material
    geom: PlateGeometry
    times: np.ndarray               # thermal step times
    T_grid: np.ndarray              # (nsteps, ny, nx) float32
    T_surface: np.ndarray           # mean quenched-edge temperature per step
    keys: list                      # [(t, i_step, frac, jump, bond_ids, w)]
    bonds: np.ndarray               # broken bond ids, ordered by break time
    break_time: np.ndarray
    break_cascade: np.ndarray
    segs: np.ndarray                # crack-face segments of broken bonds (nb,2,2)
    mid: np.ndarray
    opening_final: np.ndarray
    lattice_a: float
    seg_lookup: dict                # bond id -> row in segs
    stats: dict
    wall_time: float

    def __getstate__(self):
        d = dict(self.__dict__)
        d["mat"] = None                      # materials hold lambdas; rebuilt on load
        d["cfg"] = PhysicsConfig(**{**self.cfg.__dict__, "mat_override": None})
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        if self.mat is None:
            self.mat = get_material(self.cfg.material)

    def T_at_key(self, key):
        t, i, frac, *_ = key
        if i == 0:
            return self.T_grid[0].astype(float)
        a = self.T_grid[i - 1].astype(float)
        b = self.T_grid[i].astype(float)
        return a + frac * (b - a)


def simulate_physics(cfg: PhysicsConfig, verbose=False) -> PhysicsTrace:
    t_wall = time.time()
    rng = np.random.default_rng(cfg.seed)
    mat = cfg.mat_override if cfg.mat_override is not None else get_material(cfg.material)
    g = PlateGeometry()
    T0 = cfg.T0_C + 273.15
    hs = HeatSolver(g, mat, make_cooling(cfg.cooling), T0, rng=rng)
    lat = SpringLattice(g.W, g.H, mat, T0, LatticeConfig(ncol=cfg.ncol), rng=rng)
    ts = time_schedule(cfg.t_end, dt_max=cfg.dt_max)
    T_hist = [hs.T.astype(np.float32)]
    Ts_hist = [hs.surface_temperature().mean()]
    empty = (np.zeros(0, int), np.zeros(0))
    keys = [(0.0, 0, 1.0, False) + empty]
    w_prev = np.zeros(lat.nb)
    for i in range(1, len(ts)):
        t_a, t_b = ts[i - 1], ts[i]
        hs.step(t_b - t_a)
        Tn = lat.interp_nodes(hs.T, g)
        broken = lat.step(Tn, t_a, t_b)
        w_new = lat.opening()
        if broken:
            bt = lat.break_time[broken]
            uniq = np.unique(np.round(bt, 7))
            if len(uniq) > cfg.max_keys_per_step:
                uniq = np.unique(np.quantile(bt, np.linspace(0, 1, cfg.max_keys_per_step)))
            assigned = np.searchsorted(uniq, bt, side="left").clip(0, len(uniq) - 1)
            prev_broken = np.flatnonzero(~lat.alive)
            prev_broken = prev_broken[~np.isin(prev_broken, broken)]
            for k, tk in enumerate(uniq):
                tk = float(np.clip(tk, t_a + 1e-7, t_b - 1e-7))
                frac = (tk - t_a) / (t_b - t_a)
                before = np.asarray(broken)[assigned < k]
                after = np.asarray(broken)[assigned <= k]
                ids_b = np.concatenate([prev_broken, before])
                w_b = np.concatenate([w_prev[prev_broken], w_new[before]])
                ids_a = np.concatenate([prev_broken, after])
                w_a = np.concatenate([w_prev[prev_broken], w_new[after]])
                keys.append((tk, i, frac, False, ids_b, w_b))
                keys.append((tk, i, frac, True, ids_a, w_a))
        ids = np.flatnonzero(~lat.alive)
        keys.append((t_b, i, 1.0, False, ids, w_new[ids]))
        w_prev = w_new
        T_hist.append(hs.T.astype(np.float32))
        Ts_hist.append(hs.surface_temperature().mean())
        if verbose and (i % 25 == 0):
            print(f"  t={t_b*1e3:8.2f} ms  Ts={Ts_hist[-1]-273.15:6.0f} C  broken={len(ids)}")
    bonds = np.flatnonzero(~lat.alive)
    bonds = bonds[np.argsort(lat.break_time[bonds], kind="stable")]
    all_ids = np.arange(lat.nb)
    segs_all, _ = lat.crack_segments(all_ids)    # cheap: keep geometry of every bond for rendering
    trace = PhysicsTrace(
        cfg=cfg, mat=mat, geom=g, times=ts, T_grid=np.array(T_hist), T_surface=np.array(Ts_hist),
        keys=keys, bonds=bonds, break_time=lat.break_time[bonds], break_cascade=lat.break_cascade[bonds],
        segs=segs_all[bonds], mid=lat.mid[bonds], opening_final=lat.opening()[bonds],
        lattice_a=lat.a, seg_lookup=None,
        stats=dict(n_broken=int(len(bonds)), n_cascades=int(lat.n_cascades), kappa=float(lat.kappa),
                   v_crack=float(lat.v_crack), n_keys=len(keys)),
        wall_time=time.time() - t_wall)
    trace._segs_all = segs_all.astype(np.float32)
    return trace


# ---------------------------------------------------------------------------
@dataclass
class ObsConfig:
    eps_cav: float = 0.9
    filter_center: float = 850e-9
    filter_kind: str = "bandpass"
    led: bool = False
    led_irradiance: float = 10.0
    qe_scale: float = 1.0
    sensor: SensorConfig = field(default_factory=SensorConfig)
    optics: OpticsConfig = field(default_factory=OpticsConfig)
    seed: int = 1000
    roi: tuple = (720 - 160, 720, 512, 768)   # (r0, r1, c0, c1) kept for the frame-camera twin
    keep_roi: bool = True
    mat_override: object = None


@dataclass
class Observation:
    cfg: ObsConfig
    events: np.ndarray
    key_times: np.ndarray
    roi_logr: np.ndarray | None
    roi_logr_nocrack: np.ndarray | None
    crack_mask: np.ndarray
    crack_init_map: np.ndarray
    stats: dict
    wall_time: float
    psf_sigma_px: float
    r_led0: float


def gt_maps(trace: PhysicsTrace, width=1280, height=720, with_opening=False):
    g = trace.geom
    pxo, pyo = g.W / width, g.H / height
    mask = np.zeros((height, width), bool)
    init = np.full((height, width), np.inf)
    wmap = np.zeros((height, width))
    if len(trace.bonds):
        s = np.linspace(0, 1, 7)
        P = trace.segs[:, 0, None, :] + (trace.segs[:, 1, None, :] - trace.segs[:, 0, None, :]) * s[None, :, None]
        px = np.clip((P[..., 0] % g.W / pxo).astype(int), 0, width - 1)
        py = np.clip(((g.H - P[..., 1]) / pyo).astype(int), 0, height - 1)
        mask[py.ravel(), px.ravel()] = True
        tb = np.repeat(trace.break_time[:, None], len(s), axis=1)
        np.minimum.at(init, (py.ravel(), px.ravel()), tb.ravel())
        wb = np.repeat(trace.opening_final[:, None], len(s), axis=1)
        np.maximum.at(wmap, (py.ravel(), px.ravel()), wb.ravel())
    if with_opening:
        return mask, init, wmap
    return mask, init


def observe(trace: PhysicsTrace, ocfg: ObsConfig = ObsConfig(), verbose=False) -> Observation:
    t_wall = time.time()
    mat = ocfg.mat_override if ocfg.mat_override is not None else trace.mat
    R = Radiometer(optics=ocfg.optics, filt=FilterConfig(kind=ocfg.filter_kind, center=ocfg.filter_center),
                   led=LedConfig(enabled=ocfg.led, irradiance=ocfg.led_irradiance), qe_scale=ocfg.qe_scale)
    sc = ocfg.sensor
    rend = Renderer(trace.geom, R, mat, sc.width, sc.height, eps_cav=ocfg.eps_cav)
    sens = EventSensor(sc, rng=np.random.default_rng(ocfg.seed))
    segs_all = trace._segs_all
    r0, r1, c0, c1 = ocfg.roi
    key_t, roi, roi_nc = [], [], []
    for n, key in enumerate(trace.keys):
        t, i, frac, jump, ids, w = key
        Timg = rend.temperature_image(trace.T_at_key(key))
        m = w > 0
        if m.any():
            f = rend.crack_fraction(segs_all[ids[m]].astype(float), w[m])
            fb = rend.blur(f)
        else:
            fb = np.zeros_like(Timg)
        r, rnc = rend.rate_image(Timg, fb)
        if n == 0:
            sens.reset(t, r, rnc)
        else:
            sens.advance(t, r, rnc)
        key_t.append(t)
        if ocfg.keep_roi:
            roi.append(np.log(r[r0:r1, c0:c1]).astype(np.float32))
            roi_nc.append(np.log(rnc[r0:r1, c0:c1]).astype(np.float32))
    ev = sens.events()
    mask, init = gt_maps(trace, sc.width, sc.height)
    return Observation(cfg=ocfg, events=ev, key_times=np.array(key_t),
                       roi_logr=np.array(roi) if roi else None,
                       roi_logr_nocrack=np.array(roi_nc) if roi_nc else None,
                       crack_mask=mask, crack_init_map=init, stats=dict(sens.stats),
                       wall_time=time.time() - t_wall, psf_sigma_px=rend.sigma_px, r_led0=R.r_led0)


# ---------------------------------------------------------------------------
def save_trace(trace: PhysicsTrace, path):
    import pickle
    with open(path, "wb") as f:
        pickle.dump(trace, f, protocol=4)


def load_trace(path) -> PhysicsTrace:
    import pickle
    with open(path, "rb") as f:
        return pickle.load(f)


def calibration_reference(ocfg: ObsConfig, T_lo_C=600.0, T_hi_C=1000.0, ramp_s=2.0, mat=None, cycles=4):
    """Uniform reference plate heated T_lo -> T_hi and cooled back (no cracks),
    observed by a sensor with the *same* fixed-pattern thresholds as `observe`
    (same seed). Returns (events, (dlog_up, dlog_down))."""
    from .materials import get_material
    mat = mat if mat is not None else get_material("sic")      # grey, high-emissivity reference
    R = Radiometer(optics=ocfg.optics, filt=FilterConfig(kind=ocfg.filter_kind, center=ocfg.filter_center),
                   led=LedConfig(enabled=False), qe_scale=ocfg.qe_scale)
    sc = ocfg.sensor
    sens = EventSensor(sc, rng=np.random.default_rng(ocfg.seed))
    sens.count_only = True
    n = 100
    t = np.linspace(0, 2 * ramp_s * cycles, 2 * n * cycles + 1)
    ph = (t % (2 * ramp_s)) / ramp_s
    Tc = np.where(ph <= 1, T_lo_C + (T_hi_C - T_lo_C) * ph, T_hi_C - (T_hi_C - T_lo_C) * (ph - 1)) + 273.15
    shape = (sc.height, sc.width)
    for k, (tk, Tk) in enumerate(zip(t, Tc)):
        r = np.full(shape, R.pixel_rate(np.array([Tk]), mat)[0])
        if k == 0:
            sens.reset(tk, r, r)
        else:
            sens.advance(tk, r, r)
    lr = np.log(R.pixel_rate(np.array([T_lo_C + 273.15, T_hi_C + 273.15]), mat))
    d = (lr[1] - lr[0]) * cycles
    on = sens.cnt_on.astype(float); off = sens.cnt_off.astype(float)
    C_on = np.where(on >= 5, d / np.maximum(on, 1), np.nan)
    C_off = np.where(off >= 5, d / np.maximum(off, 1), np.nan)
    C_on = np.where(np.isnan(C_on), np.nanmedian(C_on), C_on).reshape(sc.height, sc.width)
    C_off = np.where(np.isnan(C_off), np.nanmedian(C_off), C_off).reshape(sc.height, sc.width)
    return C_on, C_off, sens


def opening_time_map(trace: PhysicsTrace, w_thr, width=1280, height=720):
    """Per-pixel ground-truth time at which a crack covering the pixel first
    reaches an opening >= w_thr [m] (optical emergence), inf if never."""
    g = trace.geom
    pxo, pyo = g.W / width, g.H / height
    t_open = {}
    for key in trace.keys:
        t, i, frac, jump, ids, w = key
        m = w >= w_thr
        for b in ids[m]:
            if b not in t_open:
                t_open[int(b)] = t
    out = np.full((height, width), np.inf)
    if not t_open:
        return out
    b = np.array(list(t_open.keys())); tt = np.array(list(t_open.values()))
    segs = trace._segs_all[b].astype(float)
    s = np.linspace(0, 1, 7)
    P = segs[:, 0, None, :] + (segs[:, 1, None, :] - segs[:, 0, None, :]) * s[None, :, None]
    px = np.clip((P[..., 0] % g.W / pxo).astype(int), 0, width - 1)
    py = np.clip(((g.H - P[..., 1]) / pyo).astype(int), 0, height - 1)
    np.minimum.at(out, (py.ravel(), px.ravel()), np.repeat(tt[:, None], len(s), axis=1).ravel())
    return out
