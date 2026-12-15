"""Algorithms that work on the event stream only (plus known set-up constants),
and the metrics that compare them with simulator ground truth.

* calibrate_thresholds   per-pixel contrast-threshold estimation from a
                         uniform-cooling reference recording (flat-field)
* event_thermometry      per-pixel temperature from integrated events
* integrated_log_map     sum_i C_i p_i over a time window
* detect_cracks          anomaly (log map minus smooth background) + ridge
                         filter + hysteresis threshold
* crack_times_from_events first crack-polarity burst after detection
* pixel metrics          tolerance-based precision / recall / F1
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, binary_dilation, uniform_filter, median_filter
from skimage.filters import sato, apply_hysteresis_threshold
from skimage.morphology import remove_small_objects, disk


# ---------------------------------------------------------------------------
def calibrate_thresholds(events_ref, dlog_ref, width=1280, height=720, min_events=5):
    """Estimate C_on,i and C_off,i from a reference recording in which every
    pixel is known to change by dlog_ref (e.g. a uniformly heated then cooled
    reference plate). Returns maps (C_on, C_off); pixels with too few events get
    the median."""
    n = width * height
    pix = events_ref["y"].astype(np.int64) * width + events_ref["x"]
    on = np.bincount(pix[events_ref["p"] > 0], minlength=n).astype(float)
    off = np.bincount(pix[events_ref["p"] < 0], minlength=n).astype(float)
    up, down = dlog_ref
    C_on = np.where(on >= min_events, up / np.maximum(on, 1), np.nan)
    C_off = np.where(off >= min_events, down / np.maximum(off, 1), np.nan)
    C_on = np.where(np.isnan(C_on), np.nanmedian(C_on), C_on)
    C_off = np.where(np.isnan(C_off), np.nanmedian(C_off), C_off)
    return C_on.reshape(height, width), C_off.reshape(height, width)


def integrated_log_map(ev, t0=None, t1=None, C_on=0.2, C_off=0.2, width=1280, height=720,
                       drop_isolated=False):
    m = np.ones(len(ev), bool)
    if t0 is not None:
        m &= ev["t"] >= t0
    if t1 is not None:
        m &= ev["t"] < t1
    e = ev[m]
    pix = e["y"].astype(np.int64) * width + e["x"]
    n = width * height
    Con = np.broadcast_to(np.asarray(C_on, float), (height, width)).ravel()
    Coff = np.broadcast_to(np.asarray(C_off, float), (height, width)).ravel()
    w = np.where(e["p"] > 0, Con[pix], -Coff[pix])
    return np.bincount(pix, weights=w, minlength=n).reshape(height, width)


# ---------------------------------------------------------------------------
def event_thermometry(ev, t_eval, T0, radiometer, mat, C_on=0.2, C_off=0.2, binning=4,
                      width=1280, height=720):
    """Temperature maps at times t_eval (us) from integrated events.
    log r(t) = log r(T0) + sum C p ; inverted with the known radiometric model.
    `binning` averages the log change over b x b pixel blocks before inversion."""
    Tg = np.linspace(250, T0 + 50, 4000)
    logr_tab = np.log(radiometer.pixel_rate(Tg, mat))
    # enforce monotonic table for inversion
    logr_tab = np.maximum.accumulate(logr_tab)
    logr0 = np.log(radiometer.pixel_rate(np.array([T0]), mat))[0]
    order = np.argsort(ev["t"])
    ev = ev[order]
    out = []
    Hb, Wb = height // binning, width // binning
    for te in t_eval:
        k = np.searchsorted(ev["t"], te)
        L = integrated_log_map(ev[:k], C_on=C_on, C_off=C_off, width=width, height=height)
        Lb = L[:Hb * binning, :Wb * binning].reshape(Hb, binning, Wb, binning).mean(axis=(1, 3))
        lr = logr0 + Lb
        T = np.interp(lr, logr_tab, Tg, left=np.nan, right=np.nan)
        out.append(T)
    return np.array(out)


def gt_temperature_maps(trace, renderer, t_eval_s, binning=4):
    out = []
    for te in t_eval_s:
        i = int(np.clip(np.searchsorted(trace.times, te), 1, len(trace.times) - 1))
        a, b = trace.times[i - 1], trace.times[i]
        fr = (te - a) / (b - a)
        Tg = trace.T_grid[i - 1] + fr * (trace.T_grid[i] - trace.T_grid[i - 1])
        Ti = renderer.temperature_image(Tg)
        H, W = Ti.shape
        out.append(Ti[:H // binning * binning, :W // binning * binning]
                   .reshape(H // binning, binning, W // binning, binning).mean(axis=(1, 3)))
    return np.array(out)


# ---------------------------------------------------------------------------
def anomaly_map(L, sigma_bg=8.0, norm_win=41):
    """Log-change map minus its smooth background, divided by the local
    (clipped) standard deviation of that residual."""
    bg = gaussian_filter(L, sigma_bg, mode="nearest")
    A = L - bg
    g = 1.4826 * np.median(np.abs(A - np.median(A))) + 1e-6
    s_glob = max(g, A.std() * 0.1, 1e-6)
    Ac = np.clip(A, -5 * A.std(), 5 * A.std())
    var = uniform_filter(Ac ** 2, norm_win, mode="nearest")
    scale = np.sqrt(np.maximum(var, (0.1 * s_glob) ** 2))
    return A / scale


def detect_cracks(L, polarity, z_high=4.0, z_low=2.0, min_size=25, sigmas=(1.0, 1.5)):
    """polarity +1: cracks brighten (passive thermal), -1: cracks darken (LED).
    Returns (binary mask, ridge response)."""
    Z = anomaly_map(L) * polarity
    Z = np.clip(Z, 0, None)
    R = sato(Z, sigmas=sigmas, black_ridges=False, mode="nearest")
    # robust z of the ridge response (cracks cover << 1 % of pixels)
    med = np.median(R)
    s = 1.4826 * np.median(np.abs(R - med)) + 1e-12
    Rz = (R - med) / s
    mask = apply_hysteresis_threshold(Rz, z_low, z_high)
    mask = remove_small_objects(mask, max_size=min_size)
    return mask, Rz


def pixel_metrics(det, gt, tol=3, band=None):
    """Tolerance-based precision/recall/F1 (pixels within tol of the other set).
    band: optional boolean region in which the evaluation is done."""
    if band is not None:
        det = det & band
        gt = gt & band
    st = disk(tol)
    gt_d = binary_dilation(gt, st)
    det_d = binary_dilation(det, st)
    tp_det = (det & gt_d).sum()
    tp_gt = (gt & det_d).sum()
    P = tp_det / max(det.sum(), 1)
    R = tp_gt / max(gt.sum(), 1)
    F = 2 * P * R / max(P + R, 1e-12)
    return dict(precision=float(P), recall=float(R), f1=float(F), n_det=int(det.sum()), n_gt=int(gt.sum()))


# ---------------------------------------------------------------------------
def crack_times_from_events(ev, det_mask, polarity, width=1280, burst_window_us=300, burst_n=3,
                            side_offset=6, margin=3, method="cusum", excess=2):
    """Temporal localisation of cracks at detected pixels.

    For each detected pixel the crack-polarity events in its 3x3 neighbourhood
    are compared with those in two 3x3 side windows displaced by +-side_offset
    pixels across the crack (cracks run roughly perpendicular to the quenched
    edge, i.e. vertically). The crack time is the start of the first window of
    `burst_window_us` in which the centre has >= burst_n events and at least
    `margin` more than the mean of the side windows; this rejects bursts caused
    by the (spatially smooth) cooling field. Returns dict pixel -> time [us]."""
    H, W = det_mask.shape
    e = ev[ev["p"] == polarity]
    pix = e["y"].astype(np.int64) * width + e["x"].astype(np.int64)
    o = np.argsort(pix, kind="stable")
    pix_s, t_s = pix[o], e["t"][o].astype(np.int64)
    starts = np.searchsorted(pix_s, np.arange(H * W + 1))

    def box_times(y, x):
        out = []
        for dy in (-1, 0, 1):
            yy = y + dy
            if yy < 0 or yy >= H:
                continue
            x0, x1 = max(x - 1, 0), min(x + 1, W - 1)
            a, b = starts[yy * width + x0], starts[yy * width + x1 + 1]
            out.append(t_s[a:b])
        return np.sort(np.concatenate(out)) if out else np.zeros(0, np.int64)

    times = {}
    ys, xs = np.nonzero(det_mask)
    for y, x in zip(ys, xs):
        tc = box_times(y, x)
        if len(tc) < burst_n:
            continue
        side = []
        for dx in (-side_offset, side_offset):
            if 0 <= x + dx < W:
                side.append(box_times(y, x + dx))
        ts = np.sort(np.concatenate(side)) if side else np.zeros(0, np.int64)
        nside = max(len(side), 1)
        if method == "cusum":
            # cumulative excess of centre events over the side-window mean, evaluated
            # at every centre event; the crack time is the event that starts the
            # run which first reaches `excess`
            Nc = np.arange(1, len(tc) + 1)
            Ns = np.searchsorted(ts, tc, side="right") / nside
            ex = Nc - Ns
            hit = np.flatnonzero(ex >= excess)
            if len(hit):
                k = hit[0]
                below = np.flatnonzero(ex[:k] < 0.5)
                k0 = below[-1] + 1 if len(below) else 0
                times[int(y * width + x)] = int(tc[k0])
            continue
        nc = np.searchsorted(tc, tc + burst_window_us, side="right") - np.arange(len(tc))
        ns = (np.searchsorted(ts, tc + burst_window_us, side="right") - np.searchsorted(ts, tc, side="left")) / nside
        ok = np.flatnonzero((nc >= burst_n) & (nc >= ns + margin))
        if len(ok):
            times[int(y * width + x)] = int(tc[ok[0]])
    return times


def timing_errors(times_dict, init_map, det_mask, tol=3, width=1280):
    """Estimated crack time minus the earliest ground-truth crack time within
    `tol` pixels (a crack can only be seen after the first crack nearby forms)."""
    from scipy.ndimage import minimum_filter
    from skimage.morphology import disk
    tmin = minimum_filter(np.where(np.isfinite(init_map), init_map, np.inf), footprint=disk(tol), mode="constant",
                          cval=np.inf)
    errs = []
    for pix, t_est in times_dict.items():
        y, x = divmod(pix, width)
        if np.isfinite(tmin[y, x]):
            errs.append(t_est - tmin[y, x] * 1e6)
    return np.array(errs)


def crack_times_signed(ev, target_mask, polarity, width=1280, side_offset=6, excess=2.0):
    """See _crack_times_signed; `excess` may be a list (returns a dict per value)."""
    if np.ndim(excess) == 0:
        return _crack_times_signed(ev, target_mask, polarity, width, side_offset, [excess])[excess]
    return _crack_times_signed(ev, target_mask, polarity, width, side_offset, list(excess))


def _crack_times_signed(ev, target_mask, polarity, width, side_offset, excesses):
    """Signed cumulative-excess estimator (works for both crack signatures).

    D(t) = polarity * [S_centre(t) - mean(S_side(t))], S = running sum of event
    polarities in a 3x3 window. In LED mode a crack adds OFF events (polarity -1);
    in passive mode it *removes* cooling OFF events, which also raises
    polarity*S. The crack time is the start of the first run where D >= excess.
    Returns dict pixel -> time [us] for pixels of target_mask."""
    H, W = target_mask.shape
    pix = ev["y"].astype(np.int64) * width + ev["x"].astype(np.int64)
    o = np.argsort(pix, kind="stable")
    pix_s, t_s, p_s = pix[o], ev["t"][o].astype(np.int64), ev["p"][o].astype(np.int64)
    starts = np.searchsorted(pix_s, np.arange(H * W + 1))

    def box(y, x):
        ts, ps = [], []
        for dy in (-1, 0, 1):
            yy = y + dy
            if yy < 0 or yy >= H:
                continue
            x0, x1 = max(x - 1, 0), min(x + 1, W - 1)
            a, b = starts[yy * width + x0], starts[yy * width + x1 + 1]
            ts.append(t_s[a:b]); ps.append(p_s[a:b])
        if not ts:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        return np.concatenate(ts), np.concatenate(ps)

    out = {e: {} for e in excesses}
    ys, xs = np.nonzero(target_mask)
    for y, x in zip(ys, xs):
        tc, pc = box(y, x)
        parts = [(tc, pc * polarity)]
        nside = 0
        for dx in (-side_offset, side_offset):
            if 0 <= x + dx < W:
                t2, p2 = box(y, x + dx)
                parts.append((t2, None if len(t2) == 0 else -p2 * polarity))
                nside += 1
        if nside == 0 or len(tc) == 0:
            continue
        T = np.concatenate([parts[0][0]] + [q[0] for q in parts[1:]])
        V = np.concatenate([parts[0][1].astype(float)] + [q[1].astype(float) / nside for q in parts[1:] if len(q[0])])
        if len(T) == 0:
            continue
        oo = np.argsort(T, kind="stable")
        T, V = T[oo], V[oo]
        D = np.cumsum(V)
        for excess in excesses:
            hit = np.flatnonzero(D >= excess)
            if len(hit):
                k = hit[0]
                below = np.flatnonzero(D[:k] < 0.5)
                k0 = below[-1] + 1 if len(below) else 0
                out[excess][int(y * width + x)] = int(T[k0])
    return out
