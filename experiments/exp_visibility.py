"""E2: observability map (radiometry + sensor model, analytic)."""
from common import *
import numpy as np
from evquench.materials import get_material
from evquench.radiometry import Radiometer, FilterConfig, LedConfig, OpticsConfig
from evquench.sensor import SensorConfig

sc = SensorConfig()
opt = OpticsConfig()
Tc = np.arange(250, 1101, 10.0)
T = Tc + 273.15
out = dict(T_C=Tc.tolist(), materials={})
sig = opt.psf_sigma_px()
sig_eff = np.sqrt(sig ** 2 + 1 / 12)                 # PSF + pixel box
p_obj = 8e-6
for mname in ("alumina", "zirconia", "sic"):
    mat = get_material(mname)
    d = {}
    for lam in (650e-9, 750e-9, 850e-9, 950e-9):
        R = Radiometer(filt=FilterConfig(center=lam))
        r = R.pixel_rate(T, mat)
        dl = np.array([R.dlogr_dT(t, mat) for t in T])
        tau = sc.tau_min + sc.Q_tau / r
        sig2 = 1 / (2 * tau * r)
        nu = sc.noise_scale * (1 / (2 * np.pi * tau)) / np.sqrt(3) * np.exp(-sc.C ** 2 / (2 * sig2)) * 2 + sc.r_leak
        # minimum detectable crack opening (single-event criterion, passive): peak blurred fraction
        # f = w / (p_obj sqrt(2 pi) sig_eff) ; dlog = log(1 + f (eps_cav/eps - 1)) >= C
        eps = mat.eps_band(T)
        rbb = (r - R.r_dark) / eps                      # per unit emissivity
        gain = rbb * (0.9 - eps) / r                    # relative change per unit covered fraction (incl. dark current)
        f_need = (np.exp(sc.C) - 1) / np.maximum(gain, 1e-6)
        w_min = np.where(f_need < 1, f_need * p_obj * np.sqrt(2 * np.pi) * sig_eff, np.nan)
        d[str(int(lam * 1e9))] = dict(rate=r.tolist(), dT_per_event=(sc.C / np.maximum(dl, 1e-9)).tolist(),
                                     tau=tau.tolist(), noise_rate=nu.tolist(), w_min_passive=w_min.tolist())
    # active LED mode (850 nm): crack darkening f -> dlog = log(1 - f * r_led/(r_tot))
    for E_led in (3.0, 10.0, 30.0, 100.0):
        R = Radiometer(led=LedConfig(True, E_led))
        r = R.pixel_rate(T, mat)
        share = R.r_led0 * mat.rho_diffuse_band / r
        f_need = (1 - np.exp(-sc.C)) / np.maximum(share, 1e-9)
        w_min = np.where(f_need < 1, f_need * p_obj * np.sqrt(2 * np.pi) * sig_eff, np.nan)
        dl = np.array([R.dlogr_dT(t, mat) for t in T])
        d[f"led{int(E_led)}"] = dict(rate=r.tolist(), led_share=share.tolist(), w_min_active=w_min.tolist(),
                                     dT_per_event=(sc.C / np.maximum(dl, 1e-9)).tolist())
    out["materials"][mname] = d
out["psf_sigma_px"] = sig
jdump(out, "visibility.json")
print("done; psf sigma", sig)
