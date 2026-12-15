"""Radiometric chain: hot surface -> lens -> band-pass filter -> pixel photo-electron rate.

Thermal emission (passive mode)
    r_th = G * eps(T) * Int[ Lp(lam, T) * tau_f(lam) * QE(lam) dlam ]
Active illumination (optional 850 nm LED ring, Lambertian sample)
    r_led = G * rho_d * E_led_p / pi * Int[ s_led(lam) tau_f QE dlam ]
with the camera-equation geometric factor
    G = pi * tau_lens / (4 N_w^2) * A_pix * FF ,   N_w = N (1 + m)
and Lp the photon spectral radiance (photons s^-1 m^-2 sr^-1 m^-1).

A crack covering a fraction f of a pixel replaces surface emission by cavity
emission (slit cavity, effective emissivity eps_cav ~ 0.9) and removes the LED
reflection (light falling into the slit is trapped):
    r = r_bb(T) [eps_s (1 - f) + eps_cav f] + r_led0 rho_d (1 - f) + r_dark
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8
K_B = 1.380649e-23
C2 = H_PLANCK * C_LIGHT / K_B          # 1.4388e-2 m K

# Generic back-illuminated silicon QE curve (assumption; scaled in robustness study)
_QE_TABLE = np.array([
    [400, 0.45], [500, 0.65], [600, 0.65], [700, 0.50], [800, 0.35],
    [850, 0.28], [900, 0.20], [950, 0.12], [1000, 0.05], [1050, 0.01], [1100, 0.0],
])


def qe(lam_m):
    return np.interp(lam_m * 1e9, _QE_TABLE[:, 0], _QE_TABLE[:, 1], left=0, right=0)


def planck_photon_radiance(lam, T):
    """Photon spectral radiance [photons s^-1 m^-2 sr^-1 m^-1]."""
    lam = np.asarray(lam, float)
    T = np.asarray(T, float)
    x = C2 / (lam * T)
    return 2 * C_LIGHT / lam ** 4 / np.expm1(np.minimum(x, 700))


def planck_radiance(lam, T):
    """Energy spectral radiance [W m^-2 sr^-1 m^-1]."""
    return planck_photon_radiance(lam, T) * H_PLANCK * C_LIGHT / np.asarray(lam)


@dataclass
class OpticsConfig:
    f_number: float = 2.8
    magnification: float = 4.86 / 8.0     # 8 um object pixel on a 4.86 um sensor pixel
    tau_lens: float = 0.90
    pixel_pitch: float = 4.86e-6
    fill_factor: float = 0.77
    defocus_sigma_px: float = 0.5         # residual aberration/defocus (Gaussian sigma, px)

    @property
    def N_w(self):
        return self.f_number * (1 + self.magnification)

    @property
    def G(self):
        return np.pi * self.tau_lens / (4 * self.N_w ** 2) * self.pixel_pitch ** 2 * self.fill_factor

    def psf_sigma_px(self, lam=850e-9):
        diff = 0.42 * lam * self.N_w          # Gaussian approx. of the Airy core (image plane)
        return float(np.hypot(diff / self.pixel_pitch, self.defocus_sigma_px))


@dataclass
class FilterConfig:
    kind: str = "bandpass"     # bandpass | none
    center: float = 850e-9
    fwhm: float = 40e-9
    peak: float = 0.90

    def tau(self, lam):
        if self.kind == "none":
            return np.ones_like(lam)
        s = self.fwhm / (2 * (2 * np.log(2)) ** (1 / 8))   # super-Gaussian order 4 (flat top)
        return self.peak * np.exp(-((lam - self.center) / s) ** 8 / 2)


@dataclass
class LedConfig:
    enabled: bool = False
    irradiance: float = 100.0   # in-band radiant irradiance at the sample [W/m^2]
    center: float = 850e-9
    fwhm: float = 30e-9


class Radiometer:
    """Lookup-table radiometry for one optics/filter/LED configuration."""

    def __init__(self, optics=OpticsConfig(), filt=FilterConfig(), led=LedConfig(),
                 qe_scale=1.0, r_dark=50.0, Tmin=250.0, Tmax=2000.0, nT=3500):
        self.optics, self.filt, self.led = optics, filt, led
        self.qe_scale = qe_scale
        self.r_dark = r_dark
        lam = np.linspace(350e-9, 1150e-9, 1601)
        self.lam = lam
        resp = self.filt.tau(lam) * qe(lam) * qe_scale          # spectral response
        self.resp = resp
        self.Tg = np.linspace(Tmin, Tmax, nT)
        Lp = planck_photon_radiance(lam[None, :], self.Tg[:, None])
        self.rbb_tab = optics.G * np.trapezoid(Lp * resp[None, :], lam, axis=1)   # e-/s per unit emissivity
        self._logr_tab = np.log(np.maximum(self.rbb_tab, 1e-300))
        # LED
        if led.enabled:
            s = np.exp(-0.5 * ((lam - led.center) / (led.fwhm / 2.3548)) ** 2)
            s /= np.trapezoid(s, lam)
            Ep = led.irradiance * np.trapezoid(s * lam / (H_PLANCK * C_LIGHT), lam)  # photons s^-1 m^-2
            eff = np.trapezoid(s * resp, lam)
            self.r_led0 = optics.G * Ep / np.pi * eff               # e-/s for rho_d = 1
        else:
            self.r_led0 = 0.0

    def r_bb(self, T):
        return np.exp(np.interp(T, self.Tg, self._logr_tab))

    def pixel_rate(self, T, mat, f_crack=None, eps_cav=0.9):
        rb = self.r_bb(T)
        eps = mat.eps_band(T)
        if f_crack is None:
            return rb * eps + self.r_led0 * mat.rho_diffuse_band + self.r_dark
        f = np.clip(f_crack, 0.0, 1.0)
        return (rb * (eps * (1 - f) + eps_cav * f)
                + self.r_led0 * mat.rho_diffuse_band * (1 - f) + self.r_dark)

    # ---- analytic helpers -------------------------------------------------
    def dlogr_dT(self, T, mat, dT=0.5):
        r1 = self.pixel_rate(T + dT, mat)
        r0 = self.pixel_rate(T - dT, mat)
        return (np.log(r1) - np.log(r0)) / (2 * dT)


def wien_dT_per_event(C, lam, T):
    """Temperature step per event in the Wien limit: dT = C lam T^2 / c2."""
    return C * lam * np.asarray(T) ** 2 / C2
