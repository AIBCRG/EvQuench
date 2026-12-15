"""Material property models for EvQuench-Sim.

All values are representative literature-typical values for dense commercial
ceramics. They are *model inputs*, not fitted to any thermal-shock data, and
each one is exposed so it can be swept in the robustness study.

Units: SI (K, m, kg, s, Pa). Temperatures in kelvin.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import numpy as np


@dataclass
class Material:
    name: str
    rho: float                      # density [kg/m^3]
    E: float                        # Young's modulus [Pa]
    nu: float                       # Poisson ratio [-]
    alpha: float                    # secant CTE [1/K]
    sigma_f: float                  # characteristic tensile/flexural strength [Pa]
    weibull_m: float                # Weibull modulus [-]
    k: Callable[[np.ndarray], np.ndarray]       # thermal conductivity [W/m/K]
    cp: Callable[[np.ndarray], np.ndarray]      # specific heat [J/kg/K]
    eps_band: Callable[[np.ndarray], np.ndarray]  # spectral emissivity in the 850 nm band [-]
    eps_total: Callable[[np.ndarray], np.ndarray]  # total hemispherical emissivity [-]
    rho_diffuse_band: float         # diffuse reflectance at 850 nm (active-illumination mode)
    notes: str = ""

    def diffusivity(self, T):
        return self.k(T) / (self.rho * self.cp(T))

    @property
    def R_uniaxial(self) -> float:
        """Thermal-shock parameter for uniaxial edge constraint, sigma_f/(E alpha) [K]."""
        return self.sigma_f / (self.E * self.alpha)

    @property
    def R_biaxial(self) -> float:
        """Hasselman's first thermal-shock parameter sigma_f(1-nu)/(E alpha) [K]."""
        return self.sigma_f * (1.0 - self.nu) / (self.E * self.alpha)


def _clip(T):
    return np.clip(np.asarray(T, dtype=float), 250.0, 2000.0)


# ---------------------------------------------------------------------------
# 99.5 % alumina
# ---------------------------------------------------------------------------
ALUMINA = Material(
    name="alumina",
    rho=3900.0, E=370e9, nu=0.22, alpha=8.0e-6,
    sigma_f=350e6, weibull_m=10.0,
    k=lambda T: 33.0 * (293.0 / _clip(T)) ** 1.1,
    cp=lambda T: 1150.0 - 370.0 * np.exp(-(_clip(T) - 293.0) / 300.0),
    eps_band=lambda T: np.clip(0.25 + 1.0e-4 * (_clip(T) - 300.0), 0.0, 1.0),
    eps_total=lambda T: np.clip(0.75 - 2.0e-4 * (_clip(T) - 300.0), 0.3, 1.0),
    rho_diffuse_band=0.70,
    notes="Polycrystalline alumina is weakly emitting in the NIR; eps_band rises slowly with T.",
)

# ---------------------------------------------------------------------------
# 3 mol% yttria-stabilised zirconia (3Y-TZP)
# ---------------------------------------------------------------------------
ZIRCONIA = Material(
    name="zirconia",
    rho=6050.0, E=210e9, nu=0.30, alpha=10.5e-6,
    sigma_f=1000e6, weibull_m=12.0,
    k=lambda T: 2.7 - 0.4e-3 * (_clip(T) - 293.0),
    cp=lambda T: 640.0 - 190.0 * np.exp(-(_clip(T) - 293.0) / 300.0),
    eps_band=lambda T: np.clip(0.30 + 1.5e-4 * (_clip(T) - 300.0), 0.0, 1.0),
    eps_total=lambda T: np.clip(0.70 - 1.0e-4 * (_clip(T) - 300.0), 0.3, 1.0),
    rho_diffuse_band=0.65,
    notes="Low conductivity -> high Biot number; very high strength.",
)

# ---------------------------------------------------------------------------
# Sintered alpha-SiC
# ---------------------------------------------------------------------------
SIC = Material(
    name="sic",
    rho=3150.0, E=410e9, nu=0.14, alpha=4.0e-6,
    sigma_f=400e6, weibull_m=10.0,
    k=lambda T: 120.0 * (293.0 / _clip(T)) ** 1.0,
    cp=lambda T: 1150.0 - 470.0 * np.exp(-(_clip(T) - 293.0) / 350.0),
    eps_band=lambda T: np.full_like(_clip(T), 0.85),
    eps_total=lambda T: np.full_like(_clip(T), 0.85),
    rho_diffuse_band=0.15,
    notes="High conductivity -> low Biot number; grey, strongly emitting.",
)

MATERIALS = {m.name: m for m in (ALUMINA, ZIRCONIA, SIC)}


def get_material(name: str) -> Material:
    return MATERIALS[name.lower()]


def scaled(mat: Material, **factors) -> Material:
    """Return a copy of `mat` with scalar properties multiplied (for robustness sweeps).

    Supported keys: E, alpha, sigma_f, eps_band (multiplies the function), k.
    """
    import copy
    m = copy.copy(mat)
    for key, f in factors.items():
        if key in ("E", "alpha", "sigma_f", "rho", "rho_diffuse_band", "weibull_m"):
            setattr(m, key, getattr(mat, key) * f)
        elif key in ("eps_band", "k", "cp", "eps_total"):
            g = getattr(mat, key)
            setattr(m, key, (lambda g, f: (lambda T: np.clip(g(T) * f, 0, None)))(g, f))
        else:
            raise KeyError(key)
    return m
