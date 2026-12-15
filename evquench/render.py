"""Scene -> sensor-plane photo-electron-rate image.

Maps the plate face (W x H) onto the 1280 x 720 pixel array (quenched edge at
the bottom of the image), rasterises crack openings into sub-pixel area
fractions, applies the optical PSF and evaluates the radiometric model.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


class Renderer:
    def __init__(self, geom, radiometer, mat, width=1280, height=720, eps_cav=0.9, n_sub=6):
        self.g = geom
        self.R = radiometer
        self.mat = mat
        self.Wpx, self.Hpx = width, height
        self.p_obj_x = geom.W / width
        self.p_obj_y = geom.H / height
        self.eps_cav = eps_cav
        self.n_sub = n_sub
        self.sigma_px = radiometer.optics.psf_sigma_px(radiometer.filt.center)
        # separable linear-interpolation matrices (heat grid -> pixel grid)
        import scipy.sparse as sp
        xs = (np.arange(width) + 0.5) * self.p_obj_x
        ys = geom.H - (np.arange(height) + 0.5) * self.p_obj_y      # row 0 = top of plate
        fx = xs / geom.dx - 0.5                                      # periodic in x
        fy = np.clip(ys / geom.dy - 0.5, 0, geom.ny - 1)
        i0 = np.floor(fx).astype(int); wx = fx - i0
        self.Mx = sp.csr_matrix((np.r_[1 - wx, wx], (np.r_[np.arange(width), np.arange(width)],
                                 np.r_[i0 % geom.nx, (i0 + 1) % geom.nx])), shape=(width, geom.nx))
        j0 = np.minimum(np.floor(fy).astype(int), geom.ny - 2); wy = fy - j0
        self.My = sp.csr_matrix((np.r_[1 - wy, wy], (np.r_[np.arange(height), np.arange(height)],
                                 np.r_[j0, j0 + 1])), shape=(height, geom.ny))

    def temperature_image(self, Tgrid):
        return np.asarray((self.My @ (self.Mx @ np.asarray(Tgrid, float).T).T))

    def crack_fraction(self, segs, w):
        """Area fraction of each pixel covered by open cracks, before blur.
        segs: (N,2,2) crack-face segment endpoints [m]; w: opening [m]."""
        f = np.zeros(self.Hpx * self.Wpx)
        if segs is None or len(segs) == 0:
            return f.reshape(self.Hpx, self.Wpx)
        keep = w > 0
        segs, w = segs[keep], w[keep]
        if len(w) == 0:
            return f.reshape(self.Hpx, self.Wpx)
        s = (np.arange(self.n_sub) + 0.5) / self.n_sub
        P = segs[:, 0, None, :] + (segs[:, 1, None, :] - segs[:, 0, None, :]) * s[None, :, None]
        seglen = np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1)
        area = (w * seglen / self.n_sub)[:, None] * np.ones((1, self.n_sub))
        px = np.floor((P[..., 0] % self.g.W) / self.p_obj_x).astype(int)
        py = np.floor((self.g.H - P[..., 1]) / self.p_obj_y).astype(int)
        ok = (py >= 0) & (py < self.Hpx) & (px >= 0) & (px < self.Wpx)
        idx = py[ok] * self.Wpx + px[ok]
        f += np.bincount(idx, weights=area[ok], minlength=f.size) / (self.p_obj_x * self.p_obj_y)
        return np.clip(f, 0, 1).reshape(self.Hpx, self.Wpx)

    def blur(self, img):
        return gaussian_filter(img, self.sigma_px, mode="nearest")

    def rate_image(self, Timg, f_blur):
        """Photo-electron rate per pixel (with and without the crack term)."""
        r = self.R.pixel_rate(Timg, self.mat, f_crack=f_blur, eps_cav=self.eps_cav)
        r0 = self.R.pixel_rate(Timg, self.mat)
        return r, r0
