"""
aero_core.py  --  physics + section-model wrapper for AeroPredict
=========================================================================

Layers (each one can be checked independently):

1. Geometry      : camber line + NACA-type thickness -> airfoil coordinates
2. Panel method  : Hess-Smith source/vortex panels (inviscid 2-D).  Used for the
                   Cp distribution and the airflow animation.  Validated against
                   thin-airfoil theory in `self_test()`.
3. Section model: viscous section CL, CD, CM from camber, thickness, alpha, Re.
                   Default = NeuralFoil called directly (NeuralFoilSection). The
                   gradient-boosting surrogate trained in train_model.py (Surrogate) is
                   kept as a fallback and for comparison; see validation_uiuc.ipynb.
4. Wing (3-D)    : Glauert lifting-line theory with the section data -> CL, induced
                   drag, spanwise loading, tip-stall check.
5. Balance       : centre of gravity, aerodynamic centre, neutral point, static margin.
6. Advice        : rule-based suggestions + model-based airfoil search.

Axes: x aft (from root leading edge), y to the right wing tip, z up.  SI units unless
the name says otherwise.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")   # tiny-batch HistGradientBoosting predict is ~4x faster single-threaded
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

RHO = 1.225          # kg/m^3, sea-level ISA
MU = 1.81e-5         # Pa*s
G = 9.81

# camber is sampled here to give the ML model a shape descriptor
FEATURE_X = np.array([0.05, 0.15, 0.30, 0.50, 0.70, 0.85])

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "surrogate.joblib")


# --------------------------------------------------------------------------
# 1. Geometry
# --------------------------------------------------------------------------
@dataclass
class Camber:
    """Camber line y_c(x/c) with its slope dy_c/dx."""
    f: callable
    df: callable
    label: str = ""

    def y(self, x):
        return self.f(np.asarray(x, float))

    def slope(self, x):
        return self.df(np.asarray(x, float))


def naca_camber(m: float, p: float) -> Camber:
    """NACA 4-digit camber line. m = max camber (fraction of chord), p = its position (fraction)."""
    m = float(m)
    p = float(np.clip(p, 0.05, 0.95))

    def f(x):
        return np.where(x < p, m / p**2 * (2 * p * x - x**2),
                        m / (1 - p)**2 * ((1 - 2 * p) + 2 * p * x - x**2))

    def df(x):
        return np.where(x < p, 2 * m / p**2 * (p - x), 2 * m / (1 - p)**2 * (p - x))

    return Camber(f, df, f"NACA {m*100:.1f}% @ {p*100:.0f}%")


def custom_camber(xs, ys) -> Camber:
    """Camber line through user points (x/c, y/c). (0,0) and (1,0) are enforced."""
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    keep = np.concatenate([[True], np.diff(xs) > 1e-6])
    xs, ys = xs[keep], ys[keep]
    if xs[0] > 0:
        xs, ys = np.r_[0.0, xs], np.r_[0.0, ys]
    else:
        ys[0] = 0.0
    if xs[-1] < 1:
        xs, ys = np.r_[xs, 1.0], np.r_[ys, 0.0]
    else:
        ys[-1] = 0.0
    spl = PchipInterpolator(xs, ys, extrapolate=True)
    dspl = spl.derivative()
    return Camber(lambda x: spl(np.clip(x, 0, 1)), lambda x: dspl(np.clip(x, 0, 1)), "custom camber")


def poly_camber(coefs, scale) -> Camber:
    """Random-shape camber used for ML training data: y = scale * x(1-x) * poly(x)."""
    poly = np.polynomial.Polynomial(coefs)
    dpoly = poly.deriv()

    def f(x):
        return scale * x * (1 - x) * poly(x)

    def df(x):
        return scale * ((1 - 2 * x) * poly(x) + x * (1 - x) * dpoly(x))

    return Camber(f, df, "poly camber")


def naca_thickness(x, t):
    """NACA 4-digit half-thickness with closed trailing edge (t = thickness/chord)."""
    x = np.clip(x, 0, 1)
    return 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)


def cosine_x(n):
    b = np.linspace(0, np.pi, n)
    return 0.5 * (1 - np.cos(b))


def airfoil_coordinates(camber: Camber, t: float, n: int = 80):
    """Return (coords, upper, lower).  coords run TE -> upper surface -> LE -> lower surface -> TE
    (counter-clockwise, Selig order), closed (last point == first)."""
    x = cosine_x(n)
    yc, dyc = camber.y(x), camber.slope(x)
    yt = naca_thickness(x, t)
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    upper = np.column_stack([xu, yu])
    lower = np.column_stack([xl, yl])
    coords = np.vstack([upper[::-1], lower[1:]])
    coords[-1] = coords[0]          # exactly closed at the trailing edge
    return coords, upper, lower


def thin_airfoil_alpha0(camber: Camber) -> float:
    """Zero-lift angle (deg) from thin-airfoil theory: -(1/pi) * int dyc/dx (cos th - 1) d th."""
    th = np.linspace(0, np.pi, 801)
    x = 0.5 * (1 - np.cos(th))
    integrand = camber.slope(x) * (np.cos(th) - 1)
    return float(np.degrees(-np.trapezoid(integrand, th) / np.pi))


def camber_descriptors(camber: Camber):
    """Max camber (fraction) and its chordwise position."""
    x = np.linspace(0, 1, 501)
    y = camber.y(x)
    i = int(np.argmax(np.abs(y)))
    return float(y[i]), float(x[i])


# --------------------------------------------------------------------------
# 2. Hess-Smith panel method
# --------------------------------------------------------------------------
class PanelSolution:
    """Inviscid potential flow about a closed airfoil, solved for unit freestream
    along x and along y; any angle of attack is then a linear combination."""

    def __init__(self, coords):
        self.coords = coords
        P = coords
        d = np.diff(P, axis=0)
        self.l = np.hypot(d[:, 0], d[:, 1])
        self.t = d / self.l[:, None]
        self.m = np.column_stack([-self.t[:, 1], self.t[:, 0]])      # inward normal (CCW ordering)
        self.cp_pts = 0.5 * (P[:-1] + P[1:])
        self.N = len(self.l)
        Sx, Sy, Vx, Vy = self._influence(self.cp_pts, self_terms=True)
        N = self.N
        As = Sx * self.m[:, 0:1] + Sy * self.m[:, 1:2]
        Av = Vx * self.m[:, 0:1] + Vy * self.m[:, 1:2]
        Bs = Sx * self.t[:, 0:1] + Sy * self.t[:, 1:2]
        Bv = Vx * self.t[:, 0:1] + Vy * self.t[:, 1:2]
        self.Bs, self.Bv = Bs, Bv
        A = np.zeros((N + 1, N + 1))
        A[:N, :N] = As
        A[:N, N] = Av.sum(axis=1)
        A[N, :N] = Bs[0] + Bs[N - 1]                    # Kutta condition at the trailing edge
        A[N, N] = (Bv[0] + Bv[N - 1]).sum()
        rhs = np.zeros((N + 1, 2))
        for k, vinf in enumerate(([1.0, 0.0], [0.0, 1.0])):
            vinf = np.array(vinf)
            rhs[:N, k] = -(self.m @ vinf)
            rhs[N, k] = -((self.t[0] + self.t[N - 1]) @ vinf)
        self.sol = np.linalg.solve(A, rhs)            # columns: x-flow, y-flow

    def _influence(self, pts, self_terms=False):
        P = self.coords
        d = pts[:, None, :] - P[None, :-1, :]
        xp = d[..., 0] * self.t[None, :, 0] + d[..., 1] * self.t[None, :, 1]
        yp = d[..., 0] * self.m[None, :, 0] + d[..., 1] * self.m[None, :, 1]
        L = self.l[None, :]
        r1 = xp**2 + yp**2 + 1e-18
        r2 = (xp - L)**2 + yp**2 + 1e-18
        us = np.log(r1 / r2) / (4 * np.pi)
        vs = (np.arctan2(yp, xp - L) - np.arctan2(yp, xp)) / (2 * np.pi)
        if self_terms:
            idx = np.arange(self.N)
            us[idx, idx] = 0.0
            vs[idx, idx] = -0.5        # exterior side of the panel
        # source field in global axes
        Sx = us * self.t[None, :, 0] + vs * self.m[None, :, 0]
        Sy = us * self.t[None, :, 1] + vs * self.m[None, :, 1]
        # vortex field = source field rotated by +90 deg (local: (u,v) -> (-v,u))
        Vx = -vs * self.t[None, :, 0] + us * self.m[None, :, 0]
        Vy = -vs * self.t[None, :, 1] + us * self.m[None, :, 1]
        return Sx, Sy, Vx, Vy

    def _coef(self, alpha_deg):
        a = np.radians(alpha_deg)
        vinf = np.array([np.cos(a), np.sin(a)])
        s = self.sol @ vinf
        return vinf, s[: self.N], s[self.N]

    def surface(self, alpha_deg):
        """Cp on every panel, plus CL (pressure integration) and CM about c/4 (nose-up +)."""
        vinf, sigma, gamma = self._coef(alpha_deg)
        vt = self.t @ vinf + self.Bs @ sigma + self.Bv.sum(axis=1) * gamma
        cp = 1 - vt**2
        dF = cp[:, None] * self.m * self.l[:, None]        # pressure pushes toward the interior
        a = np.radians(alpha_deg)
        cl = float(np.sum(dF @ np.array([-np.sin(a), np.cos(a)])))
        xm, ym = self.cp_pts[:, 0], self.cp_pts[:, 1]
        cm = -float(np.sum((xm - 0.25) * dF[:, 1] - ym * dF[:, 0]))   # CCW moment is nose-DOWN with the nose at x=0
        return cp, cl, cm

    def velocity(self, pts, alpha_deg):
        vinf, sigma, gamma = self._coef(alpha_deg)
        Sx, Sy, Vx, Vy = self._influence(pts)
        u = vinf[0] + Sx @ sigma + gamma * Vx.sum(axis=1)
        v = vinf[1] + Sy @ sigma + gamma * Vy.sum(axis=1)
        return np.column_stack([u, v])


def streamlines(sol: PanelSolution, alpha_deg, seeds_z, x0=-0.8, steps=170, dt=0.012):
    """Time-resolved particle paths in the 2-D plane (RK4). Particles that touch the body are dropped (NaN)."""
    from matplotlib.path import Path
    poly = Path(sol.coords)
    pos = np.column_stack([np.full(len(seeds_z), x0), np.asarray(seeds_z, float)])
    out = np.full((len(seeds_z), steps, 2), np.nan)
    alive = np.ones(len(seeds_z), bool)

    def vel(p):
        return sol.velocity(p, alpha_deg)

    for k in range(steps):
        out[alive, k] = pos[alive]
        k1 = vel(pos)
        k2 = vel(pos + 0.5 * dt * k1)
        k3 = vel(pos + 0.5 * dt * k2)
        k4 = vel(pos + dt * k3)
        pos = pos + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        inside = poly.contains_points(pos, radius=-1e-3)
        alive &= ~inside
        pos[~alive] = np.nan
        pos = np.where(np.isnan(pos), 0.0, pos)       # keep arrays finite for the velocity call
    return out


# --------------------------------------------------------------------------
# 3. ML surrogate wrapper
# --------------------------------------------------------------------------
def make_features(camber_h, t, alpha_deg, re, a0_thin):
    """Feature matrix. camber_h: (6,) camber at FEATURE_X; alpha, re: broadcastable arrays."""
    alpha = np.atleast_1d(np.asarray(alpha_deg, float))
    re = np.broadcast_to(np.asarray(re, float), alpha.shape)
    n = alpha.size
    cols = [np.tile(camber_h, (n, 1)), np.full((n, 1), t), alpha[:, None],
            np.log10(re)[:, None], np.full((n, 1), a0_thin), (alpha - a0_thin)[:, None]]
    return np.hstack(cols)


class Surrogate:
    """Section aerodynamics from the trained model: CL, CD, CM(c/4) vs (shape, alpha, Re)."""
    name = "ML surrogate (gradient-boosted trees)"
    is_neuralfoil = False

    def __init__(self, path=MODEL_PATH):
        import joblib
        blob = joblib.load(path)
        self.models = blob["models"]
        self.meta = blob["meta"]

    def predict(self, camber: Camber, t, alpha_deg, re):
        h = camber.y(FEATURE_X)
        a0 = thin_airfoil_alpha0(camber)
        X = make_features(h, t, alpha_deg, re, a0)
        cl = self.models["CL"].predict(X)
        cd = 10 ** self.models["logCD"].predict(X)
        cm = self.models["CM"].predict(X)
        return cl, cd, cm

    def predict_grid(self, camber: Camber, t, alphas, res):
        """CL, CD, CM on the full grid alphas x res in ONE model call. Returns arrays shaped (len(res), len(alphas))."""
        alphas = np.asarray(alphas, float); res = np.atleast_1d(np.asarray(res, float))
        A = np.tile(alphas, len(res)); R = np.repeat(res, len(alphas))
        cl, cd, cm = self.predict(camber, t, A, R)
        shp = (len(res), len(alphas))
        return cl.reshape(shp), cd.reshape(shp), cm.reshape(shp)

    def predict_many(self, X):
        return (self.models["CL"].predict(X), 10 ** self.models["logCD"].predict(X),
                self.models["CM"].predict(X))

    def out_of_range(self, camber: Camber, t, alpha_deg, re):
        r = self.meta["ranges"]
        msgs = []
        mc, _ = camber_descriptors(camber)
        if abs(mc) > r["max_camber"] * 1.02:
            msgs.append(f"camber {abs(mc)*100:.1f}% is beyond the training range ({r['max_camber']*100:.0f}%)")
        if not r["t"][0] <= t <= r["t"][1]:
            msgs.append(f"thickness {t*100:.1f}% outside training range {r['t'][0]*100:.0f}-{r['t'][1]*100:.0f}%")
        if not r["re"][0] <= re <= r["re"][1]:
            msgs.append(f"Reynolds number {re:.2e} outside training range {r['re'][0]:.0e}-{r['re'][1]:.0e}")
        if not r["alpha"][0] <= alpha_deg <= r["alpha"][1]:
            msgs.append(f"angle of attack {alpha_deg:.1f} deg outside training range")
        return msgs


# Lift calibration: NeuralFoil over-predicts section CL against wind-tunnel data. A single scale factor, fitted on UIUC
# Vols 1-3 (calibrate_lift.py, chosen by leave-airfoil-out CV) and then tested once on the independent Princeton data
# (SoarTech 8), cut the cruise-band median CL error from 0.087 to 0.049 (-44 %). See study_calibration.py / the paper.
# Side effect: maximum lift is also scaled, so predicted stall speed rises about 5 % (the conservative direction).
CALIBRATED_LIFT_SCALE = 0.91


class NeuralFoilSection:
    """Section aerodynamics from NeuralFoil called directly on the airfoil built from the user's camber line
    (camber + NACA-4 thickness distribution).  Same interface as Surrogate, so the 3-D layers do not care which is used.

    Why this replaced the gradient-boosting surrogate as the default: against UIUC wind-tunnel data
    (validation_uiuc.ipynb) it ranked airfoils by best L/D clearly better (Spearman 0.83 vs 0.63; paired bootstrap
    excludes zero), it is faster (about 5 ms per 25-angle polar vs about 38 ms), and it needs no training step.
    It is NOT wind-tunnel truth: it over-predicts lift by roughly 0.07 in the cruise band, which is inherited
    from NeuralFoil (the same bias is present with the full real coordinates).
    """
    CONF_MIN = 0.7          # same analysis_confidence threshold the training data was filtered with
    is_neuralfoil = True    # duck-typing flag: isinstance() breaks for objects cached across a module reload

    def __init__(self, model_size="large", lift_scale=1.0):
        import neuralfoil as nf          # raises ImportError if not installed -> caller falls back
        self._nf = nf
        self.model_size = model_size
        self.lift_scale = float(lift_scale)      # 1.0 = raw NeuralFoil; CALIBRATED_LIFT_SCALE = wind-tunnel-calibrated lift
        # Range the app was CHECKED on (UIUC data covers Re 4e4-5e5); NeuralFoil itself accepts more.
        self.meta = {"ranges": dict(max_camber=0.09, t=(0.04, 0.18), re=(3e4, 6e5), alpha=(-6.0, 18.0))}
        self._cache = {}

    @property
    def name(self):
        return "NeuralFoil (lift-calibrated)" if self.lift_scale != 1.0 else "NeuralFoil (direct)"

    def _coords(self, camber: Camber, t):
        key = (round(float(t), 6), tuple(np.round(camber.y(np.linspace(0.0, 1.0, 41)), 7)))
        c = self._cache.get(key)
        if c is None:
            if len(self._cache) > 256:
                self._cache.clear()
            c = airfoil_coordinates(camber, float(t), n=80)[0]
            self._cache[key] = c
        return c

    def _run(self, camber, t, alpha_deg, re):
        import warnings
        a, r = np.broadcast_arrays(np.atleast_1d(np.asarray(alpha_deg, float)), np.atleast_1d(np.asarray(re, float)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = self._nf.get_aero_from_coordinates(self._coords(camber, t), a.ravel(), r.ravel(), model_size=self.model_size)
        return res, a.shape

    def predict(self, camber: Camber, t, alpha_deg, re):
        res, shp = self._run(camber, t, alpha_deg, re)
        return (self.lift_scale * np.asarray(res["CL"]).reshape(shp), np.maximum(np.asarray(res["CD"]).reshape(shp), 1e-4),
                np.asarray(res["CM"]).reshape(shp))

    def predict_grid(self, camber: Camber, t, alphas, res):
        """CL, CD, CM on alphas x res in ONE call; arrays shaped (len(res), len(alphas))."""
        alphas = np.asarray(alphas, float); res = np.atleast_1d(np.asarray(res, float))
        cl, cd, cm = self.predict(camber, t, np.tile(alphas, len(res)), np.repeat(res, len(alphas)))
        shp = (len(res), len(alphas))
        return cl.reshape(shp), cd.reshape(shp), cm.reshape(shp)

    def confidence(self, camber: Camber, t, alpha_deg, re):
        res, shp = self._run(camber, t, alpha_deg, re)
        return np.asarray(res["analysis_confidence"]).reshape(shp)

    def out_of_range(self, camber: Camber, t, alpha_deg, re):
        r = self.meta["ranges"]
        msgs = []
        mc, _ = camber_descriptors(camber)
        if abs(mc) > r["max_camber"] * 1.02:
            msgs.append(f"camber {abs(mc)*100:.1f}% is beyond the range checked ({r['max_camber']*100:.0f}%)")
        if not r["t"][0] <= t <= r["t"][1]:
            msgs.append(f"thickness {t*100:.1f}% outside the range checked {r['t'][0]*100:.0f}-{r['t'][1]*100:.0f}%")
        if not r["re"][0] <= re <= r["re"][1]:
            msgs.append(f"Reynolds number {re:.2e} outside the range checked {r['re'][0]:.0e}-{r['re'][1]:.0e}")
        if not r["alpha"][0] <= alpha_deg <= r["alpha"][1]:
            msgs.append(f"angle of attack {alpha_deg:.1f} deg outside the range checked")
        conf = float(self.confidence(camber, t, alpha_deg, re).ravel()[0])
        if conf < self.CONF_MIN:
            msgs.append(f"NeuralFoil reports low confidence ({conf:.2f}) at this operating point")
        return msgs


NEURALFOIL_ERROR = None      # why the last NeuralFoil load failed (None = it loaded), shown in the app when the fallback is used


def load_section_model(prefer="neuralfoil", lift_scale=1.0):
    """Default section model: NeuralFoil called directly. Falls back to the trained surrogate if neuralfoil cannot be imported."""
    global NEURALFOIL_ERROR
    if prefer == "neuralfoil":
        try:
            m = NeuralFoilSection(lift_scale=lift_scale)
            NEURALFOIL_ERROR = None
            return m
        except ImportError as e:
            NEURALFOIL_ERROR = f"{type(e).__name__}: {e}"
    if os.path.exists(MODEL_PATH):
        return Surrogate()
    raise RuntimeError("No section model available: `pip install neuralfoil` (recommended) or run `python train_model.py`.")


# --------------------------------------------------------------------------
# 4. Wing planform + lifting line
# --------------------------------------------------------------------------
@dataclass
class Planform:
    span: float          # m
    c_root: float        # m
    c_tip: float         # m
    sweep_le_deg: float = 0.0
    washout_deg: float = 0.0      # tip incidence relative to root (negative = nose down at the tip)
    dihedral_deg: float = 3.0

    @property
    def taper(self): return self.c_tip / self.c_root
    @property
    def area(self): return 0.5 * (self.c_root + self.c_tip) * self.span
    @property
    def aspect_ratio(self): return self.span**2 / self.area
    @property
    def mac(self):
        lam = self.taper
        return 2 / 3 * self.c_root * (1 + lam + lam**2) / (1 + lam)
    @property
    def y_mac(self):
        lam = self.taper
        return self.span / 6 * (1 + 2 * lam) / (1 + lam)
    @property
    def x_le_mac(self): return self.y_mac * np.tan(np.radians(self.sweep_le_deg))
    @property
    def x_ac(self): return self.x_le_mac + 0.25 * self.mac

    def chord(self, y):
        return self.c_root + (self.c_tip - self.c_root) * np.abs(y) / (self.span / 2)

    def x_le(self, y):
        return np.abs(y) * np.tan(np.radians(self.sweep_le_deg))

    def z_dihedral(self, y):
        return np.abs(y) * np.tan(np.radians(self.dihedral_deg))

    def twist(self, y):
        return self.washout_deg * np.abs(y) / (self.span / 2)


def section_slopes(pf: Planform, sec, camber, t, v, n=24):
    """Section lift slope a0 (/rad) and zero-lift angle alpha0 (rad) at each lifting-line station (one model call)."""
    th = (np.arange(1, n + 1)) * np.pi / 2 / n
    y = -pf.span / 2 * np.cos(th)
    c = pf.chord(y)
    re = RHO * v * c / MU
    al = np.arange(-2.0, 6.1, 2.0)                                   # attached-flow range
    cl, _, _ = sec.predict_grid(camber, t, al, re)                    # (stations, alphas)
    x = np.radians(al) - np.radians(al).mean()
    a0 = (cl - cl.mean(axis=1, keepdims=True)) @ x / np.sum(x**2)     # least-squares slope per station, /rad
    cl_at0 = cl.mean(axis=1) - a0 * np.radians(al).mean()             # fitted CL at alpha = 0
    return dict(re=re, a0=a0, alpha0=-cl_at0 / a0)



def lifting_line(pf: Planform, sec, camber, t, v, alpha_root_deg=None, cl_target=None, n=24, sd=None):
    """Glauert lifting line with section slope/zero-lift angle taken from the section model at each
    station's own Reynolds number.  Returns a dict.  Provide alpha_root_deg OR cl_target (wing CL)."""
    th = (np.arange(1, n + 1)) * np.pi / 2 / n
    y = -pf.span / 2 * np.cos(th)
    c = pf.chord(y)
    re = RHO * v * c / MU
    sd = sd or section_slopes(pf, sec, camber, t, v, n)
    re, a0, alpha0 = sd["re"], sd["a0"], sd["alpha0"]
    tw = np.radians(pf.twist(y))
    odd = np.arange(1, 2 * n, 2)
    mu = a0 * c / (4 * pf.span)
    M = np.sin(np.outer(th, odd)) * (mu[:, None] * odd[None, :] + np.sin(th)[:, None])

    def solve(alpha_rad):
        rhs = mu * (alpha_rad + tw - alpha0) * np.sin(th)
        return np.linalg.solve(M, rhs)

    def coeffs(A):
        CL = np.pi * pf.aspect_ratio * A[0]
        CDi = np.pi * pf.aspect_ratio * np.sum(odd * A**2)
        return CL, CDi

    A0 = solve(0.0)
    A1 = solve(np.radians(1.0))
    CL0, _ = coeffs(A0)
    CL1, _ = coeffs(A1)
    slope = (CL1 - CL0) / np.radians(1.0)             # per rad
    if alpha_root_deg is None:
        alpha_rad = (cl_target - CL0) / slope
    else:
        alpha_rad = np.radians(alpha_root_deg)
    A = solve(alpha_rad)
    CL, CDi = coeffs(A)
    cl_local = 4 * pf.span * (np.sin(np.outer(th, odd)) @ A) / c
    alpha_eff = cl_local / a0 + alpha0                # rad, effective section angle
    e = CL**2 / (np.pi * pf.aspect_ratio * CDi) if CDi > 1e-12 else 1.0
    return dict(y=y, c=c, re=re, a0=a0, alpha0=alpha0, A=A, CL=CL, CDi=CDi, e=e, alpha_root=np.degrees(alpha_rad),
                cl_local=cl_local, alpha_eff=np.degrees(alpha_eff), CL_slope=slope, CL0=CL0, th=th)


def section_clmax(sec, camber, t, re_arr):
    """Max section CL over alpha. Evaluated on 5 Reynolds numbers spanning the wing and interpolated to each station
    (chord, hence Re, varies smoothly), so the model is called on ~100 rows instead of ~1000."""
    re_arr = np.atleast_1d(np.asarray(re_arr, float))
    re_g = np.linspace(re_arr.min(), re_arr.max(), 5) if re_arr.max() > re_arr.min() * 1.001 else re_arr[:1]
    alphas = np.arange(0.0, 20.1, 1.0)
    cl, _, _ = sec.predict_grid(camber, t, alphas, re_g)
    i = cl.argmax(axis=1)
    cmax, amax = cl[np.arange(len(i)), i], alphas[i]
    if len(re_g) == 1:
        return np.full(len(re_arr), cmax[0]), np.full(len(re_arr), amax[0])
    return np.interp(re_arr, re_g, cmax), np.interp(re_arr, re_g, amax)


def wing_performance(pf: Planform, sec, camber, t, v, weight_n, cd_par_area_m2):
    """Cruise point for level flight at speed v: alpha, CL, CD breakdown, L/D, stall margin."""
    S = pf.area
    q = 0.5 * RHO * v**2
    cl_req = weight_n / (q * S)
    ll = lifting_line(pf, sec, camber, t, v, cl_target=cl_req)
    # profile drag integrated along the span (section CD at each station's effective alpha and Re)
    cd_sec = sec.predict(camber, t, ll["alpha_eff"], ll["re"])[1]
    y_half = np.abs(ll["y"])
    order = np.argsort(y_half)
    yh, ch, cdh = y_half[order], ll["c"][order], cd_sec[order]
    yh = np.r_[0.0, yh]
    ch = np.r_[pf.c_root, ch]
    cdh = np.r_[cdh[0], cdh]
    cd_profile = 2 * np.trapezoid(ch * cdh, yh) / S
    cd_par = cd_par_area_m2 / S
    cd_tot = cd_profile + ll["CDi"] + cd_par
    # stall check
    clmax, a_stall = section_clmax(sec, camber, t, ll["re"])
    ratio = ll["cl_local"] / clmax
    i_first = int(np.argmax(ratio))
    ratio_max = float(ratio[i_first])
    cl_stall = cl_req / ratio_max if ratio_max > 0 else np.nan
    return dict(ll=ll, S=S, q=q, cl_req=cl_req, cd_profile=cd_profile, cd_induced=ll["CDi"], cd_par=cd_par,
                cd_total=cd_tot, ld=cl_req / cd_tot, lift=weight_n, drag=q * S * cd_tot, alpha=ll["alpha_root"],
                cl_local=ll["cl_local"], clmax_local=clmax, ratio=ratio, ratio_max=ratio_max,
                first_stall_y=float(abs(ll["y"][i_first])), cl_stall=cl_stall)


def wing_polar(pf: Planform, sec, camber, t, v, alphas, cd_par_area_m2):
    """Wing CL, CD, L/D vs root alpha, valid until the first station reaches its clmax (linear lifting line)."""
    S = pf.area
    sd = section_slopes(pf, sec, camber, t, v)
    clmax, _ = section_clmax(sec, camber, t, sd["re"])
    lls = [lifting_line(pf, sec, camber, t, v, alpha_root_deg=float(a), sd=sd) for a in alphas]
    ae = np.concatenate([l["alpha_eff"] for l in lls])
    re = np.concatenate([l["re"] for l in lls])
    cd_all = sec.predict(camber, t, ae, re)[1].reshape(len(lls), -1)
    rows = []
    for a, ll, cd_sec in zip(alphas, lls, cd_all):
        y_half = np.abs(ll["y"]); o = np.argsort(y_half)
        yh = np.r_[0.0, y_half[o]]; ch = np.r_[pf.c_root, ll["c"][o]]; cdh = np.r_[cd_sec[o][0], cd_sec[o]]
        cdp = 2 * np.trapezoid(ch * cdh, yh) / S
        cd = cdp + ll["CDi"] + cd_par_area_m2 / S
        rows.append((float(a), ll["CL"], cd, cdp, ll["CDi"], float((ll["cl_local"] / clmax).max())))
    r = np.array(rows)
    return dict(alpha=r[:, 0], CL=r[:, 1], CD=r[:, 2], CDp=r[:, 3], CDi=r[:, 4], ratio=r[:, 5], ld=r[:, 1] / r[:, 2])


def stall_speed(pf, sec, camber, t, weight_n, v_guess=9.0):
    v = v_guess
    for _ in range(4):
        sd = section_slopes(pf, sec, camber, t, v)
        ll = lifting_line(pf, sec, camber, t, v, cl_target=0.5, sd=sd)
        clmax, _ = section_clmax(sec, camber, t, ll["re"])
        # scale the linear solution so that the first station reaches clmax
        r = (ll["cl_local"] / clmax).max()
        cl_stall = 0.5 / r
        v = np.sqrt(2 * weight_n / (RHO * pf.area * cl_stall))
    return v, cl_stall


# --------------------------------------------------------------------------
# 5. Mass, CG and static stability
# --------------------------------------------------------------------------
@dataclass
class Tail:
    area: float          # m^2
    x_ac: float          # m from wing root LE
    aspect_ratio: float = 3.5
    efficiency: float = 0.9


def wing_structure_cg(pf: Planform, chord_frac=0.40):
    """x-position of the wing structure's centre of mass (area-weighted)."""
    y = np.linspace(0, pf.span / 2, 400)
    c = pf.chord(y)
    x = pf.x_le(y) + chord_frac * c
    return float(np.trapezoid(x * c, y) / np.trapezoid(c, y))


def centre_of_gravity(components):
    """components: list of (name, mass_kg, x_m). Returns (total_mass, x_cg)."""
    m = np.array([c[1] for c in components], float)
    x = np.array([c[2] for c in components], float)
    return float(m.sum()), float(np.sum(m * x) / m.sum())


def neutral_point(pf: Planform, a_w, tail: Tail | None):
    """Stick-fixed neutral point (x from root LE). a_w = wing lift slope per rad."""
    if tail is None or tail.area <= 0:
        return pf.x_ac, 0.0
    a_t = 2 * np.pi * tail.aspect_ratio / (2 + np.sqrt(4 + tail.aspect_ratio**2))     # Helmbold-type slope
    deps = 2 * a_w / (np.pi * pf.aspect_ratio)                                        # downwash gradient
    k = tail.efficiency * (tail.area / pf.area) * (a_t / a_w) * (1 - deps)
    x_np = (pf.x_ac + k * tail.x_ac) / (1 + k)
    return float(x_np), float(k)


def tail_load(pf, perf, cm_ac, x_cg, tail: Tail | None):
    """Tail lift (N, + up) needed for pitch trim in level flight. Moments about the CG, nose-up +."""
    if tail is None or tail.area <= 0:
        return 0.0
    L = perf["lift"]
    M_ac = cm_ac * perf["q"] * pf.area * pf.mac
    Lt = (M_ac + L * (x_cg - pf.x_ac)) / (tail.x_ac - x_cg)
    return float(Lt)


def mass_to_move_cg(total_mass, x_cg, x_target, x_ballast):
    """Ballast mass (kg) at x_ballast that moves the CG to x_target (negative result = remove)."""
    d = x_target - x_cg
    if abs(x_ballast - x_target) < 1e-6:
        return np.nan
    return float(total_mass * d / (x_ballast - x_target))


# --------------------------------------------------------------------------
# 6. Model-based airfoil search + rule-based advice
# --------------------------------------------------------------------------
def search_airfoils(sec, cl_req, re, thickness_options=(0.08, 0.10, 0.12, 0.14), margin=1.3):
    """Evaluate a NACA-style grid with the section model: lowest CD at cl_req subject to clmax >= margin*cl_req.
    Sections thinner than 8% are excluded: hard to build in balsa/foam and prone to laminar bubbles at model Reynolds numbers."""
    alphas = np.arange(-4.0, 18.1, 1.0)
    combos, cams = [], []
    for m in (0.0, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08):
        for p in ((0.4,) if m == 0 else (0.2, 0.3, 0.4, 0.5, 0.6)):
            cam = naca_camber(m, p)
            for t in thickness_options:
                combos.append((m, p, t)); cams.append((cam, t))
    if hasattr(sec, "predict_many"):                  # tree model: ONE batched call on stacked feature rows
        blocks = [make_features(cam.y(FEATURE_X), t, alphas, re, thin_airfoil_alpha0(cam)) for cam, t in cams]
        cl_all, cd_all, _ = sec.predict_many(np.vstack(blocks))
        cl_all, cd_all = cl_all.reshape(len(combos), -1), cd_all.reshape(len(combos), -1)
    else:                                             # direct physics model: one call per airfoil
        out = [sec.predict(cam, t, alphas, re) for cam, t in cams]
        cl_all, cd_all = np.array([o[0] for o in out]), np.array([o[1] for o in out])
    rows = []
    for (m, p, t), cl, cd in zip(combos, cl_all, cd_all):
        i_max = int(np.argmax(cl)); clmax = cl[i_max]
        pre = slice(0, i_max + 1)                       # attached branch only
        if cl_req < cl[pre].min() or cl_req > clmax:
            continue
        cd_at = float(np.interp(cl_req, cl[pre], cd[pre]))
        a_at = float(np.interp(cl_req, cl[pre], alphas[pre]))
        rows.append(dict(m=m, p=p, t=t, cd=cd_at, alpha=a_at, clmax=float(clmax), ld=cl_req / cd_at, ok=clmax >= margin * cl_req))
    return rows


def make_suggestions(ctx: dict):
    """ctx holds numbers computed by the app; returns a list of (severity, title, detail)."""
    out = []
    sm = ctx["static_margin"]
    if sm < 0:
        out.append(("critical", "Model is statically UNSTABLE",
                    f"CG is {abs(sm)*100:.0f}% MAC behind the neutral point. It will pitch up and tumble. "
                    f"Add about {ctx['ballast_g']:.0f} g of nose weight at x={ctx['x_ballast_mm']:.0f} mm, or move the battery forward."))
    elif sm < 0.05:
        out.append(("warning", "Static margin is very small",
                    f"{sm*100:.1f}% MAC. Twitchy and easy to stall. Aim for 8-15% for a trainer "
                    f"(about {ctx['ballast_g']:.0f} g more nose weight at x={ctx['x_ballast_mm']:.0f} mm)."))
    elif sm > 0.25:
        out.append(("warning", "Model is very nose-heavy / over-stable",
                    f"{sm*100:.1f}% MAC. It needs a lot of up-elevator and a high tail download (extra drag and a higher stall speed). "
                    f"Shift weight aft or remove nose ballast."))
    else:
        out.append(("good", "Static margin is in a healthy range", f"{sm*100:.1f}% MAC (target 8-20% for first builds)."))

    if ctx["tail_load_n"] < -0.05 * ctx["weight_n"]:
        out.append(("info", "Tail is pushing down",
                    f"Trim needs {abs(ctx['tail_load_n'])/G*1000:.0f} gf of tail download. That adds induced drag and effectively raises wing loading."))

    ar = ctx["ar"]
    if ar < 5:
        out.append(("info", f"Low aspect ratio (AR = {ar:.1f})",
                    f"Induced drag is {ctx['cdi_frac']*100:.0f}% of total drag. A longer, narrower wing (AR 6-8) improves glide and climb if the structure can take it."))
    elif ar > 10:
        out.append(("info", f"High aspect ratio (AR = {ar:.1f})",
                    "Excellent for gliding but fragile and torsionally flexible; check spar size and tip-stall tendency."))

    e = ctx["e"]
    if e < 0.9:
        out.append(("info", f"Span efficiency e = {e:.2f}",
                    f"Taper ratio {ctx['taper']:.2f}. A taper of 0.4-0.5 is close to the elliptical-loading optimum for a straight wing."))

    if ctx["first_stall_y_frac"] > 0.7 and ctx["ratio_max"] > 0.6:
        out.append(("warning", "Tip stall tendency",
                    f"The tip sections are closest to stall (they reach {ctx['ratio_max']*100:.0f}% of their clmax at cruise). Add 2-3 deg of washout, "
                    "or reduce taper. This avoids a violent wing drop at the stall."))
    if ctx["ratio_max"] >= 1.0:
        out.append(("critical", "The wing cannot hold level flight at this speed",
                    f"At {ctx['v']:.1f} m/s some span stations would need more lift than their section can give (stall). "
                    f"Stall speed is about {ctx['v_stall']:.1f} m/s. Numbers computed at this condition are not valid; increase speed or wing area, or reduce weight."))
    elif ctx["ratio_max"] > 0.85:
        out.append(("critical", "Cruise is too close to stall",
                    f"At {ctx['v']:.1f} m/s the wing is at {ctx['ratio_max']*100:.0f}% of its maximum lift. Fly faster, lighten the model, or add wing area."))
    if ctx["v"] < 1.25 * ctx["v_stall"]:
        out.append(("warning", "Low speed margin",
                    f"Stall speed is {ctx['v_stall']:.1f} m/s. Keep cruise and the landing approach at least 1.3x higher than the stall speed."))

    if ctx["re_mean"] < 1.2e5:
        out.append(("info", "Low-Reynolds regime",
                    f"Mean-chord Re is only {ctx['re_mean']:.1e}. Thin sections suffer laminar separation bubbles here; prefer a cambered section of "
                    "8-12% thickness and a smooth surface. A trip strip (turbulator) can help."))

    if ctx["wing_loading"] > 60:
        out.append(("info", "High wing loading",
                    f"{ctx['wing_loading']:.0f} N/m^2 ({ctx['wing_loading_gdm2']:.0f} g/dm^2) gives fast landings. Trainers usually sit around 20-50 N/m^2."))

    if ctx["alpha"] > 9:
        out.append(("info", "Cruise angle of attack is high",
                    f"{ctx['alpha']:.1f} deg. More camber, a larger wing, or a higher cruise speed will make the flight attitude flatter."))

    best = ctx.get("best_airfoil")
    if best is not None:
        gain = (ctx["cd_sec_now"] - best["cd"]) / ctx["cd_sec_now"] * 100
        if gain > 5:
            out.append(("info", "Airfoil search: a better section exists for this flight condition",
                        f"Camber {best['m']*100:.0f}% at {best['p']*100:.0f}% chord, thickness {best['t']*100:.0f}% is predicted to cut section drag "
                        f"by about {gain:.0f}% at the same lift (stall margin kept at least 1.3x). This optimises CRUISE drag only: a flatter section usually "
                        f"has a higher stall speed and worse slow-flight/launch behaviour. Treat as a hypothesis and verify on a test glide."))
        else:
            out.append(("good", "Section choice is near the airfoil-search optimum", "No NACA-style section on the grid beats it by more than 5% at this flight condition."))
    return out


# --------------------------------------------------------------------------
# Self-test of the physics layer (run: python aero_core.py)
# --------------------------------------------------------------------------
def self_test():
    cam = naca_camber(0.02, 0.4)
    coords, _, _ = airfoil_coordinates(cam, 0.12, n=100)
    sol = PanelSolution(coords)
    a0_th = thin_airfoil_alpha0(cam)
    print(f"NACA 2412  thin-airfoil alpha_L0 = {a0_th:.2f} deg (literature: -2.1 deg)")
    cls = []
    for a in (0, 4, 8):
        cp, cl, cm = sol.surface(a)
        cls.append(cl)
        print(f"  alpha={a:2d}  CL_panel={cl:.3f}  CL_thin={2*np.pi*np.radians(a - a0_th):.3f}  CM_c/4={cm:.3f}  Cp_max={cp.max():.2f}")
    print(f"  panel lift slope = {(cls[2]-cls[0])/np.radians(8):.2f} /rad (2*pi*(1+0.77*t) = {2*np.pi*(1+0.77*0.12):.2f})")
    sym, _, _ = airfoil_coordinates(naca_camber(0, 0.4), 0.12, n=100)
    s2 = PanelSolution(sym)
    print(f"  symmetric section CL at 0 deg = {s2.surface(0)[1]:+.4f} (should be ~0)")


if __name__ == "__main__":
    self_test()
