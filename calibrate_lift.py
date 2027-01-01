"""Lift calibration for the NeuralFoil section model, fitted on UIUC and tested once on Princeton (SoarTech 8).

WHY: validation_uiuc.ipynb found NeuralFoil (app-style shape) over-predicts section CL by about +0.07 in the cruise band.
QUESTION: is that a stable offset that a one-number correction can remove, and does the fix carry over to a
DIFFERENT tunnel and era (Princeton 1987-88) that was never used for fitting?

PRE-REGISTERED PROTOCOL (written BEFORE any Princeton prediction was computed)
  Candidate corrections, each with ONE parameter, applied to the model's output:
    (a) alpha offset  : CL_pred(alpha) := CL_model(alpha - delta_deg)      (an effective-angle shift; CD and CM shift with it)
    (b) lift scale    : CL_pred := k * CL_model
  Fit objective: median |CL_pred - CL_measured| over UIUC Vols 1-3 points in the cruise band
                 (measured CL in [0.2, 0.9] and Re >= 1e5) - the same band as the pass criteria.
  Form selection: leave-airfoil-out cross-validation (GroupKFold, 5 folds, grouped by airfoil name) on UIUC only.
  Final parameter: refit on all UIUC.  Princeton is touched only AFTER the form and parameter are frozen.

  ADOPTION RULE (all must hold on Princeton, cruise band, Re >= 1e5, vs the uncorrected model):
    1. median |dCL| falls by at least 20 % (relative), and it also falls on all Princeton points;
    2. median relative CD error does not rise by more than 2 percentage points;
    3. best-L/D Spearman rank correlation does not fall by more than 0.05.
  If any fails, the correction is NOT adopted and the result is reported as negative.

LIMITS (to state in any write-up): the same airfoil shapes appear in both data sets (E387, SD7037 ...), so this tests
'different tunnel and era', not 'different airfoils'. Selecting the fit band on measured CL is a mild selection effect.
"""
import warnings
import numpy as np
import pandas as pd

import aero_core as ac
import uiuc_data as ud

ALPHA_DENSE = np.arange(-14.0, 28.01, 0.25)
BAND = dict(cl=(0.2, 0.9), re_min=1e5)
RULE = dict(cl_drop_rel=0.20, cd_rise_pts=0.02, spearman_drop=0.05)


def in_band(cl, re):
    return (cl >= BAND["cl"][0]) & (cl <= BAND["cl"][1]) & (re >= BAND["re_min"])


def dense_tables(pts, airfoils, model_size="large"):
    """One NeuralFoil call per (airfoil, run) on a dense alpha grid, with the app's own input reduction
    (camber line + max thickness -> NACA thickness).  Any alpha offset is then a cheap interpolation."""
    import neuralfoil as nf
    df = pd.DataFrame(pts)
    shapes = {}
    for key, c in airfoils.items():
        xs, cam, th, _ = ud.section_shape(c)
        shapes[key] = ac.airfoil_coordinates(ac.custom_camber(xs, cam), th, n=80)[0]
    tabs = {}
    for (vol, name, f, re), idx in df.groupby(["vol", "airfoil", "file", "re"]).indices.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = nf.get_aero_from_coordinates(shapes[(vol, name)], ALPHA_DENSE, re, model_size=model_size)
        tabs[(vol, name, f, re)] = dict(cl=np.asarray(r["CL"]), cd=np.asarray(r["CD"]), cm=np.asarray(r["CM"]), idx=idx)
    return df, tabs


def predict_shifted(df, tabs, delta_deg=0.0, k=1.0):
    """CL, CD, CM at the measured points with alpha shifted by delta and CL scaled by k."""
    cl = np.full(len(df), np.nan); cd = cl.copy(); cm = cl.copy()
    a_all = df["alpha"].values
    for key, t in tabs.items():
        a = a_all[t["idx"]] - delta_deg
        cl[t["idx"]] = k * np.interp(a, ALPHA_DENSE, t["cl"])
        cd[t["idx"]] = np.interp(a, ALPHA_DENSE, t["cd"])
        cm[t["idx"]] = np.interp(a, ALPHA_DENSE, t["cm"])
    return cl, cd, cm


def _band_mask(df):
    return in_band(df.cl.values, df.re.values)


def fit_param(df, tabs, form, rows=None):
    """Grid search the single parameter minimising the median |dCL| on the band points (restricted to `rows`)."""
    band = _band_mask(df)
    if rows is not None:
        m = np.zeros(len(df), bool); m[rows] = True; band = band & m
    grid = np.arange(-1.0, 2.01, 0.05) if form == "alpha" else np.arange(0.70, 1.10, 0.005)
    best = (None, np.inf)
    for g in grid:
        cl, _, _ = predict_shifted(df, tabs, delta_deg=g) if form == "alpha" else predict_shifted(df, tabs, k=g)
        e = np.median(np.abs(cl[band] - df.cl.values[band]))
        if e < best[1]:
            best = (float(g), float(e))
    return best


def cross_validate(df, tabs, n_splits=5, seed=0):
    """Leave-airfoil-out CV on UIUC: fit on train folds, score on the held-out fold. Returns per-form median |dCL|."""
    names = df.airfoil.values
    uniq = np.unique(names)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    folds = np.array_split(uniq, n_splits)
    band = _band_mask(df)
    out = {"none": [], "alpha": [], "scale": []}
    errs = {"none": np.full(len(df), np.nan), "alpha": np.full(len(df), np.nan), "scale": np.full(len(df), np.nan)}
    for f in folds:
        test = np.isin(names, f)
        train_rows = np.where(~test)[0]
        d_a, _ = fit_param(df, tabs, "alpha", train_rows)
        k_s, _ = fit_param(df, tabs, "scale", train_rows)
        for name, kw in (("none", {}), ("alpha", dict(delta_deg=d_a)), ("scale", dict(k=k_s))):
            cl, _, _ = predict_shifted(df, tabs, **kw)
            errs[name][test] = np.abs(cl[test] - df.cl.values[test])
    return {k: float(np.nanmedian(v[band])) for k, v in errs.items()}
