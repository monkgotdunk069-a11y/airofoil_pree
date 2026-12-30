"""
train_model.py -- build the dataset and train the section-aerodynamics surrogate
================================================================================

Data source ("teacher"): NeuralFoil (a neural network trained on many thousands of XFOIL runs,
Peter Sharpe's NeuralFoil project; check its page for the exact citation).  It is used ONLY here, offline, to label airfoils with viscous
CL / CD / CM.  The app itself needs only scikit-learn.

Honest limitations
  * Labels are XFOIL-like predictions, not wind-tunnel measurements.  XFOIL itself is uncertain
    near/after stall and at Re < 1e5.
  * The surrogate therefore inherits those errors; it is only a fast, differentiable-free
    approximation (milliseconds for thousands of shapes), not new physics.

Leakage control
  * Rows from one airfoil are never split across train / validation / test (GroupShuffleSplit on airfoil id).
    A random row split would put neighbouring alphas of the same airfoil in train and test and
    overstate accuracy.

Run:  python train_model.py          (about 3-6 minutes)
"""
import json
import os
import time
import warnings

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

import aero_core as ac

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "models")
os.makedirs(OUT, exist_ok=True)

N_AIRFOILS = 4500
RE_PER_AIRFOIL = 2
ALPHAS = np.arange(-6, 19, 1.0)
RANGES = dict(max_camber=0.09, t=(0.04, 0.18), re=(3e4, 6e5), alpha=(-6.0, 18.0))
FEATURE_NAMES = [f"camber@{x:.2f}" for x in ac.FEATURE_X] + ["thickness", "alpha_deg", "log10_Re", "alpha0_thin", "alpha-alpha0"]
rng = np.random.default_rng(42)


def random_camber():
    if rng.random() < 0.5:                                     # NACA-4 family
        return ac.naca_camber(rng.uniform(0, 0.09), rng.uniform(0.2, 0.7))
    while True:                                                # free-form incl. reflex shapes
        coefs = rng.normal(size=3) * np.array([1.0, 1.0, 0.7])
        cam = ac.poly_camber(coefs, 1.0)
        x = np.linspace(0, 1, 201)
        peak = np.abs(cam.y(x)).max()
        if peak < 1e-4:
            continue
        target = rng.uniform(0.0, 0.09)
        return ac.poly_camber(coefs, target / peak)


def generate():
    import neuralfoil as nf
    X, CL, CD, CM, gid, conf = [], [], [], [], [], []
    t0 = time.time()
    for i in range(N_AIRFOILS):
        cam = random_camber()
        t = rng.uniform(*RANGES["t"])
        coords, _, _ = ac.airfoil_coordinates(cam, t, n=80)
        h = cam.y(ac.FEATURE_X)
        a0 = ac.thin_airfoil_alpha0(cam)
        for _ in range(RE_PER_AIRFOIL):
            re = 10 ** rng.uniform(np.log10(RANGES["re"][0]), np.log10(RANGES["re"][1]))
            r = nf.get_aero_from_coordinates(coords, ALPHAS, re, model_size="large")
            X.append(ac.make_features(h, t, ALPHAS, re, a0))
            CL.append(r["CL"]); CD.append(r["CD"]); CM.append(r["CM"]); conf.append(r["analysis_confidence"])
            gid.append(np.full(len(ALPHAS), i))
        if (i + 1) % 500 == 0:
            print(f"  generated {i+1}/{N_AIRFOILS} airfoils ({time.time()-t0:.0f}s)", flush=True)
    return (np.vstack(X), np.concatenate(CL), np.concatenate(CD), np.concatenate(CM),
            np.concatenate(gid), np.concatenate(conf))


# ---- baselines a student could compute by hand ---------------------------------------------
def baseline_cl(X):
    alpha, a0 = X[:, 7], X[:, 9]
    return np.clip(2 * np.pi * np.radians(alpha - a0), -1.2, 1.6)


def baseline_cd(X):
    re, t = 10 ** X[:, 8], X[:, 6]
    cf = 0.455 / np.log10(re) ** 2.58                          # turbulent flat plate
    return 2 * cf * (1 + 2 * t + 60 * t**4)


def metrics(y, p):
    return dict(r2=float(r2_score(y, p)), mae=float(mean_absolute_error(y, p)),
                rmse=float(np.sqrt(np.mean((y - p) ** 2))))


def fit_hgb(Xtr, ytr, Xva, yva, seed):
    """Fit with a fixed ceiling of trees, then keep the iteration count that is best on the VALIDATION airfoils."""
    m = HistGradientBoostingRegressor(max_iter=700, learning_rate=0.08, max_leaf_nodes=48, min_samples_leaf=40,
                                      l2_regularization=1e-3, early_stopping=False, random_state=seed)
    m.fit(Xtr, ytr)
    errs = [np.mean((yva - p) ** 2) for p in m.staged_predict(Xva)]
    best = int(np.argmin(errs)) + 1
    m2 = HistGradientBoostingRegressor(max_iter=best, learning_rate=0.08, max_leaf_nodes=48, min_samples_leaf=40,
                                       l2_regularization=1e-3, early_stopping=False, random_state=seed)
    m2.fit(Xtr, ytr)
    return m2, best


def main():
    print("1/4 generating labelled data with NeuralFoil ...", flush=True)
    X, CL, CD, CM, gid, conf = generate()
    keep = (conf >= 0.7) & (CD > 1e-4) & np.isfinite(CL) & np.isfinite(CD) & np.isfinite(CM)
    print(f"  rows: {len(CL)}, kept {keep.sum()} after confidence>=0.7 filter ({100*keep.mean():.1f}%)")
    X, CL, CD, CM, gid, conf = X[keep], CL[keep], CD[keep], CM[keep], gid[keep], conf[keep]
    logCD = np.log10(CD)

    print("2/4 grouped split by airfoil (70/15/15) ...", flush=True)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=1)
    tv_idx, te_idx = next(gss.split(X, groups=gid))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=2)
    tr_rel, va_rel = next(gss2.split(X[tv_idx], groups=gid[tv_idx]))
    tr_idx, va_idx = tv_idx[tr_rel], tv_idx[va_rel]
    assert not (set(gid[tr_idx]) & set(gid[te_idx])) and not (set(gid[va_idx]) & set(gid[te_idx])) \
        and not (set(gid[tr_idx]) & set(gid[va_idx])), "airfoil leakage between splits!"
    print(f"  airfoils  train {len(set(gid[tr_idx]))}  val {len(set(gid[va_idx]))}  test {len(set(gid[te_idx]))}  (no overlap, asserted)")

    print("3/4 training ...", flush=True)
    models, iters = {}, {}
    for name, y in (("CL", CL), ("logCD", logCD), ("CM", CM)):
        t0 = time.time()
        models[name], iters[name] = fit_hgb(X[tr_idx], y[tr_idx], X[va_idx], y[va_idx], seed=0)
        print(f"  {name}: {iters[name]} trees ({time.time()-t0:.0f}s)", flush=True)

    print("4/4 evaluating on UNSEEN test airfoils ...", flush=True)
    Xte = X[te_idx]
    pCL = models["CL"].predict(Xte)
    pCD = 10 ** models["logCD"].predict(Xte)
    pCM = models["CM"].predict(Xte)
    report = {"n_rows": int(len(CL)), "n_test_rows": int(len(te_idx)),
              "trees": iters, "teacher": "NeuralFoil 0.4.9 (large), XFOIL-trained", "ranges": RANGES}
    report["CL"] = {"ml": metrics(CL[te_idx], pCL), "thin_airfoil_baseline": metrics(CL[te_idx], baseline_cl(Xte))}
    report["CD"] = {"ml": metrics(CD[te_idx], pCD), "flat_plate_baseline": metrics(CD[te_idx], baseline_cd(Xte)),
                    "ml_median_rel_err_pct": float(np.median(np.abs(pCD - CD[te_idx]) / CD[te_idx]) * 100)}
    report["CM"] = {"ml": metrics(CM[te_idx], pCM), "mean_baseline": metrics(CM[te_idx], np.full(len(te_idx), CM[tr_idx].mean()))}

    # failure analysis: where is the model worst?
    alpha_te, re_te = Xte[:, 7], 10 ** Xte[:, 8]
    fa = []
    for lo in range(-6, 18, 4):
        sel = (alpha_te >= lo) & (alpha_te < lo + 4)
        if sel.sum() > 20:
            fa.append(dict(alpha_lo=lo, alpha_hi=lo + 4, cl_mae=float(mean_absolute_error(CL[te_idx][sel], pCL[sel])),
                           cd_median_rel_pct=float(np.median(np.abs(pCD[sel] - CD[te_idx][sel]) / CD[te_idx][sel]) * 100)))
    report["error_by_alpha"] = fa
    fr = []
    for lo, hi in ((3e4, 8e4), (8e4, 1.5e5), (1.5e5, 3e5), (3e5, 6e5)):
        sel = (re_te >= lo) & (re_te < hi)
        if sel.sum() > 20:
            fr.append(dict(re_lo=lo, re_hi=hi, cl_mae=float(mean_absolute_error(CL[te_idx][sel], pCL[sel])),
                           cd_median_rel_pct=float(np.median(np.abs(pCD[sel] - CD[te_idx][sel]) / CD[te_idx][sel]) * 100)))
    report["error_by_re"] = fr

    # permutation importance on a test subsample (CL model)
    sub = rng.choice(len(te_idx), size=min(3000, len(te_idx)), replace=False)
    pi = permutation_importance(models["CL"], Xte[sub], CL[te_idx][sub], n_repeats=3, random_state=0, scoring="r2")
    report["importance_CL"] = {n: float(v) for n, v in zip(FEATURE_NAMES, pi.importances_mean)}
    pi = permutation_importance(models["logCD"], Xte[sub], logCD[te_idx][sub], n_repeats=3, random_state=0, scoring="r2")
    report["importance_logCD"] = {n: float(v) for n, v in zip(FEATURE_NAMES, pi.importances_mean)}

    sub2 = rng.choice(len(te_idx), size=min(3000, len(te_idx)), replace=False)
    np.savez_compressed(os.path.join(OUT, "test_preds.npz"), alpha=alpha_te[sub2], re=re_te[sub2],
                        cl_true=CL[te_idx][sub2], cl_pred=pCL[sub2], cd_true=CD[te_idx][sub2], cd_pred=pCD[sub2])
    joblib.dump({"models": models, "meta": {"ranges": RANGES, "feature_names": FEATURE_NAMES, "report": report}},
                os.path.join(OUT, "surrogate.joblib"), compress=3)
    with open(os.path.join(OUT, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: report[k] for k in ("CL", "CD", "CM")}, indent=2))
    print("saved ->", OUT)


if __name__ == "__main__":
    main()
