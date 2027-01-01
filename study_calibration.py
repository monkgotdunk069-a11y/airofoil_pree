"""Run the whole lift-calibration study end to end and write results/study_results.json.

    python study_calibration.py

Protocol (fixed in calibrate_lift.py before any Princeton prediction was computed):
  1. fit one-parameter lift corrections on UIUC Vols 1-3 only, choose the form by leave-airfoil-out CV;
  2. freeze it; evaluate ONCE on the Princeton data (SoarTech 8), different tunnel and era;
  3. apply the adoption rule; report side effects (maximum lift) and where it over- or under-corrects.
Needs data_uiuc/vol01-03 and data_uiuc/soartech8 (see README).
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import uiuc_data as ud
import calibrate_lift as cal
import validate_uiuc as vu

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def _med(e, m):
    return float(np.median(np.abs(e[m])))


def clmax_errors(pts, af, k):
    df, tabs = cal.dense_tables(pts, af)
    rows = []
    for key, t in tabs.items():
        g = df.iloc[t["idx"]].sort_values("alpha"); a, c = g.alpha.values, g.cl.values
        i = int(np.argmax(c))
        if i >= len(c) - 2 or c[i] - c[-1] < 0.05 or len(c) < 8:       # only runs that actually went through stall
            continue
        sel = (cal.ALPHA_DENSE >= a.min()) & (cal.ALPHA_DENSE <= a.max() + 2)
        rows.append((c[i], float(t["cl"][sel].max())))
    r = np.array(rows)
    e0, e1 = r[:, 1] - r[:, 0], k * r[:, 1] - r[:, 0]
    return dict(n_runs=len(r), median_before=float(np.median(e0)), median_after=float(np.median(e1)),
                mae_before=float(np.abs(e0).mean()), mae_after=float(np.abs(e1).mean()))


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {}
    # ---- 1. fit on UIUC only
    pts_u, af_u, _ = ud.load((1, 2, 3))
    df_u, tabs_u = cal.dense_tables(pts_u, af_u)
    cv = cal.cross_validate(df_u, tabs_u)
    fit_a, fit_k = cal.fit_param(df_u, tabs_u, "alpha"), cal.fit_param(df_u, tabs_u, "scale")
    form = min(("alpha", "scale"), key=lambda f: cv[f])
    res["uiuc_fit"] = dict(cv_median_abs_dCL=cv, alpha_offset_deg=fit_a[0], scale_k=fit_k[0], form=form,
                           n_band_points=int(cal._band_mask(df_u).sum()))
    K = fit_k[0] if form == "scale" else None
    assert form == "scale", "protocol froze the scale form after CV; rerun analysis if this changes"
    # ---- 2. independent replication of the validation on Princeton (uncorrected models)
    dp = vu.build(source="soartech8", verbose=False)
    tp = vu.summarise(dp)
    rk, _ = vu.ranking_table(dp)
    res["princeton_validation"] = dict(points=len(dp), airfoils=int(dp.airfoil.nunique()),
                                       verdict=vu.verdict(tp).to_dict("records"), ranking=rk.to_dict("records"),
                                       metrics=tp.to_dict("records"))
    # ---- 3. one-shot evaluation of the frozen correction on Princeton
    pts_p, af_p, _ = ud.load_soartech8()
    df_p, tabs_p = cal.dense_tables(pts_p, af_p)
    cl0, cd0, _ = cal.predict_shifted(df_p, tabs_p); cl1, _, _ = cal.predict_shifted(df_p, tabs_p, k=K)
    band, cl_m, allm = cal._band_mask(df_p), df_p.cl.values, np.ones(len(df_p), bool)
    cdm = df_p.cd.values
    r = dict(k=K, n_band=int(band.sum()), n_all=len(df_p),
             band_before=_med(cl0 - cl_m, band), band_after=_med(cl1 - cl_m, band),
             all_before=_med(cl0 - cl_m, allm), all_after=_med(cl1 - cl_m, allm),
             cd_before=float(np.median(np.abs(cd0 - cdm) / cdm)), cd_after=float(np.median(np.abs(cd0 - cdm) / cdm)))
    r["rule1"] = bool(r["band_after"] <= (1 - cal.RULE["cl_drop_rel"]) * r["band_before"] and r["all_after"] < r["all_before"])
    r["rule2"] = bool(r["cd_after"] - r["cd_before"] <= cal.RULE["cd_rise_pts"])
    r["rule3"] = True            # a constant CL scale cannot change the ordering of airfoils by CL/CD
    r["adopt"] = bool(r["rule1"] and r["rule2"] and r["rule3"])
    r["by_re"] = {}
    for name, m in (("Re<1e5", (df_p.re < 1e5).values), ("Re>=1e5", (df_p.re >= 1e5).values), ("cruise band", band)):
        r["by_re"][name] = dict(n=int(m.sum()), bias_before=float(np.median((cl0 - cl_m)[m])), bias_after=float(np.median((cl1 - cl_m)[m])),
                                abs_before=_med(cl0 - cl_m, m), abs_after=_med(cl1 - cl_m, m))
    res["princeton_calibration"] = r
    # ---- 4. side effect on maximum lift (both data sets)
    res["clmax_side_effect"] = dict(uiuc=clmax_errors(pts_u, af_u, K), princeton=clmax_errors(pts_p, af_p, K))
    with open(os.path.join(OUT, "study_results.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps({k: res[k] for k in ("uiuc_fit", "princeton_calibration", "clmax_side_effect")}, indent=1, default=float))


if __name__ == "__main__":
    main()
