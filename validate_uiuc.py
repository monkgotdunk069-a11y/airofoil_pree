"""Compare the app's surrogate (and NeuralFoil on the real coordinates) with UIUC wind-tunnel measurements.

Predictors compared, all evaluated at the *measured* alpha and Reynolds number:
  surrogate : aero_core.Surrogate fed ONLY what the app would know: camber line + max thickness
              (camber sampled at 6 stations; thin-airfoil alpha0). Real airfoils' thickness
              distribution differs from the NACA-4 distribution the surrogate was trained on.
  neuralfoil: NeuralFoil ('large') on the full real coordinates - the model that labelled our training data.
  thin      : thin-airfoil theory CL = 2*pi*(alpha-alpha0), and turbulent flat-plate + form-factor CD.

PASS CRITERIA (fixed before the first run - see notebook section 1):
  cruise band  = measured CL in [0.2, 0.9] and Re >= 1e5
  CL : median |error| <= 0.08       CD : median relative error <= 25 %       CM (Vol 3 only): median |error| <= 0.02
"""
import warnings
import numpy as np
import pandas as pd

import aero_core as ac
import train_model as tm
import uiuc_data as ud

CRITERIA = dict(CL_abs=0.08, CD_rel=0.25, CM_abs=0.02)
CRUISE = dict(cl=(0.2, 0.9), re_min=1e5)


def _models():
    return ac.Surrogate()


def build(vols=(1, 2, 3), verbose=True, source="uiuc"):
    import neuralfoil as nf
    sec = _models()
    r = sec.meta["ranges"]
    pts, airfoils, skipped = ud.load_soartech8() if source == "soartech8" else ud.load(vols)
    df = pd.DataFrame(pts)
    shapes = {}
    for key, c in airfoils.items():
        xs, cam, th, coords = ud.section_shape(c)
        shapes[key] = dict(camber=ac.custom_camber(xs, cam), t=th, coords=coords,
                           cmax=float(np.abs(cam).max()), a0=None)
        shapes[key]["a0"] = ac.thin_airfoil_alpha0(shapes[key]["camber"])
        shapes[key]["app_coords"] = ac.airfoil_coordinates(shapes[key]["camber"], th, n=80)[0]

    out = {k: np.full(len(df), np.nan) for k in
           ("cl_s", "cd_s", "cm_s", "cl_nf", "cd_nf", "cm_nf", "conf_nf", "cl_thin", "cd_flat",
            "cl_na", "cd_na", "cm_na")}
    df["thickness"] = np.nan
    df["camber_max"] = np.nan
    n_fail = 0
    groups = df.groupby(["vol", "airfoil", "file", "re"]).indices
    for (vol, name, _f, re), idx in groups.items():
        s = shapes[(vol, name)]
        a = df["alpha"].values[idx]
        cl, cd, cm = sec.predict(s["camber"], s["t"], a, re)
        out["cl_s"][idx], out["cd_s"][idx], out["cm_s"][idx] = cl, cd, cm
        out["cl_thin"][idx] = np.clip(2 * np.pi * np.radians(a - s["a0"]), -1.2, 1.6)
        cf = 0.455 / np.log10(re) ** 2.58
        out["cd_flat"][idx] = 2 * cf * (1 + 2 * s["t"] + 60 * s["t"] ** 4)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = nf.get_aero_from_coordinates(s["coords"], a, re, model_size="large")
            out["cl_nf"][idx], out["cd_nf"][idx], out["cm_nf"][idx] = res["CL"], res["CD"], res["CM"]
            out["conf_nf"][idx] = res["analysis_confidence"]
            # same camber line + max thickness the app knows, but NACA thickness distribution and NeuralFoil
            # called directly (no surrogate): isolates 'shape information lost' from 'tree approximation'
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res2 = nf.get_aero_from_coordinates(s["app_coords"], a, re, model_size="large")
            out["cl_na"][idx], out["cd_na"][idx], out["cm_na"][idx] = res2["CL"], res2["CD"], res2["CM"]
        except Exception as e:                      # keep going, but count it - never hide it
            n_fail += 1
            if verbose:
                print("NeuralFoil failed on", name, re, str(e)[:80])
        df.loc[df.index[idx], "thickness"] = s["t"]
        df.loc[df.index[idx], "camber_max"] = s["cmax"]
    for k, v in out.items():
        df[k] = v
    df["in_train_range"] = ((df.re >= r["re"][0]) & (df.re <= r["re"][1]) & (df.alpha >= r["alpha"][0]) &
                            (df.alpha <= r["alpha"][1]) & (df.thickness >= r["t"][0]) &
                            (df.thickness <= r["t"][1]) & (df.camber_max <= r["max_camber"] * 1.02))
    df.attrs["n_nf_fail"] = n_fail
    df.attrs["skipped"] = skipped
    return df


def cruise_mask(df):
    return df.cl.between(*CRUISE["cl"]) & (df.re >= CRUISE["re_min"])


def summarise(df):
    """Metric table: rows = (quantity, subset, predictor)."""
    rows = []
    cd = df[df.cd.notna()]
    cm = df[df.cm.notna()]
    subsets_cd = {"all": cd, "cruise band": cd[cruise_mask(cd)],
                  "outside cruise band": cd[~cruise_mask(cd)]}
    for sname, d in subsets_cd.items():
        for pname, col in (("surrogate", "cd_s"), ("NeuralFoil (app-style shape)", "cd_na"), ("NeuralFoil", "cd_nf"),
                            ("flat-plate baseline", "cd_flat")):
            ok = d[col].notna() & (d[col] > 0)
            rel = np.abs(d.loc[ok, col] - d.loc[ok, "cd"]) / d.loc[ok, "cd"]
            lr = np.log10(d.loc[ok, col] / d.loc[ok, "cd"])
            rows.append(dict(quantity="CD", subset=sname, predictor=pname, n=int(ok.sum()),
                             median=float(rel.median()), p90=float(rel.quantile(.9)),
                             bias=float(10 ** lr.median() - 1)))
    allp = df
    subsets_cl = {"all": allp, "cruise band": allp[cruise_mask(allp)], "outside cruise band": allp[~cruise_mask(allp)]}
    for sname, d in subsets_cl.items():
        for pname, col in (("surrogate", "cl_s"), ("NeuralFoil (app-style shape)", "cl_na"), ("NeuralFoil", "cl_nf"),
                            ("thin-airfoil baseline", "cl_thin")):
            ok = d[col].notna()
            e = (d.loc[ok, col] - d.loc[ok, "cl"])
            rows.append(dict(quantity="CL", subset=sname, predictor=pname, n=int(ok.sum()),
                             median=float(e.abs().median()), p90=float(e.abs().quantile(.9)), bias=float(e.median())))
    subsets_cm = {"all": cm, "cruise band": cm[cruise_mask(cm)], "outside cruise band": cm[~cruise_mask(cm)]} if len(cm) else {}
    for sname, d in subsets_cm.items():
        for pname, col in (("surrogate", "cm_s"), ("NeuralFoil (app-style shape)", "cm_na"), ("NeuralFoil", "cm_nf")):
            ok = d[col].notna()
            e = (d.loc[ok, col] - d.loc[ok, "cm"])
            rows.append(dict(quantity="CM", subset=sname, predictor=pname, n=int(ok.sum()),
                             median=float(e.abs().median()), p90=float(e.abs().quantile(.9)), bias=float(e.median())))
        zero = pd.Series(d["cm"].median(), index=d.index)
        e = zero - d["cm"]
        rows.append(dict(quantity="CM", subset=sname, predictor="constant-median baseline", n=len(d),
                         median=float(e.abs().median()), p90=float(e.abs().quantile(.9)), bias=float(e.median())))
    return pd.DataFrame(rows)


def zero_lift_table(df):
    """Zero-lift angle per (airfoil, Re run) from the measured / predicted CL(alpha) curves, linear interpolation."""
    def a0(g, col):
        g = g.sort_values("alpha"); a = g.alpha.values; c = g[col].values
        for i in range(len(a) - 1):
            if c[i] <= 0 <= c[i + 1] and c[i + 1] != c[i]:
                return a[i] - c[i] * (a[i + 1] - a[i]) / (c[i + 1] - c[i])
        return np.nan
    rows = []
    for (v, n, f, re), g in df.groupby(["vol", "airfoil", "file", "re"]):
        if g.alpha.min() > -1 or g.alpha.max() < 1 or len(g) < 6:
            continue
        rows.append(dict(airfoil=n, re=re, measured=a0(g, "cl"), surrogate=a0(g, "cl_s"),
                         nf_app=a0(g, "cl_na"), nf_real=a0(g, "cl_nf"), thin_airfoil=a0(g, "cl_thin")))
    return pd.DataFrame(rows).dropna()


def ranking_table(df):
    """Does each predictor put the airfoils in the right ORDER? (what a design search needs).
    Spearman rank correlation across airfoils at Re 1e5-3.5e5."""
    from scipy.stats import spearmanr
    out = []
    m = df[df.alpha.between(3.3, 4.7) & df.re.between(1e5, 3.5e5)]
    g = m.groupby("airfoil").agg(meas=("cl", "median"), surrogate=("cl_s", "median"),
                                 nf_app=("cl_na", "median"), nf_real=("cl_nf", "median"))
    for k in ("surrogate", "nf_app", "nf_real"):
        out.append(dict(test="CL at alpha = 4 deg", predictor=k, n_airfoils=len(g), spearman=float(spearmanr(g.meas, g[k])[0])))
    c = df[df.cd.notna() & df.re.between(1e5, 3.5e5)].copy()
    for k, (cl, cd) in dict(meas=("cl", "cd"), surrogate=("cl_s", "cd_s"), nf_app=("cl_na", "cd_na"), nf_real=("cl_nf", "cd_nf")).items():
        c["ld_" + k] = c[cl] / c[cd]
    h = c.groupby("airfoil").agg(n=("cl", "size"), **{f"ld_{k}": (f"ld_{k}", "max") for k in ("meas", "surrogate", "nf_app", "nf_real")})
    h = h[h.n >= 5]
    for k in ("surrogate", "nf_app", "nf_real"):
        out.append(dict(test="best L/D", predictor=k, n_airfoils=len(h), spearman=float(spearmanr(h.ld_meas, h["ld_" + k])[0])))
    return pd.DataFrame(out), h


def verdict(tab):
    """Apply the pre-stated pass criteria to the surrogate's cruise-band rows."""
    def row(q, p):
        return tab[(tab.quantity == q) & (tab.subset == "cruise band") & (tab.predictor == p)].iloc[0]
    out = []
    for q, lim, kind in (("CL", CRITERIA["CL_abs"], "abs"), ("CD", CRITERIA["CD_rel"], "rel"),
                         ("CM", CRITERIA["CM_abs"], "abs")):
        if q == "CM" and not len(tab[tab.quantity == "CM"]):
            continue
        for p in ("surrogate", "NeuralFoil (app-style shape)", "NeuralFoil"):
            r = row(q, p)
            out.append(dict(quantity=q, predictor=p, n=int(r.n), median_error=float(r["median"]), limit=lim,
                            passed=bool(r["median"] <= lim)))
    return pd.DataFrame(out)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    d = build()
    print("rows", len(d), "airfoils", d.airfoil.nunique(), "NF fails", d.attrs["n_nf_fail"])
    print("in training range:", d.in_train_range.mean().round(3))
    t = summarise(d)
    print(t.round(4).to_string())
    print(verdict(t).round(4).to_string())
    z = zero_lift_table(d)
    for k in ("surrogate", "nf_app", "nf_real", "thin_airfoil"):
        e = z[k] - z.measured
        print("alpha0 err", k, "median %.2f MAE %.2f" % (e.median(), e.abs().mean()))
    print(ranking_table(d)[0].round(3).to_string())
    d.to_pickle("data_uiuc/_eval.pkl")
