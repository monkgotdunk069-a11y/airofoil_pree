"""Generate every figure and number used in the paper from the validation data.   python make_paper_figures.py
Writes paper/figures/*.png and results/paper_numbers.json.  Needs data_uiuc/ (see README); study_results.json from study_calibration.py.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.stats import spearmanr

import aero_core as ac
import uiuc_data as ud
import validate_uiuc as vu

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "paper", "figures")
RES = os.path.join(HERE, "results")
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)

C = dict(trees="#2563EB", nfa="#F08A24", nfr="#0E9F8E", meas="#1B2B44", grey="#64748B", red="#DC2626")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight"})
rng = np.random.default_rng(0)


def load_eval(name, **kw):
    p = os.path.join(HERE, "data_uiuc", name)
    if os.path.exists(p):
        return pd.read_pickle(p)
    return vu.build(**kw)


def boot_ci(v, n=2000):
    out = []
    for _ in range(n):
        i = rng.integers(0, len(v), len(v)); s = v[i]
        out.append(spearmanr(s[:, 0], s[:, 1])[0])
    return np.nanpercentile(out, [2.5, 97.5])


def paired_ci(v, n=4000):
    """v columns: measured, A, B -> CI of spearman(meas,A) - spearman(meas,B)."""
    d = []
    for _ in range(n):
        i = rng.integers(0, len(v), len(v)); s = v[i]
        d.append(spearmanr(s[:, 0], s[:, 1])[0] - spearmanr(s[:, 0], s[:, 2])[0])
    return np.nanpercentile(d, [2.5, 97.5])


def ranking_frames(d):
    rk, h = vu.ranking_table(d)
    m = d[d.alpha.between(3.3, 4.7) & d.re.between(1e5, 3.5e5)]
    g4 = m.groupby("airfoil").agg(meas=("cl", "median"), surrogate=("cl_s", "median"), nf_app=("cl_na", "median"), nf_real=("cl_nf", "median"))
    H = h.rename(columns={"ld_meas": "meas", "ld_surrogate": "surrogate", "ld_nf_app": "nf_app", "ld_nf_real": "nf_real"})
    return rk, H, g4


def main():
    N = {}
    du = load_eval("_eval.pkl")
    dp = load_eval("_eval_princeton.pkl", source="soartech8")
    study = json.load(open(os.path.join(RES, "study_results.json")))

    # ------------------------------------------------------------------ Fig 1: architecture
    fig, ax = plt.subplots(figsize=(7.6, 3.1)); ax.axis("off"); ax.set_xlim(0, 13); ax.set_ylim(0, 4.4)
    def box(x, y, w, h, t, fc, ec="#1B2B44", fs=6.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.12", fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color="#0B2545")
    def arr(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=1, color="#475569"))
    box(0.1, 1.6, 2.3, 1.4, "Design inputs\ncamber, thickness,\nspan, chords, washout,\nmass layout, speed", "#EEF2FF")
    box(3.1, 2.6, 3.3, 1.5, "Section model (default)\nNeuralFoil on camber + NACA\nthickness; optional lift\nscale 0.91 -> CL, CD, CM", "#FFF4E5")
    box(3.1, 0.3, 3.3, 1.5, "Fallback section model\ngradient-boosted trees trained\non NeuralFoil labels (used if\nthe package is missing)", "#EAF1FF")
    box(7.1, 1.6, 2.4, 1.4, "Lifting-line wing\n(Glauert): wing CL,\ninduced drag,\nstall onset", "#E7F7F4")
    box(10.1, 2.6, 2.8, 1.5, "Balance\nCG, neutral point,\nstatic margin, tail\ntrim load", "#E7F7F4")
    box(10.1, 0.3, 2.8, 1.5, "Advice + airfoil search\nNACA-style grid,\nrule-based suggestions", "#F1F5F9")
    arr(2.4, 2.5, 3.1, 3.2); arr(6.4, 3.3, 7.1, 2.7); arr(6.4, 1.1, 7.1, 1.9); arr(9.5, 2.7, 10.1, 3.2); arr(9.5, 1.9, 10.1, 1.2)
    ax.text(4.75, 2.2, "one or the other", fontsize=6.5, color=C["grey"], ha="center", style="italic")
    fig.savefig(os.path.join(FIG, "fig1_architecture.png")); plt.close(fig)

    # ------------------------------------------------------------------ Fig 2: shape reduction
    pts, airfoils, _ = ud.load((1, 2, 3))
    names = [(1, "E387 (A)"), (1, "FX 63-137 (B)"), (3, "SD7037 (E)"), (1, "A18"), (1, "FX 74-CL5-140 MOD"), (3, "S1223")]
    names = [k for k in names if k in airfoils]
    names += [k for k in airfoils if k not in names and airfoils[k]["kind"] == "tested"][: 6 - len(names)]
    names = names[:6]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 3.3))
    for ax, k in zip(axs.ravel(), names):
        xs, cam, th, co = ud.section_shape(airfoils[k])
        app = ac.airfoil_coordinates(ac.custom_camber(xs, cam), th, n=80)[0]
        ax.plot(co[:, 0], co[:, 1], color=C["meas"], lw=1.5, label="measured shape"); ax.plot(app[:, 0], app[:, 1], color=C["nfa"], lw=1.1, ls="--", label="app input (camber + NACA thickness)")
        ax.plot(xs, cam, color=C["trees"], lw=.9, label="camber line"); ax.set_aspect("equal"); ax.set_ylim(-.1, .19); ax.grid(False)
        ax.set_title(f"{k[1]}  (t = {th*100:.1f}%)", fontsize=8); ax.tick_params(labelsize=7)
    h_, l_ = axs[0, 0].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=7, frameon=False)
    plt.tight_layout(rect=(0, .06, 1, 1)); fig.savefig(os.path.join(FIG, "fig2_shapes.png")); plt.close(fig)

    # ------------------------------------------------------------------ Fig 3: parity (UIUC)
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.2))
    for r, (lab, suf, col) in enumerate((("Gradient-boosted trees", "s", C["trees"]), ("NeuralFoil (app input)", "na", C["nfa"]))):
        ax = axs[r, 0]; ax.scatter(du.cl, du["cl_" + suf], s=2.5, alpha=.22, color=col, rasterized=True); ax.plot([-.7, 2], [-.7, 2], "k", lw=.7)
        ax.set(xlabel="measured CL", ylabel=f"{lab}\npredicted CL"); ax.set_aspect("equal"); ax.set_title("Lift coefficient" if r == 0 else "", fontsize=9)
        d2 = du[du.cd.notna()]; ax = axs[r, 1]; ax.scatter(d2.cd, d2["cd_" + suf], s=2.5, alpha=.22, color=col, rasterized=True); ax.plot([.005, .3], [.005, .3], "k", lw=.7)
        ax.set(xscale="log", yscale="log", xlabel="measured CD", ylabel="predicted CD"); ax.set_title("Drag coefficient (log axes)" if r == 0 else "", fontsize=9)
    plt.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_parity.png")); plt.close(fig)

    # ------------------------------------------------------------------ rankings, CIs (both data sets)
    res_rank = {}
    fig5, ax5 = plt.subplots(figsize=(7.0, 3.0))
    for di, (tag, d) in enumerate((("UIUC", du), ("Princeton", dp))):
        rk, H, g4 = ranking_frames(d)
        res_rank[tag] = {}
        for test, F in (("best L/D", H), ("CL at 4 deg", g4)):
            for k in ("surrogate", "nf_app", "nf_real"):
                v = F[["meas", k]].dropna().values
                r0 = spearmanr(v[:, 0], v[:, 1])[0]; lo, hi = boot_ci(v)
                res_rank[tag][f"{test}|{k}"] = dict(rho=float(r0), lo=float(lo), hi=float(hi), n=len(v))
            for a, b in (("nf_app", "surrogate"), ("nf_real", "nf_app")):
                v = F[["meas", a, b]].dropna().values
                lo, hi = paired_ci(v); diff = spearmanr(v[:, 0], v[:, 1])[0] - spearmanr(v[:, 0], v[:, 2])[0]
                res_rank[tag][f"{test}|paired {a}-{b}"] = dict(diff=float(diff), lo=float(lo), hi=float(hi))
    x = np.arange(2); w = .26
    for j, (k, lab, col) in enumerate((("surrogate", "Gradient-boosted trees", C["trees"]), ("nf_app", "NeuralFoil (app input)", C["nfa"]), ("nf_real", "NeuralFoil (full coordinates)", C["nfr"]))):
        vals = [res_rank[t][f"best L/D|{k}"] for t in ("UIUC", "Princeton")]
        ax5.bar(x + (j - 1) * w, [v["rho"] for v in vals], w, color=col, label=lab,
                yerr=[[v["rho"] - v["lo"] for v in vals], [v["hi"] - v["rho"] for v in vals]], capsize=2, error_kw=dict(lw=.8))
        for xi, v in zip(x + (j - 1) * w, vals):
            ax5.text(xi, v["hi"] + .015, f'{v["rho"]:.2f}', ha="center", fontsize=7)
    ax5.set_xticks(x); ax5.set_xticklabels([f"UIUC (n = {res_rank['UIUC']['best L/D|surrogate']['n']} airfoils)", f"Princeton (n = {res_rank['Princeton']['best L/D|surrogate']['n']} airfoils)"])
    ax5.set_ylim(0, 1.12); ax5.set_ylabel("Spearman rank correlation\n(best L/D vs measured)"); ax5.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=3)
    plt.tight_layout(); fig5.savefig(os.path.join(FIG, "fig5_ranking.png")); plt.close(fig5)
    N["ranking"] = res_rank

    # best L/D scatter (UIUC)
    rk, H, g4 = ranking_frames(du)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, (k, lab, col) in zip(axs, (("surrogate", "Trees", C["trees"]), ("nf_app", "NeuralFoil (app input)", C["nfa"]), ("nf_real", "NeuralFoil (full coords)", C["nfr"]))):
        ax.scatter(H.meas, H[k], s=14, color=col, alpha=.85); lim = [0, 125]; ax.plot(lim, lim, "k", lw=.7)
        ax.set(xlabel="measured best L/D", title=f"{lab}\nρ = {res_rank['UIUC']['best L/D|'+k]['rho']:.2f}", xlim=lim, ylim=lim); ax.title.set_fontsize(8)
    axs[0].set_ylabel("predicted best L/D"); plt.tight_layout(); fig.savefig(os.path.join(FIG, "fig4_bestld_uiuc.png")); plt.close(fig)

    # ------------------------------------------------------------------ Fig 6: bias by alpha (UIUC)
    d = du.copy(); d["abin"] = pd.cut(d.alpha, [-12, -2, 0, 2, 4, 6, 8, 10, 14, 25])
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    g = d.groupby("abin", observed=True).apply(lambda q: pd.Series({"trees": (q.cl_s - q.cl).median(), "nfa": (q.cl_na - q.cl).median(), "nfr": (q.cl_nf - q.cl).median()}))
    xx = np.arange(len(g))
    for j, (k, lab) in enumerate((("trees", "Trees"), ("nfa", "NeuralFoil (app input)"), ("nfr", "NeuralFoil (full coords)"))):
        ax.bar(xx + (j - 1) * .27, g[k], .27, color=C[k], label=lab)
    ax.axhline(0, color="k", lw=.7); ax.set_xticks(xx); ax.set_xticklabels([f"{int(i.left)} to {int(i.right)}" for i in g.index], fontsize=7)
    ax.set(xlabel="angle of attack bin (deg)", ylabel="median CL error\n(predicted - measured)"); ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper left")
    plt.tight_layout(); fig.savefig(os.path.join(FIG, "fig6_bias_alpha.png")); plt.close(fig)

    # ------------------------------------------------------------------ Fig 7: calibration study
    cv = study["uiuc_fit"]["cv_median_abs_dCL"]; pc = study["princeton_calibration"]; cm = study["clmax_side_effect"]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw=dict(width_ratios=[1, 1.15, 1]))
    ax = axs[0]; labs = ["none", "alpha\noffset", "lift\nscale"]; vals = [cv["none"], cv["alpha"], cv["scale"]]
    ax.bar(labs, vals, color=[C["grey"], C["trees"], C["nfr"]]); [ax.text(i, v + .002, f"{v:.3f}", ha="center", fontsize=7) for i, v in enumerate(vals)]
    ax.set(ylabel="median |CL error|", title="(a) UIUC, leave-airfoil-out CV", ylim=(0, .1)); ax.title.set_fontsize(8)
    ax = axs[1]; groups = ["Re < 1e5", "Re ≥ 1e5", "cruise band"]; keys = ["Re<1e5", "Re>=1e5", "cruise band"]; xx = np.arange(3)
    b0 = [pc["by_re"][k]["abs_before"] for k in keys]; b1 = [pc["by_re"][k]["abs_after"] for k in keys]
    ax.bar(xx - .2, b0, .4, color=C["grey"], label="uncorrected"); ax.bar(xx + .2, b1, .4, color=C["nfr"], label="corrected (k = 0.91)")
    for i, (a_, b_) in enumerate(zip(b0, b1)): ax.text(i - .2, a_ + .002, f"{a_:.3f}", ha="center", fontsize=6.5); ax.text(i + .2, b_ + .002, f"{b_:.3f}", ha="center", fontsize=6.5)
    ax.set_xticks(xx); ax.set_xticklabels(groups, fontsize=7); ax.set(title="(b) Princeton (held out)", ylim=(0, .14)); ax.title.set_fontsize(8); ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    ax = axs[2]; xx = np.arange(2)
    for j, (k, col, lab) in enumerate((("median_before", C["grey"], "uncorrected"), ("median_after", C["nfr"], "corrected"))):
        vals = [cm["uiuc"][k], cm["princeton"][k]]; ax.bar(xx + (j - .5) * .38, vals, .38, color=col, label=lab)
        for xi, v in zip(xx + (j - .5) * .38, vals): ax.text(xi, v + (.006 if v >= 0 else -.02), f"{v:+.2f}", ha="center", fontsize=6.5)
    ax.axhline(0, color="k", lw=.7); ax.set_xticks(xx); ax.set_xticklabels([f"UIUC\n({cm['uiuc']['n_runs']} runs)", f"Princeton\n({cm['princeton']['n_runs']} runs)"], fontsize=7)
    ax.set(title="(c) Side effect: CLmax error", ylim=(-.12, .19)); ax.title.set_fontsize(8)
    plt.tight_layout(); fig.savefig(os.path.join(FIG, "fig7_calibration.png")); plt.close(fig)

    # ------------------------------------------------------------------ Fig 8: effect of calibration on design outputs
    raw, cal = ac.NeuralFoilSection(), ac.NeuralFoilSection(lift_scale=ac.CALIBRATED_LIFT_SCALE)
    W = 0.9 * ac.G; rows = []
    for span, cr, ct in ((1.2, .2, .14), (1.6, .22, .12)):
        pf = ac.Planform(span=span, c_root=cr, c_tip=ct, washout_deg=2.0)
        for m, p, t in ((.02, .4, .12), (.04, .4, .10), (.06, .4, .08)):
            cam = ac.naca_camber(m, p); o = {}
            for nm, sec in (("raw", raw), ("cal", cal)):
                perf = ac.wing_performance(pf, sec, cam, t, 11.0, W, 0.0009); vs, _ = ac.stall_speed(pf, sec, cam, t, W, 8.0)
                npx, _ = ac.neutral_point(pf, perf["ll"]["CL_slope"], ac.Tail(0.03, 0.6)); o[nm] = (perf["alpha"], perf["ld"], vs, npx * 1000)
            rows.append(dict(design=f"AR {pf.aspect_ratio:.1f}, NACA {m*100:.0f}/{p*100:.0f}, t {t*100:.0f}%", d_alpha=o["cal"][0] - o["raw"][0],
                             d_ld=100 * (o["cal"][1] / o["raw"][1] - 1), d_vs=100 * (o["cal"][2] / o["raw"][2] - 1), d_np=o["cal"][3] - o["raw"][3]))
    R = pd.DataFrame(rows); N["design_effect"] = R.to_dict("records")
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.5), sharey=True)
    for ax, (k, lab) in zip(axs, (("d_alpha", "cruise angle (deg)"), ("d_vs", "stall speed (%)"), ("d_np", "neutral point (mm)"), ("d_ld", "glide ratio L/D (%)"))):
        ax.barh(np.arange(len(R)), R[k], color=C["nfr"] if k != "d_ld" else C["grey"]); ax.axvline(0, color="k", lw=.7); ax.set_title(lab, fontsize=8)
        for i, v in enumerate(R[k]): ax.text(v + (.02 * (abs(R[k]).max() or 1)) * (1 if v >= 0 else -1), i, f"{v:+.1f}", va="center", fontsize=6.5, ha="left" if v >= 0 else "right")
        ax.tick_params(labelsize=7); ax.margins(x=.25)
    axs[0].set_yticks(np.arange(len(R))); axs[0].set_yticklabels(R.design, fontsize=6.5); axs[0].invert_yaxis()
    plt.tight_layout(); fig.savefig(os.path.join(FIG, "fig8_design_effect.png")); plt.close(fig)

    # ------------------------------------------------------------------ extra numbers
    zu, zp = vu.zero_lift_table(du), vu.zero_lift_table(dp)
    N["zero_lift_mae"] = {t: {k: float((z[k] - z.measured).abs().mean()) for k in ("surrogate", "nf_app", "nf_real", "thin_airfoil")} for t, z in (("UIUC", zu), ("Princeton", zp))}
    N["princeton_zero_lift_runs"], N["uiuc_zero_lift_runs"] = len(zp), len(zu)
    def tab(d): return vu.summarise(d)
    N["uiuc_metrics"], N["princeton_metrics"] = tab(du).to_dict("records"), tab(dp).to_dict("records")
    N["counts"] = dict(uiuc_points=len(du), uiuc_airfoils=int(du.airfoil.nunique()), princeton_points=len(dp), princeton_airfoils=int(dp.airfoil.nunique()),
                       uiuc_in_range=float(du.in_train_range.mean()), princeton_in_range=float(dp.in_train_range.mean()))
    # CD bias in cruise band (NeuralFoil app input)
    for tag, d in (("uiuc", du), ("princeton", dp)):
        c = d[d.cd.notna() & vu.cruise_mask(d)]
        N[f"{tag}_cd_bias_nfa_pct"] = float(100 * (10 ** np.log10(c.cd_na / c.cd).median() - 1))
    with open(os.path.join(RES, "paper_numbers.json"), "w") as f:
        json.dump(N, f, indent=1, default=float)
    print(json.dumps({k: N[k] for k in ("counts", "zero_lift_mae", "uiuc_cd_bias_nfa_pct", "princeton_cd_bias_nfa_pct")}, indent=1))
    print("ranking Princeton:", {k: round(v["rho"], 3) for k, v in N["ranking"]["Princeton"].items() if "|paired" not in k})


if __name__ == "__main__":
    main()
