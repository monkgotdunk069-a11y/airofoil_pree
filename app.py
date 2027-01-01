"""
AeroPredict  --  aerodynamic and stability prediction for model aircraft (Streamlit app)
Run:  python -m streamlit run app.py      (or double-click run_app.bat)
"""
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import aero_core as ac
import aero_viz as av
import ui

st.set_page_config(page_title="AeroPredict", page_icon=ui.favicon(), layout="wide", initial_sidebar_state="expanded")
st.markdown(ui.CSS, unsafe_allow_html=True)

BLUE, ORANGE, GREEN, RED, GREY, PURPLE = ui.BLUE, ui.ORANGE, ui.TEAL, ui.RED, ui.SLATE, ui.PURPLE
TEMPLATE = ui.register_plotly_template()
HERE = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def _nf_model(scale: float):
    return ac.NeuralFoilSection(lift_scale=scale)      # exceptions are not cached, so a transient import failure cannot stick


def get_sec(scale: float):
    """Section model used by every calculation: NeuralFoil if it imports (optionally lift-calibrated), else the trained surrogate."""
    try:
        ac.NEURALFOIL_ERROR = None
        return _nf_model(scale)
    except ImportError as e:
        ac.NEURALFOIL_ERROR = f"{type(e).__name__}: {e}"
    if SURR_MODEL() is not None:
        return SURR_MODEL()
    return f"NeuralFoil could not be loaded ({ac.NEURALFOIL_ERROR}) and no trained surrogate exists. Run: pip install neuralfoil"


@st.cache_resource
def load_surrogate():
    """The gradient-boosting surrogate, used by the 'Model & trust' view (None if not trained)."""
    return ac.Surrogate() if os.path.exists(ac.MODEL_PATH) else None


SURR_MODEL = load_surrogate


_base = get_sec(1.0)
if isinstance(_base, str):
    st.error(_base)
    st.stop()
USING_NF = bool(getattr(_base, "is_neuralfoil", hasattr(_base, "lift_scale")))   # not isinstance(): cached objects outlive a module reload
SURR = load_surrogate()

# ----------------------------------------------------------------------------------------------
# Sidebar: all inputs
# ----------------------------------------------------------------------------------------------
st.sidebar.markdown('<div class="side-h">Design inputs</div>', unsafe_allow_html=True)
st.sidebar.caption("Percentages are relative to the local chord (wing width, leading edge to trailing edge) unless stated. "
                   "Hover the (?) icons for typical values.")

CAMBER_MODES = {"Max camber + position": "NACA-style: camber and its position", "Draw camber line (points)": "Custom: draw the camber line"}
with st.sidebar.expander("1. Airfoil section", expanded=True):
    mode = st.radio("Camber input", list(CAMBER_MODES), format_func=CAMBER_MODES.get, label_visibility="collapsed")
    if mode == "Max camber + position":
        m_pct = st.slider("Maximum camber, m  (% of chord)", 0.0, 9.0, 4.0, 0.1, format="%.1f%%",
                          help="How much the wing's centre line is curved: the height of the camber line at its highest point. "
                               "0% = symmetric (aerobatic). Typical: 2-4% trainers and sport models, 5-8% slow flyers, gliders and indoor models. More camber gives more lift at a given angle, but more drag at high speed.")
        p_pct = st.slider("Position of maximum camber, p  (% of chord from leading edge)", 20, 70, 40, 1, format="%d%%",
                          help="Where along the chord the camber peaks. 40% is the standard choice. Further aft (50-60%) gives a higher zero-lift moment (more nose-down pitching) and a gentler stall.")
        cust = None
    else:
        st.caption("Camber line height y/c as a percentage of chord at chordwise stations x/c (0 = leading edge, 1 = trailing edge). Edit, add or delete rows; (0, 0) and (1, 0) are fixed.")
        default = pd.DataFrame({"x/c": [0.0, 0.1, 0.25, 0.4, 0.6, 0.8, 1.0],
                                "camber %": [0.0, 2.6, 3.8, 4.0, 3.2, 1.6, 0.0]})
        df = st.data_editor(default, num_rows="dynamic", hide_index=True, key="camber_pts", column_config={
            "x/c": st.column_config.NumberColumn("Station x/c", help="Fraction of chord from the leading edge (0 to 1).", min_value=0.0, max_value=1.0, format="%.2f"),
            "camber %": st.column_config.NumberColumn("Camber y/c (%)", help="Height of the camber line, % of chord.", format="%.2f%%")})
        df = df.dropna()
        cust = (tuple(df["x/c"].astype(float)), tuple(df["camber %"].astype(float) / 100)) if len(df) >= 3 else None
        m_pct, p_pct = 4.0, 40
    t_pct = st.slider("Maximum thickness, t/c  (% of chord)", 4.0, 18.0, 10.0, 0.5, format="%.1f%%",
                      help="Thickness of the wing section at its thickest point. Typical: 8-10% fast and light models, 10-12% general-purpose, 12-15% slow, sturdy or foam wings. "
                           "Thicker is stronger and easier to build; thinner has less drag but stalls more sharply at model Reynolds numbers (below about 8% is hard to build).")
    if mode == "Max camber + position":
        _exact = float(m_pct).is_integer() and p_pct % 10 == 0 and float(t_pct).is_integer()
        _code = f"{int(round(m_pct))}{int(round(p_pct / 10))}{int(round(t_pct)):02d}"
        st.markdown(f"**Section: NACA {_code}**" + ("" if _exact else " (nearest 4-digit code)") +
                    f"  \n{m_pct:.1f}% camber at {p_pct}% chord, {t_pct:.1f}% thick")

with st.sidebar.expander("2. Wing planform (plan view)", expanded=True):
    span_cm = st.slider("Wing span, b  (tip to tip)", 40, 250, 100, 1, format="%d cm", help="Typical: 80-120 cm park flyers, 150-250 cm gliders. Longer span lowers induced drag.")
    cr_cm = st.slider("Root chord, cᵣ  (width at the fuselage)", 8.0, 40.0, 20.0, 0.5, format="%.1f cm")
    ct_cm = st.slider("Tip chord, cₜ  (width at the wing tip)", 4.0, 40.0, 14.0, 0.5, format="%.1f cm",
                      help="Tip chord cannot exceed the root chord. Taper (cₜ/cᵣ about 0.4-0.7) reduces induced drag and tip stalling.")
    sweep = st.slider("Leading-edge sweep, Λ  (backward angle)", 0.0, 30.0, 0.0, 0.5, format="%.1f°", help="0° = straight wing. Above 10° the lifting-line model is only a rough guide.")
    washout = st.slider("Washout  (tip twisted nose-down)", 0.0, 6.0, 2.0, 0.5, format="%.1f°", help="Gives the wing tips a lower angle of attack than the root so the root stalls first, keeping aileron control. Typical 1-3°.")
    dihedral = st.slider("Dihedral, Γ  (display only)", 0.0, 10.0, 3.0, 0.5, format="%.1f°", help="Upward tilt of each wing half. Shown in the 3-D model; not used in the calculations.")
    _pf = ac.Planform(span_cm / 100, cr_cm / 100, min(ct_cm, cr_cm) / 100)
    st.caption(f"Derived: wing area **S = {_pf.area*100:.1f} dm²** · aspect ratio **AR = {_pf.aspect_ratio:.1f}** · "
               f"taper **λ = {_pf.taper:.2f}** · mean chord **MAC = {_pf.mac*100:.1f} cm**")

with st.sidebar.expander("3. Flight condition", expanded=True):
    v = st.slider("Cruise speed, V  (airspeed)", 5.0, 30.0, 11.0, 0.5, format="%.1f m/s", help="Typical: 8-12 m/s (30-43 km/h) trainers and gliders, 15-25 m/s fast sport models.")
    st.caption(f"= {v*3.6:.0f} km/h")
    par_cm2 = st.slider("Drag area of everything except the wing, CdA", 2.0, 60.0, 15.0, 1.0, format="%d cm²",
                        help="Drag area (drag coefficient x frontal area) of the fuselage, tail and landing gear. A slim glider fuselage is 2-5 cm², a boxy trainer with fixed gear 20-40 cm². "
                             "This is your estimate: the tool does not compute it.")

with st.sidebar.expander("4. Mass and balance", expanded=False):
    dens = st.slider("Wing structure mass per unit area", 3.0, 20.0, 8.0, 0.5, format="%.1f g/dm²",
                     help="Mass of the wing structure per dm² of wing area. Built-up balsa 3-6, foam-core with covering 7-12, EPP/foam 10-20.")
    st.caption("Fuselage components. Position x is measured aft from the wing root leading edge, in mm (negative = ahead of it).")
    comp_default = pd.DataFrame({
        "component": ["Motor + propeller", "Battery", "ESC + receiver + servos", "Fuselage structure", "Tail group"],
        "mass g": [75.0, 110.0, 55.0, 85.0, 45.0],
        "x mm": [-230.0, -80.0, 20.0, 120.0, 560.0]})
    comp = st.data_editor(comp_default, num_rows="dynamic", hide_index=True, key="components", column_config={
        "component": st.column_config.TextColumn("Component"),
        "mass g": st.column_config.NumberColumn("Mass (g)", format="%.0f g", min_value=0.0),
        "x mm": st.column_config.NumberColumn("Position x (mm)", format="%.0f mm", help="Centre of mass, measured aft from the wing root leading edge.")}).dropna()
    tail_area_dm2 = st.slider("Horizontal tail area, Sₜ", 0.0, 12.0, 3.2, 0.1, format="%.1f dm²", help="0 = flying wing (no tail). Typical tail area is 15-25% of wing area.")
    tail_x_mm = st.slider("Tail position, xₜ  (aft of wing root leading edge)", 200, 1200, 560, 10, format="%d mm")
    tail_ar = st.slider("Tail aspect ratio, ARₜ", 2.0, 6.0, 3.5, 0.1, format="%.1f", help="Tail span squared divided by tail area. Typical 3-5.")
    target_sm = st.slider("Target static margin  (% of mean chord)", 5, 25, 12, 1, format="%d%%",
                          help="Stability reserve: distance between the centre of gravity and the neutral point as a share of the mean chord. 8-20% is a good first-build range; below 5% is marginal, negative is unstable.") / 100

with st.sidebar.expander("5. Model", expanded=False):
    calibrate = st.toggle("Calibrate lift to wind-tunnel data", value=USING_NF, disabled=not USING_NF,
                          help=f"Multiplies predicted section lift by {ac.CALIBRATED_LIFT_SCALE}. Fitted on UIUC wind-tunnel data and then checked once on an independent "
                               "tunnel (Princeton): median lift error in cruise fell by 44%. Side effect: maximum lift is also 9% lower, so predicted stall speed is higher (safer).")
    if USING_NF:
        st.caption("On: lift reduced by 9% to match wind-tunnel data. Off: raw NeuralFoil, which over-predicts lift by about 0.07 in cruise.")
    else:
        st.caption("NeuralFoil could not be loaded, so the fallback surrogate is used (no calibration available)."
                   + (f" Reason: `{ac.NEURALFOIL_ERROR}`" if ac.NEURALFOIL_ERROR else ""))
lift_scale = ac.CALIBRATED_LIFT_SCALE if (USING_NF and calibrate) else 1.0
SEC_LABEL = ("NeuralFoil, lift-calibrated" if lift_scale != 1.0 else "NeuralFoil") if USING_NF else "ML surrogate (fallback)"

cfg = dict(
    ver=6, engine=SEC_LABEL, lift_scale=lift_scale,   # bump ver when aero_core changes: st.cache_data is keyed on inputs, not code
    mode=mode, m=m_pct / 100, p=p_pct / 100, cust=cust, t=t_pct / 100,
    span=span_cm / 100, cr=cr_cm / 100, ct=min(ct_cm, cr_cm) / 100, sweep=sweep, washout=washout, dihedral=dihedral,
    v=v, par=par_cm2 * 1e-4, dens=dens,
    comp=[(str(r["component"]), float(r["mass g"]) / 1000, float(r["x mm"]) / 1000) for _, r in comp.iterrows()],
    tail_area=tail_area_dm2 * 1e-2, tail_x=tail_x_mm / 1000, tail_ar=tail_ar, target_sm=target_sm)

SEC = get_sec(cfg["lift_scale"])

if mode != "Max camber + position" and cust is None:
    st.warning("Add at least 3 camber points.")
    st.stop()
if not cfg["comp"]:
    st.warning("Add at least one fuselage component.")
    st.stop()


# ----------------------------------------------------------------------------------------------
# Analysis (cached on the inputs)
# ----------------------------------------------------------------------------------------------
def build_camber(c):
    return ac.custom_camber(*c["cust"]) if c["cust"] is not None else ac.naca_camber(c["m"], c["p"])


@st.cache_data(show_spinner="Analysing wing ...")
def analyze(c: dict):
    cam = build_camber(c)
    t = c["t"]
    pf = ac.Planform(c["span"], c["cr"], c["ct"], c["sweep"], c["washout"], c["dihedral"])
    S, mac = pf.area, pf.mac

    # ---- mass & CG
    wing_mass = c["dens"] * 1e-3 * (S * 100)                       # g/dm^2 * dm^2 -> kg
    x_wing = ac.wing_structure_cg(pf)
    comps = list(c["comp"]) + [("Wing structure", wing_mass, x_wing)]
    mass, x_cg = ac.centre_of_gravity(comps)
    W = mass * ac.G

    # ---- cruise point, stall, polars
    perf = ac.wing_performance(pf, SEC, cam, t, c["v"], W, c["par"])
    v_stall, cl_stall = ac.stall_speed(pf, SEC, cam, t, W, v_guess=c["v"] * 0.7)
    ll = perf["ll"]
    re_mac = ac.RHO * c["v"] * mac / ac.MU
    alphas = np.arange(-6, 19, 1.0)
    cl_sec, cd_sec, cm_sec = SEC.predict(cam, t, alphas, re_mac)
    coords, upper, lower = ac.airfoil_coordinates(cam, t, n=80)
    sol = ac.PanelSolution(coords)
    panel_cl = np.array([sol.surface(a)[1] for a in alphas])
    a0_thin = ac.thin_airfoil_alpha0(cam)
    a_wing = np.arange(-4, 16.01, 1.0)
    wp = ac.wing_polar(pf, SEC, cam, t, c["v"], a_wing, c["par"])
    # linear lifting line is invalid after the first section stalls: record the onset and cut the curves there
    over = np.where(wp["ratio"] >= 1.0)[0]
    a_stall = float(np.interp(1.0, wp["ratio"][: over[0] + 1], wp["alpha"][: over[0] + 1])) if len(over) else None
    keep = wp["ratio"] < 1.0
    wp = {k_: v_[keep] for k_, v_ in wp.items()}

    # ---- stability
    yabs = np.abs(ll["y"]); o = np.argsort(yabs)
    alpha_eff_mac = float(np.interp(pf.y_mac, yabs[o], ll["alpha_eff"][o]))
    cm_ac = float(SEC.predict(cam, t, alpha_eff_mac, re_mac)[2][0])
    tail = ac.Tail(c["tail_area"], c["tail_x"], c["tail_ar"]) if c["tail_area"] > 0 else None
    x_np, k_tail = ac.neutral_point(pf, ll["CL_slope"], tail)
    sm = (x_np - x_cg) / mac
    Lt = ac.tail_load(pf, perf, cm_ac, x_cg, tail)
    x_target = x_np - c["target_sm"] * mac
    x_ball = min(x for _, _, x in c["comp"])
    ballast = ac.mass_to_move_cg(mass, x_cg, x_target, x_ball)

    # ---- airfoil search at this flight condition
    rows = ac.search_airfoils(SEC, perf["cl_req"], re_mac)
    ok = sorted([r for r in rows if r["ok"]], key=lambda r: r["cd"])
    best = ok[0] if ok else None
    cd_now = float(np.interp(perf["cl_req"], cl_sec[: int(np.argmax(cl_sec)) + 1], cd_sec[: int(np.argmax(cl_sec)) + 1]))

    ctx = dict(static_margin=sm, ballast_g=abs(ballast) * 1000 if np.isfinite(ballast) else 0.0, x_ballast_mm=x_ball * 1000,
               tail_load_n=Lt, weight_n=W, ar=pf.aspect_ratio, cdi_frac=perf["cd_induced"] / perf["cd_total"], e=ll["e"],
               taper=pf.taper, first_stall_y_frac=perf["first_stall_y"] / (pf.span / 2), ratio_max=perf["ratio_max"], v=c["v"],
               v_stall=v_stall, re_mean=re_mac, wing_loading=W / S, wing_loading_gdm2=mass * 1000 / (S * 100), alpha=perf["alpha"],
               best_airfoil=best, cd_sec_now=cd_now)
    advice = ac.make_suggestions(ctx)
    warn = SEC.out_of_range(cam, t, perf["alpha"], re_mac)

    # ---- spanwise arrays for plots
    return dict(pf=pf, mass=mass, x_cg=x_cg, W=W, wing_mass=wing_mass, x_wing=x_wing, comps=comps, perf=perf, v_stall=v_stall,
                cl_stall=cl_stall, re_mac=re_mac, alphas=alphas, cl_sec=cl_sec, cd_sec=cd_sec, cm_sec=cm_sec, panel_cl=panel_cl,
                a0_thin=a0_thin, wp=wp, a_stall=a_stall, a_wing=a_wing, upper=upper, lower=lower, coords=coords, cm_ac=cm_ac, x_np=x_np, sm=sm,
                Lt=Lt, ballast=ballast, x_ball=x_ball, x_target=x_target, tail=tail, k_tail=k_tail, rows=rows, best=best,
                advice=advice, warn=warn, alpha_eff_mac=alpha_eff_mac, ctx=ctx, cd_now=cd_now)


R = analyze(cfg)
cam = build_camber(cfg)
pf, perf, ll = R["pf"], R["perf"], R["perf"]["ll"]


def fig_style(fig, h=420, **kw):
    fig.update_layout(template=TEMPLATE, height=h, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2), **kw)
    return fig


def render_footer():
    st.markdown(ui.footer(f"Section model: {SEC_LABEL} · lifting-line wing theory · panel-method flow visualisation"), unsafe_allow_html=True)


# ----------------------------------------------------------------------------------------------
# Header + KPIs
# ----------------------------------------------------------------------------------------------
sm_state = "stable" if R["sm"] > 0.05 else ("marginal" if R["sm"] > 0 else "UNSTABLE")
sm_tone = "good" if R["sm"] > 0.05 else ("warn" if R["sm"] > 0 else "bad")
v_ratio = cfg["v"] / R["v_stall"] if R["v_stall"] > 0 else 9.9
n_sev = {k_: sum(1 for a_ in R["advice"] if a_[0] == k_) for k_ in ("critical", "warning", "info", "good")}
st.markdown(ui.brand_bar([
    (SEC_LABEL, "ok" if USING_NF else "warn"),
    ("Checked on 2 wind-tunnel datasets", "ok" if USING_NF else ""),
    (f"v{ui.__version__}", "")]), unsafe_allow_html=True)
st.markdown(ui.design_line([f"<b>{cam.label}</b>", f"span <b>{cfg['span']*100:.0f} cm</b>",
                            f"chord <b>{cfg['cr']*100:.0f} → {cfg['ct']*100:.0f} cm</b>", f"thickness <b>{cfg['t']*100:.0f}%</b>",
                            f"cruise <b>{cfg['v']:.1f} m/s</b>"]), unsafe_allow_html=True)
st.markdown(ui.kpi_grid([
    ui.kpi("Glide ratio L/D", f"{perf['ld']:.1f}", "", f"drag <b>{perf['drag']*1000:.0f} mN</b> at cruise", "info"),
    ui.kpi("Sink rate", f"{cfg['v']/perf['ld']:.2f}", "m/s", "at cruise speed", "info"),
    ui.kpi("Stall speed", f"{R['v_stall']:.1f}", "m/s", f"cruise is <b>{v_ratio:.2f}×</b> stall", "good" if v_ratio >= 1.3 else ("warn" if v_ratio >= 1.1 else "bad")),
    ui.kpi("Cruise angle", f"{perf['alpha']:.1f}", "°", f"wing CL <b>{perf['cl_req']:.2f}</b>", "neutral"),
    ui.kpi("Static margin", f"{R['sm']*100:.0f}", "% MAC", f"<b>{sm_state}</b>", sm_tone),
    ui.kpi("Take-off weight", f"{R['mass']*1000:.0f}", "g", f"{R['mass']*1000/(pf.area*100):.1f} g/dm² loading", "neutral")]), unsafe_allow_html=True)
tags = [(f"{n_sev['critical']} critical", "crit" if n_sev["critical"] else ""), (f"{n_sev['warning']} {'warning' if n_sev['warning'] == 1 else 'warnings'}", "warn" if n_sev["warning"] else ""),
        (f"{n_sev['info']} {'note' if n_sev['info'] == 1 else 'notes'}", "info" if n_sev["info"] else ""), (f"{n_sev['good']} {'check' if n_sev['good'] == 1 else 'checks'} passed", "good" if n_sev["good"] else "")]
st.markdown(ui.status_strip("bad" if n_sev["critical"] else ("warn" if n_sev["warning"] else "good"),
                            "Design review", tags), unsafe_allow_html=True)

for w in R["warn"]:
    st.warning(f"{w[0].upper() + w[1:]}. Predictions here are not checked against data; treat them with caution.")

if perf["ratio_max"] >= 1.0:
    st.error(f"Stalled at {cfg['v']:.1f} m/s: the wing cannot generate enough lift for this weight. Results below are not physically valid. "
             f"Stall speed is about {R['v_stall']:.1f} m/s.")
if cfg["sweep"] > 10:
    st.warning("Sweep above 10°: the lifting-line model ignores sweep effects on lift slope and stall; treat results as rough.")
NAMES = ["Aircraft model", "Results & advice", "Airfoil & polars", "Wing, CG & balance", "Flow animation", "Model & trust"]
V_MODEL, V_RES, V_AIR, V_WING, V_ANIM, V_ML = NAMES
# A segmented selector (not st.tabs): only the chosen view is built, so 3-D plots are never laid out while hidden.
view = st.segmented_control("View", NAMES, default=NAMES[0], label_visibility="collapsed", key="view") or NAMES[0]

# ----------------------------------------------------------------------------------------------
# Aircraft model: what the design actually looks like
# ----------------------------------------------------------------------------------------------
if view == V_MODEL:
    tail_obj = R["tail"]
    af = av.build_airframe(pf, R["coords"], cfg["t"], R["comps"], tail_obj)
    o1, o2, o3, o4 = st.columns([1.3, 1, 1, 1.2])
    scheme = o1.selectbox("Colour scheme", list(av.SCHEMES), label_visibility="collapsed")
    show_ribs = o2.toggle("Show ribs", value=True)
    xray = o3.toggle("X-ray", value=False, help="See through the fuselage and show the component masses at their x-positions.")
    rib_sp = o4.slider("Rib spacing (cm)", 3, 12, 6, 1, disabled=not show_ribs) / 100
    left, right = st.columns([2.2, 1])
    with left:
        fig = av.aircraft_figure(af, scheme, show_ribs, rib_sp, xray, R["comps"], R["x_cg"], R["x_np"], height=500)
        st.plotly_chart(fig, width="stretch", config=dict(displaylogo=False))
        st.caption("Drag to orbit, scroll to zoom. Buttons: **Fly-around** orbits the camera and spins the prop; the second row jumps to standard views. "
                   "Wing, tail span/chord, wing section, camber, taper, washout, dihedral and the CG/NP positions are from your inputs. "
                   "Fuselage shape, fin size, canopy and prop diameter are **display defaults** (not analysed).")
    with right:
        st.markdown("#### Your design")
        sm_txt = f"{R['sm']*100:.1f}% MAC"
        st.markdown(f"""
- **Span** {pf.span*100:.0f} cm, **chord** {pf.c_root*100:.0f} → {pf.c_tip*100:.0f} cm
- **Area** {pf.area*100:.1f} dm², **AR** {pf.aspect_ratio:.1f}
- **Section** {cam.label}, {cfg['t']*100:.0f}% thick
- **Washout** {cfg['washout']:.1f}°, **dihedral** {cfg['dihedral']:.1f}°
- **Tail** {'none (flying wing)' if tail_obj is None else f'{tail_obj.area*100:.1f} dm², span {af.tb*100:.0f} cm'}
- **Length** {(af.x_end-af.x_nose)*100:.0f} cm, **AUW** {R['mass']*1000:.0f} g
- **CG** {R['x_cg']*1000:.0f} mm, **NP** {R['x_np']*1000:.0f} mm
- **Static margin** {sm_txt}
""")
        mc, xc = ac.camber_descriptors(cam)
        up, lo = R["upper"], R["lower"]
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=np.r_[up[:, 0], lo[::-1, 0]], y=np.r_[up[:, 1], lo[::-1, 1]], fill="toself", mode="lines",
                                  line=dict(color=av.INK, width=1.6), fillcolor="rgba(31,95,191,0.28)", hoverinfo="skip"))
        xx = np.linspace(0, 1, 100)
        fig2.add_trace(go.Scatter(x=xx, y=cam.y(xx), mode="lines", line=dict(color=ORANGE, dash="dash", width=1.6), hoverinfo="skip"))
        fig2.update_xaxes(visible=False, range=[-0.02, 1.02]); fig2.update_yaxes(visible=False, scaleanchor="x", range=[-0.12, 0.2])
        fig2.update_layout(template=TEMPLATE, height=170, margin=dict(l=0, r=0, t=26, b=0), showlegend=False, title=dict(text="Wing section (rib shape)", font=dict(size=13)))
        st.plotly_chart(fig2, width="stretch", config=dict(displayModeBar=False))
    st.subheader("Three-view drawing")
    ft, fs_, ff = av.three_views(af, R["x_cg"], R["x_np"], scheme)
    t1, t2 = st.columns([1, 1.15])
    with t1:
        st.plotly_chart(ft, width="stretch", config=dict(displaylogo=False))
    with t2:
        st.plotly_chart(fs_, width="stretch", config=dict(displaylogo=False))
        st.plotly_chart(ff, width="stretch", config=dict(displaylogo=False))

# ----------------------------------------------------------------------------------------------
# Tab 1: results & advice
# ----------------------------------------------------------------------------------------------
if view == V_RES:
    k = st.columns(4)
    k[0].metric("Weight", f"{R['W']/ac.G*1000:.0f} g", f"{R['W']:.2f} N", delta_color="off", delta_arrow="off")
    k[1].metric("Lift = weight", f"{perf['lift']:.2f} N", f"CL {perf['cl_req']:.2f}", delta_color="off", delta_arrow="off")
    k[2].metric("Drag", f"{perf['drag']*1000:.0f} mN", f"CD {perf['cd_total']:.4f}", delta_color="off", delta_arrow="off")
    k[3].metric("Power to hold level flight", f"{perf['drag']*cfg['v']:.1f} W", "aerodynamic, before motor and prop losses", delta_color="off", delta_arrow="off")

    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.subheader("Suggestions")
        order = {"critical": 0, "warning": 1, "info": 2, "good": 3}
        for sev, title, detail in sorted(R["advice"], key=lambda a: order[a[0]]):
            with st.container(border=True):
                st.markdown(f"{ui.badge(sev)} &nbsp;<span class='adv-t'>{title}</span>", unsafe_allow_html=True)
                st.write(detail)
    with c2:
        st.subheader("Where the drag comes from")
        parts = {"Wing profile (friction + pressure)": perf["cd_profile"], "Induced (lift-related)": perf["cd_induced"],
                 "Fuselage, tail, gear": perf["cd_par"]}
        fig = go.Figure(go.Bar(x=list(parts.values()), y=list(parts.keys()), orientation="h",
                               marker_color=[BLUE, ORANGE, GREY], text=[f"{x/perf['cd_total']*100:.0f}%" for x in parts.values()],
                               textposition="outside"))
        fig.update_xaxes(title="drag coefficient CD (wing-area basis)")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_style(fig, 260, showlegend=False), width="stretch")
        a, b = st.columns(2)
        a.metric("Wing area", f"{pf.area*100:.1f} dm²")
        b.metric("Aspect ratio", f"{pf.aspect_ratio:.2f}")
        a.metric("Wing loading", f"{R['W']/pf.area:.1f} N/m²", f"{R['mass']*1000/(pf.area*100):.1f} g/dm²", delta_color="off", delta_arrow="off")
        b.metric("Mean-chord Re", f"{R['re_mac']:.2e}")
        a.metric("Span efficiency e", f"{ll['e']:.3f}")
        b.metric("Section CL at stall", f"{R['cl_stall']:.2f}")
        a.metric("Tail load for trim", f"{R['Lt']/ac.G*1000:+.0f} gf", "+ = tail lifts up", delta_color="off", delta_arrow="off")
        b.metric("Neutral point", f"{R['x_np']*1000:.0f} mm", f"CG at {R['x_cg']*1000:.0f} mm", delta_color="off", delta_arrow="off")
    with st.expander("What the numbers assume (read before trusting them)"):
        st.markdown(f"""
- **Section CL/CD/CM** come from {SEC_LABEL}, an XFOIL-derived model, **not** a wind tunnel. Raw NeuralFoil **over-predicts lift by about 0.07** in cruise against wind-tunnel data. {'Lift is currently reduced by 9% to correct this (sidebar: Model): this raises the predicted cruise angle by about 0.4-0.5°, stall speed by about 5%, and moves the neutral point slightly aft.' if lift_scale != 1.0 else 'The lift calibration is OFF, so predicted cruise angle is about 0.4-0.5° too low and stall speed about 5% too low.'} Section **drag** is under-predicted by about 4-6% (median, cruise band), so L/D and sink rate are mildly optimistic; your fuselage drag-area estimate matters as much. See the *Model & trust* view.
- **3-D wing**: Glauert lifting-line theory, straight tapered wing, small sweep. It is linear, so it is **not valid past the first section stall**.
- **Drag** = section profile drag integrated over the span + induced drag + a *parasitic area you enter*. The fuselage/tail drag is your estimate, not computed.
- **Static margin** uses the standard neutral-point formula with a Helmbold tail slope and downwash gradient 2a/(πAR). Fuselage destabilising effect is **ignored**, so real models are usually a little less stable than shown.
- Sea-level air, no propeller slipstream, no ground effect, rigid wing.
- This tool *ranks and explains* design choices. Confirm anything important with a hand-launched glide test and, if possible, measured data.
""")

# ----------------------------------------------------------------------------------------------
# Tab 2: airfoil & polars
# ----------------------------------------------------------------------------------------------
if view == V_AIR:
    c1, c2 = st.columns(2)
    with c1:
        up, lo = R["upper"], R["lower"]
        xx = np.linspace(0, 1, 200)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=np.r_[up[:, 0], lo[::-1, 0]], y=np.r_[up[:, 1], lo[::-1, 1]], fill="toself", mode="lines",
                                 line=dict(color=BLUE, width=2), fillcolor="rgba(42,111,219,0.18)", name="airfoil"))
        fig.add_trace(go.Scatter(x=xx, y=cam.y(xx), mode="lines", line=dict(color=ORANGE, dash="dash"), name="camber line"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 0], mode="lines", line=dict(color=GREY, width=1, dash="dot"), name="chord"))
        mc, xc = ac.camber_descriptors(cam)
        fig.add_annotation(x=xc, y=mc, text=f"max camber {mc*100:.1f}% at {xc*100:.0f}% c", showarrow=True, ay=-40, font=dict(color=ORANGE))
        fig.update_xaxes(title="x/c", range=[-0.03, 1.03])
        fig.update_yaxes(scaleanchor="x", scaleratio=1, title="y/c", range=[-0.14, 0.2])
        fig.update_layout(title="Section shape")
        st.plotly_chart(fig_style(fig, 360), width="stretch")
    with c2:
        sol = ac.PanelSolution(R["coords"])
        a_show = R["alpha_eff_mac"]
        cp, cl_p, cm_p = sol.surface(a_show)
        xm = sol.cp_pts[:, 0]
        upper = np.arange(sol.N) < sol.N // 2          # panels run TE -> upper surface -> LE -> lower surface
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=xm[upper], y=cp[upper], mode="lines", name="upper surface", line=dict(color=BLUE)))
        fig.add_trace(go.Scatter(x=xm[~upper], y=cp[~upper], mode="lines", name="lower surface", line=dict(color=ORANGE)))
        fig.update_yaxes(autorange="reversed", title="Cp (suction up)")
        fig.update_xaxes(title="x/c")
        fig.update_layout(title=f"Pressure distribution, inviscid panel method at α_eff = {a_show:.1f}° (CL {cl_p:.2f})")
        st.plotly_chart(fig_style(fig, 360), width="stretch")
        st.caption("The area between the curves is the lift. Peak suction near the leading edge is where a laminar bubble or stall starts "
                   "at higher α. The panel method has no viscosity, so it over-predicts lift near stall (see the CL curve).")

    wp = R["wp"]
    fig = make_subplots(rows=2, cols=2, subplot_titles=("Lift curve", "Drag vs angle of attack", "Drag polar", "Glide ratio L/D"),
                        vertical_spacing=0.16)
    fig.add_trace(go.Scatter(x=R["alphas"], y=R["cl_sec"], name=f"Section ({SEC_LABEL}, viscous)", line=dict(color=BLUE, width=3)), 1, 1)
    fig.add_trace(go.Scatter(x=R["alphas"], y=R["panel_cl"], name="Section (panel, inviscid)", line=dict(color=GREY, dash="dot")), 1, 1)
    fig.add_trace(go.Scatter(x=R["alphas"], y=2 * np.pi * np.radians(R["alphas"] - R["a0_thin"]), name="Thin-airfoil theory",
                             line=dict(color=GREY, dash="dash")), 1, 1)
    fig.add_trace(go.Scatter(x=wp["alpha"], y=wp["CL"], name="Finite wing (lifting line)", line=dict(color=ORANGE, width=3)), 1, 1)
    fig.add_trace(go.Scatter(x=R["alphas"], y=R["cd_sec"], name=f"Section CD ({SEC_LABEL})", line=dict(color=BLUE, width=3), showlegend=False), 1, 2)
    fig.add_trace(go.Scatter(x=wp["alpha"], y=wp["CDp"], name="Wing profile CD", line=dict(color=GREEN), showlegend=False), 1, 2)
    fig.add_trace(go.Scatter(x=wp["alpha"], y=wp["CDi"], name="Wing induced CD", line=dict(color=PURPLE), showlegend=False), 1, 2)
    fig.add_trace(go.Scatter(x=wp["alpha"], y=wp["CD"], name="Total CD (incl. fuselage)", line=dict(color=ORANGE, width=3), showlegend=False), 1, 2)
    fig.add_trace(go.Scatter(x=wp["CD"], y=wp["CL"], name="Wing polar", line=dict(color=ORANGE, width=3), showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=R["cd_sec"], y=R["cl_sec"], name="Section polar", line=dict(color=BLUE), showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=wp["alpha"], y=wp["ld"], line=dict(color=ORANGE, width=3), name="L/D", showlegend=False), 2, 2)
    # stall marker: first alpha where the first span station reaches its clmax
    if R["a_stall"] is not None:
        a_st = R["a_stall"]
        for (r_, c_) in ((1, 1), (1, 2), (2, 2)):
            fig.add_vline(x=a_st, line=dict(color=RED, dash="dot"), row=r_, col=c_)
        fig.add_annotation(x=a_st, y=1, xref="x", yref="paper", text="wing stall onset", showarrow=False, font=dict(color=RED), xanchor="right")
    fig.add_trace(go.Scatter(x=[perf["alpha"]], y=[perf["cl_req"]], mode="markers", marker=dict(color=RED, size=12, line=dict(color="white", width=2)),
                             name="Operating point", showlegend=True), 1, 1)
    fig.add_trace(go.Scatter(x=[perf["cd_total"]], y=[perf["cl_req"]], mode="markers", marker=dict(color=RED, size=12, line=dict(color="white", width=2)),
                             showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=[perf["alpha"]], y=[perf["ld"]], mode="markers", marker=dict(color=RED, size=12, line=dict(color="white", width=2)),
                             showlegend=False), 2, 2)
    fig.update_xaxes(title_text="α (deg)", row=1, col=1); fig.update_yaxes(title_text="CL", row=1, col=1)
    fig.update_xaxes(title_text="α (deg)", row=1, col=2); fig.update_yaxes(title_text="CD", row=1, col=2, range=[0, min(0.15, float(np.nanmax(R['cd_sec'])) * 1.05)])
    fig.update_xaxes(title_text="CD", row=2, col=1, range=[0, 0.12]); fig.update_yaxes(title_text="CL", row=2, col=1)
    fig.update_xaxes(title_text="α (deg)", row=2, col=2); fig.update_yaxes(title_text="L/D", row=2, col=2)
    st.plotly_chart(fig_style(fig, 700), width="stretch")
    st.caption(f"Section curves are at the mean-chord Reynolds number {R['re_mac']:.2e}. The finite-wing curve uses each span station's own Re, "
               "downwash (induced angle) and washout, and stops at the first section reaching its maximum CL.")

    st.subheader("Rib templates (true size)")
    rc_mm, tc_mm = pf.c_root * 1000, pf.c_tip * 1000
    coords_r = R["coords"]
    svg = av.rib_svg(coords_r, [rc_mm, tc_mm], ["root rib", "tip rib"])
    r1, r2 = st.columns([2, 1])
    with r1:
        st.markdown(f'<div class="ribbox">{svg}</div>', unsafe_allow_html=True)
    with r2:
        st.markdown("Outlines of the root and tip ribs at the **real size of your wing**. Dashed line = chord, ticks at 25 / 50 / 75 % chord. "
                    "Download the SVG, print at 100 % scale (check the 50 mm bar), and cut the ribs from the printout. "
                    "The tip rib is drawn untwisted; apply the washout when you glue the wing up. "
                    "Ribs in between are linearly scaled between root and tip.")
        st.download_button("⬇ Rib templates (SVG)", svg, file_name="rib_templates.svg", mime="image/svg+xml")
        n_ribs = st.slider("Ribs per half-wing", 4, 20, 10)
        eta_r = np.linspace(0, 1, n_ribs)
        rows_ = []
        for k_, e_ in enumerate(eta_r):
            c_ = (pf.c_root + (pf.c_tip - pf.c_root) * e_) * 1000
            for x_, y_ in coords_r:
                rows_.append((k_ + 1, round(e_ * pf.span / 2 * 1000, 1), round(x_ * c_, 2), round(y_ * c_, 2)))
        st.download_button("⬇ All ribs, coordinates (CSV, mm)", pd.DataFrame(rows_, columns=["rib", "y_mm_from_root", "x_mm", "z_mm"]).to_csv(index=False),
                           file_name="rib_coordinates.csv", mime="text/csv")

# ----------------------------------------------------------------------------------------------
# Tab 3: wing, CG & balance
# ----------------------------------------------------------------------------------------------
if view == V_WING:
    c1, c2 = st.columns([1.15, 1])
    with c1:
        yy = np.linspace(-pf.span / 2, pf.span / 2, 101)
        xle, xte = pf.x_le(yy), pf.x_le(yy) + pf.chord(yy)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=np.r_[yy, yy[::-1], yy[0]], y=-np.r_[xle, xte[::-1], xle[0]], fill="toself", mode="lines",
                                 line=dict(color=BLUE, width=2), fillcolor="rgba(42,111,219,0.15)", name="wing", hoverinfo="skip"))
        # fuselage line + tail
        x_nose = min(x for _, _, x in R["comps"]) - 0.05
        x_tail_end = max(cfg["tail_x"], max(x for _, _, x in R["comps"])) + 0.06
        fig.add_trace(go.Scatter(x=[0, 0], y=[-x_nose, -x_tail_end], mode="lines", line=dict(color=GREY, width=8), name="fuselage", hoverinfo="skip", opacity=0.35))
        if R["tail"] is not None:
            tb = np.sqrt(R["tail"].area * R["tail"].aspect_ratio); tc = R["tail"].area / tb
            tx0 = cfg["tail_x"] - 0.25 * tc
            fig.add_trace(go.Scatter(x=[-tb / 2, tb / 2, tb / 2, -tb / 2, -tb / 2], y=[-tx0, -tx0, -(tx0 + tc), -(tx0 + tc), -tx0], mode="lines",
                                     fill="toself", line=dict(color=GREEN), fillcolor="rgba(47,158,107,0.2)", name="h. tail", hoverinfo="skip"))
        # MAC
        ymac = pf.y_mac
        fig.add_trace(go.Scatter(x=[ymac, ymac], y=[-pf.x_le_mac, -(pf.x_le_mac + pf.mac)], mode="lines", line=dict(color=ORANGE, width=4), name=f"MAC = {pf.mac*100:.1f} cm"))
        # components
        cx = [0.0] * len(R["comps"]); cy = [-c_[2] for c_ in R["comps"]]
        fig.add_trace(go.Scatter(x=cx, y=cy, mode="markers", name="components", text=[f"{n}: {m_*1000:.0f} g @ {x_*1000:.0f} mm" for n, m_, x_ in R["comps"]],
                                 hoverinfo="text", marker=dict(size=[max(7, 40 * np.sqrt(m_ / R['mass'])) for _, m_, _ in R["comps"]], color=GREY, opacity=0.55, line=dict(color="white", width=1))))
        fig.add_trace(go.Scatter(x=[0], y=[-R["x_cg"]], mode="markers+text", text=["CG"], textposition="middle right", name="CG",
                                 marker=dict(symbol="x", size=16, color=RED, line=dict(width=3)), textfont=dict(color=RED)))
        fig.add_trace(go.Scatter(x=[0], y=[-R["x_np"]], mode="markers+text", text=["NP"], textposition="middle left", name="neutral point",
                                 marker=dict(symbol="diamond", size=12, color=GREEN), textfont=dict(color=GREEN)))
        fig.add_trace(go.Scatter(x=[ymac], y=[-pf.x_ac], mode="markers", name="wing aerodynamic centre", marker=dict(symbol="circle-open", size=12, color=ORANGE, line=dict(width=3))))
        fig.update_yaxes(scaleanchor="x", scaleratio=1, title="← nose        aft (m from root LE) →", tickvals=None, autorange=True)
        fig.update_yaxes(tickmode="array", tickvals=-np.arange(-0.4, 1.3, 0.2), ticktext=[f"{x:.1f}" for x in np.arange(-0.4, 1.3, 0.2)])
        fig.update_xaxes(title="span (m)")
        fig.update_layout(title="Top view: planform, MAC, centre of gravity and neutral point")
        st.plotly_chart(fig_style(fig, 560), width="stretch")
    with c2:
        st.subheader("Centre of gravity")
        tbl = pd.DataFrame([{"component": n, "mass (g)": round(m_ * 1000, 1), "x (mm)": round(x_ * 1000, 1), "moment (g·mm)": round(m_ * x_ * 1e6, 0)}
                            for n, m_, x_ in R["comps"]])
        st.dataframe(tbl, hide_index=True, width="stretch")
        a, b = st.columns(2)
        a.metric("CG from root LE", f"{R['x_cg']*1000:.0f} mm", f"{(R['x_cg']-pf.x_le_mac)/pf.mac*100:.0f}% MAC", delta_color="off", delta_arrow="off")
        b.metric("Neutral point", f"{R['x_np']*1000:.0f} mm", f"{(R['x_np']-pf.x_le_mac)/pf.mac*100:.0f}% MAC", delta_color="off", delta_arrow="off")
        a.metric("Static margin", f"{R['sm']*100:.1f}% MAC")
        b.metric("Wing CM about c/4", f"{R['cm_ac']:.3f}")
        if np.isfinite(R["ballast"]):
            if abs(R["ballast"]) < 0.002:
                st.success(f"CG is already at the {cfg['target_sm']*100:.0f}% target margin.")
            elif R["ballast"] > 0:
                st.info(f"To reach {cfg['target_sm']*100:.0f}% static margin add **{R['ballast']*1000:.0f} g** at x = {R['x_ball']*1000:.0f} mm (nose).")
            else:
                st.info(f"To reach {cfg['target_sm']*100:.0f}% static margin **remove {abs(R['ballast'])*1000:.0f} g** from x = {R['x_ball']*1000:.0f} mm, or move mass aft.")
        st.caption("x measured aft from the root leading edge. The recommended CG window for a first build is 8-20% MAC ahead of the neutral point.")

    c3, c4 = st.columns(2)
    with c3:
        eta = np.abs(ll["y"]) / (pf.span / 2)
        o = np.argsort(eta)
        gam = ll["cl_local"] * ll["c"]
        ell = np.sqrt(np.clip(1 - eta**2, 0, None))
        ell = ell * np.trapezoid(gam[o], eta[o]) / np.trapezoid(ell[o], eta[o])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=eta[o], y=gam[o], mode="lines+markers", name="this wing", line=dict(color=ORANGE, width=3)))
        fig.add_trace(go.Scatter(x=eta[o], y=ell[o], mode="lines", name="ideal elliptical", line=dict(color=GREY, dash="dash")))
        fig.update_xaxes(title="spanwise position 0 = root, 1 = tip")
        fig.update_yaxes(title="local lift  (cl × chord, m)")
        fig.update_layout(title=f"Span loading (e = {ll['e']:.3f}, induced drag CDi = {perf['cd_induced']:.4f})")
        st.plotly_chart(fig_style(fig, 360), width="stretch")
    with c4:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=eta[o], y=perf["cl_local"][o], mode="lines+markers", name="local cl (cruise)", line=dict(color=ORANGE, width=3)))
        fig.add_trace(go.Scatter(x=eta[o], y=perf["clmax_local"][o], mode="lines", name="local clmax (section model)", line=dict(color=RED, dash="dash")))
        fig.update_xaxes(title="spanwise position 0 = root, 1 = tip")
        fig.update_yaxes(title="section lift coefficient")
        tip = "TIP-STALL RISK" if (perf["first_stall_y"] / (pf.span / 2) > 0.7 and perf["ratio_max"] > 0.6) else "stall margin"
        fig.update_layout(title=f"{tip}: closest station is at {perf['ratio_max']*100:.0f}% of clmax")
        st.plotly_chart(fig_style(fig, 360), width="stretch")

    # CG sensitivity
    xs = np.linspace(pf.x_le_mac - 0.1 * pf.mac, R["x_np"] + 0.12 * pf.mac, 120)
    sm_curve = (R["x_np"] - xs) / pf.mac * 100
    Lt_curve = np.array([ac.tail_load(pf, perf, R["cm_ac"], x, R["tail"]) / ac.G * 1000 for x in xs]) if R["tail"] is not None else np.zeros_like(xs)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_vrect(x0=(R["x_np"] - 0.20 * pf.mac) * 1000, x1=(R["x_np"] - 0.08 * pf.mac) * 1000, fillcolor=GREEN, opacity=0.12, line_width=0,
                  annotation_text="8-20% margin window", annotation_position="top left")
    fig.add_trace(go.Scatter(x=xs * 1000, y=sm_curve, name="static margin (% MAC)", line=dict(color=BLUE, width=3)), secondary_y=False)
    fig.add_trace(go.Scatter(x=xs * 1000, y=Lt_curve, name="tail load for trim (gf)", line=dict(color=ORANGE, width=2, dash="dash")), secondary_y=True)
    fig.add_vline(x=R["x_cg"] * 1000, line=dict(color=RED, width=2), annotation_text="your CG", annotation_position="bottom right")
    fig.add_hline(y=0, line=dict(color=GREY, width=1), secondary_y=False)
    fig.update_xaxes(title="CG position, mm aft of root LE")
    fig.update_yaxes(title_text="static margin (% MAC)", secondary_y=False)
    fig.update_yaxes(title_text="tail load (gf, + up)", secondary_y=True)
    fig.update_layout(title="What moving the CG does")
    st.plotly_chart(fig_style(fig, 380), width="stretch")

# ----------------------------------------------------------------------------------------------
# Tab 4: 3-D animation
# ----------------------------------------------------------------------------------------------
def rot_to_wind(x, z, alpha_deg):
    a = np.radians(alpha_deg)
    return x * np.cos(a) + z * np.sin(a), -x * np.sin(a) + z * np.cos(a)


def wing_mesh(pf, coords, alpha_deg, ns=29, x0=0.0):
    """Vertex arrays for the wing surface in the wind frame (flow along +x, z up)."""
    ys = np.linspace(-pf.span / 2, pf.span / 2, ns)
    X = pf.x_le(ys)[:, None] + pf.chord(ys)[:, None] * coords[None, :, 0]
    Z = pf.z_dihedral(ys)[:, None] + pf.chord(ys)[:, None] * coords[None, :, 1]
    tw = np.radians(pf.twist(ys))[:, None]              # washout: nose-down twist at the tip, about the local quarter chord
    xq = pf.x_le(ys)[:, None] + 0.25 * pf.chord(ys)[:, None]
    dx, dz = X - xq, Z - pf.z_dihedral(ys)[:, None]
    X = xq + dx * np.cos(tw) + dz * np.sin(tw)
    Z = pf.z_dihedral(ys)[:, None] + (-dx * np.sin(tw) + dz * np.cos(tw))
    Xr, Zr = rot_to_wind(X - x0, Z, alpha_deg)
    Y = np.repeat(ys[:, None], coords.shape[0], axis=1)
    return Xr, Y, Zr


def mesh_faces(ns, nc):
    i, j, k = [], [], []
    for a in range(ns - 1):
        for b in range(nc - 1):
            v0, v1, v2, v3 = a * nc + b, a * nc + b + 1, (a + 1) * nc + b, (a + 1) * nc + b + 1
            i += [v0, v1]; j += [v1, v3]; k += [v2, v2]
    return i, j, k


@st.cache_data(show_spinner="Tracing airflow ...")
def flow_data(c: dict, alpha_deg: float, n_st=9, n_seed=11, frames=56):
    cam_ = build_camber(c)
    coords, _, _ = ac.airfoil_coordinates(cam_, c["t"], n=70)
    sol = ac.PanelSolution(coords)
    seeds = np.concatenate([np.linspace(-0.40, -0.05, 4), np.linspace(0.04, 0.45, n_seed - 4)])
    seeds = seeds + float(cam_.y(0.0)) * 0
    steps = 170
    paths = ac.streamlines(sol, alpha_deg, seeds, x0=-0.8, steps=steps, dt=0.012)
    cp, cl_, _ = sol.surface(alpha_deg)
    # speed along each path (finite difference)
    dp = np.diff(paths, axis=1, append=paths[:, -1:, :])
    speed = np.hypot(dp[..., 0], dp[..., 1]) / 0.012
    return dict(coords=coords, paths=paths, speed=speed, cp=cp, cl=cl_, steps=steps, frames=frames)


if view == V_ANIM:
    st.subheader("3-D wing animation")
    mode3d = st.radio("Animation", ["Airflow over the wing (cruise)", "Angle-of-attack sweep to stall"], horizontal=True)
    alpha_c = float(perf["alpha"])
    fd = flow_data(cfg, alpha_c)
    coords = fd["coords"]
    ns, nc = 29, coords.shape[0]
    x_ref = pf.x_ac                                              # rotate about the aerodynamic centre
    fi, fj, fk = mesh_faces(ns, nc)

    def cp_intensity(cp):
        cpv = np.r_[cp, cp[-1]]                                  # one value per coordinate point
        return np.tile(cpv, ns)

    dx_, dy_, dz_ = max(pf.c_root * 2.4, 0.3), pf.span * 1.05, max(pf.c_root * 1.8, 0.2)
    k_ = 2.0 / dy_
    scene = dict(aspectmode="manual", aspectratio=dict(x=dx_ * k_, y=dy_ * k_, z=dz_ * k_),
                 xaxis=dict(title="x (aft) m", showgrid=False), yaxis=dict(title="span y (m)", showgrid=False),
                 zaxis=dict(title="z (up) m", showgrid=False, range=[-dz_ / 2, dz_ / 2]),
                 camera=dict(eye=dict(x=0.9, y=-1.15, z=0.55)))
    mesh_kwargs = dict(colorscale="RdBu", reversescale=False, cmin=-2.5, cmax=1.0, opacity=1.0, flatshading=False,
                       colorbar=dict(title="Cp", len=0.5, thickness=12, x=1.0), lighting=dict(ambient=0.7, diffuse=0.6, specular=0.1))

    if mode3d.startswith("Airflow"):
        X, Y, Z = wing_mesh(pf, coords, alpha_c, ns, x0=x_ref)
        # particle positions per frame
        stations = np.linspace(-0.92, 0.92, 9) * pf.span / 2
        paths, speed, steps, frames = fd["paths"], fd["speed"], fd["steps"], fd["frames"]
        phases = [0, 57, 113]
        stride = 3
        base = []   # for each (station, seed): arrays (steps,3)
        spd = []
        for ys_ in stations:
            c_ = float(pf.chord(ys_)); xl = float(pf.x_le(ys_)); zd = float(pf.z_dihedral(ys_))
            px = xl + c_ * paths[..., 0]
            pz = zd + c_ * paths[..., 1]
            pxr, pzr = rot_to_wind(px - x_ref, pz, alpha_c)
            pxr = pxr.copy(); pzr = pzr.copy()
            # un-rotate flow: the 2-D solution is in the body frame; after rotating by -alpha the free stream points along +x
            for s_i in range(paths.shape[0]):
                base.append(np.stack([pxr[s_i], np.full(steps, ys_), pzr[s_i]], axis=1))
                spd.append(speed[s_i])
        base = np.array(base)            # (n_lines, steps, 3)
        spd = np.array(spd)

        jitter = np.random.default_rng(7).integers(0, steps, size=len(base))      # de-synchronise the streamlines
        rows_ = np.arange(len(base))

        def particles(f):
            pts, cols = [], []
            for ph in phases:
                idx = (ph + jitter + f * stride) % steps
                pts.append(base[rows_, idx, :]); cols.append(spd[rows_, idx])
            P = np.concatenate(pts); Cc = np.concatenate(cols)
            return P, Cc

        P0, C0 = particles(0)
        # force arrows at the CG (wind frame): lift up, drag aft, weight down
        scale = 0.9 * pf.c_root / max(perf["lift"], 1e-6)
        xcg_w, zcg_w = rot_to_wind(R["x_cg"] - x_ref, 0.0, alpha_c)
        arrows = []
        for name, vec, col in (("Lift", (0, 0, perf["lift"]), GREEN), ("Weight", (0, 0, -R["W"]), RED), ("Drag", (perf["drag"] * 6, 0, 0), ORANGE)):
            arrows.append(go.Scatter3d(x=[xcg_w, xcg_w + vec[0] * scale], y=[0, vec[1] * scale], z=[zcg_w, zcg_w + vec[2] * scale], mode="lines+text",
                                       line=dict(color=col, width=8), text=["", name], textposition="top center", name=name))
        fig = go.Figure(data=[
            go.Mesh3d(x=X.ravel(), y=Y.ravel(), z=Z.ravel(), i=fi, j=fj, k=fk, intensity=cp_intensity(fd["cp"]), name="wing", showscale=True, **mesh_kwargs),
            go.Scatter3d(x=P0[:, 0], y=P0[:, 1], z=P0[:, 2], mode="markers", name="air particles",
                         marker=dict(size=2.6, color=C0, colorscale="Viridis", cmin=0.6, cmax=1.5, opacity=0.9,
                                     colorbar=dict(title="speed / V∞", len=0.5, thickness=12, x=1.14))),
            *arrows])
        fig.frames = [go.Frame(data=[go.Scatter3d(x=particles(f)[0][:, 0], y=particles(f)[0][:, 1], z=particles(f)[0][:, 2], mode="markers",
                                                  marker=dict(size=2.6, color=particles(f)[1], colorscale="Viridis", cmin=0.6, cmax=1.5, opacity=0.9))],
                               traces=[1], name=str(f)) for f in range(frames)]
        fig.update_layout(updatemenus=[dict(type="buttons", showactive=False, x=0.02, y=0.02, buttons=[
            dict(label="▶ Play", method="animate", args=[None, dict(frame=dict(duration=45, redraw=True), fromcurrent=True, transition=dict(duration=0), mode="immediate")]),
            dict(label="⏸ Pause", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))])])])
        fig.update_layout(scene=scene, title=f"Flow at α = {alpha_c:.1f}°, V = {cfg['v']:.1f} m/s  (wing colour = pressure coefficient)")
        st.plotly_chart(fig_style(fig, 650), width="stretch")
        st.caption("Particles follow a 2-D potential-flow (panel method) solution at the geometric angle of attack, scaled to the local chord at each of "
                   "nine span stations (strip theory). They show the speed-up over the upper surface (yellow = fast) and the upwash/downwash pattern. "
                   "They do not show tip vortices, separation or the propeller wash. The finite wing's real effective α is lower "
                   f"(≈ {R['alpha_eff_mac']:.1f}° at the MAC) because of downwash. Green = lift, red = weight, orange = drag (drag arrow exaggerated 6×).")
    else:
        # sweep: alpha from -4 up to the stall onset and back
        a_max = R["a_stall"] if R["a_stall"] is not None else float(R["wp"]["alpha"][-1])
        up_ = np.linspace(-4, a_max, 22)
        seq = np.r_[up_, up_[::-1][1:]]
        sol_ = ac.PanelSolution(coords)

        def frame_state(a):
            X, Y, Z = wing_mesh(pf, coords, a, ns, x0=x_ref)
            cp_, _, _ = sol_.surface(a - (a - 0) * 0 + 0)
            ll_ = ac.lifting_line(pf, SEC, cam, cfg["t"], cfg["v"], alpha_root_deg=a)
            return X, Y, Z, cp_, ll_["CL"]

        st0 = frame_state(float(seq[0]))
        sc = 0.9 * pf.c_root
        def lift_line(a, CL):
            x0_, z0_ = rot_to_wind(R["x_cg"] - x_ref, 0.0, a)
            return go.Scatter3d(x=[x0_, x0_], y=[0, 0], z=[z0_, z0_ + sc * max(CL, 0) / 1.4], mode="lines", line=dict(color=GREEN, width=9), name="lift (∝ CL)")
        fig = go.Figure(data=[go.Mesh3d(x=st0[0].ravel(), y=st0[1].ravel(), z=st0[2].ravel(), i=fi, j=fj, k=fk, intensity=cp_intensity(st0[3]),
                                        showscale=True, name="wing", **mesh_kwargs),
                              lift_line(seq[0], st0[4]),
                              go.Scatter3d(x=[-0.45, 0.0], y=[0, 0], z=[0, 0], mode="lines+text", line=dict(color=BLUE, width=5, dash="dash"),
                                           text=["free stream →", ""], textposition="top center", name="free stream")])
        frames = []
        for n_, a in enumerate(seq):
            X, Y, Z, cp_, CL_ = frame_state(float(a))
            frames.append(go.Frame(data=[go.Mesh3d(x=X.ravel(), y=Y.ravel(), z=Z.ravel(), intensity=cp_intensity(cp_)), lift_line(a, CL_)],
                                   traces=[0, 1], name=str(n_),
                                   layout=go.Layout(title=f"α = {a:+.1f}°   wing CL = {CL_:.2f}   ({'approaching stall' if a > a_max - 1.5 else 'attached flow'})")))
        fig.frames = frames
        fig.update_layout(updatemenus=[dict(type="buttons", showactive=False, x=0.02, y=0.02, buttons=[
            dict(label="▶ Play", method="animate", args=[None, dict(frame=dict(duration=140, redraw=True), fromcurrent=True, transition=dict(duration=0), mode="immediate")]),
            dict(label="⏸ Pause", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))])])],
            sliders=[dict(active=0, x=0.15, len=0.8, currentvalue=dict(prefix="frame "), steps=[
                dict(method="animate", label=f"{a:+.0f}°", args=[[str(n_)], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))])
                for n_, a in enumerate(seq)])])
        fig.update_layout(scene=scene, title=f"α = {seq[0]:+.1f}°   wing CL = {st0[4]:.2f}")
        fig.update_layout(scene_camera=dict(eye=dict(x=0.45, y=-2.0, z=0.35), projection=dict(type="orthographic")))
        st.plotly_chart(fig_style(fig, 680), width="stretch")
        st.caption(f"The wing pitches up through the angle of attack range of the *attached-flow* model (-4° to {a_max:.1f}°, where the first span station reaches its maximum CL). "
                   "Colour = 2-D panel-method Cp at the geometric α (suction in blue). Green line = lift, proportional to the finite-wing CL from lifting line. "
                   "Beyond the stall onset the linear model is not valid, so the sweep stops there.")

# ----------------------------------------------------------------------------------------------
# Tab 5: ML model & trust
# ----------------------------------------------------------------------------------------------
if view == V_ML:
    st.subheader("Which section model is in use, and how far to trust it")
    if USING_NF:
        st.markdown(f"""
**In use: {SEC_LABEL}**, called directly on the airfoil built from your camber line (NACA-4 thickness distribution, your max thickness).
NeuralFoil is a neural network trained on XFOIL results by its author; it is a *model*, not a wind tunnel.
The gradient-boosting surrogate from earlier versions of this project is kept below as a comparison, and is used automatically if `neuralfoil` is not installed.
""")
    else:
        st.warning("NeuralFoil is not installed, so the app is using the gradient-boosting surrogate. `pip install neuralfoil` is recommended: "
                   "against wind-tunnel data it ranked airfoils clearly better (see the table below).")
    st.markdown("**Checked against real wind-tunnel data.** UIUC Low-Speed Airfoil Tests, Vols 1-3 (8,155 points, 73 airfoils) and, as an independent second tunnel, "
                "Princeton 1987-88 (3,630 points, 51 airfoils). Cruise band: CL 0.2-0.9, Re ≥ 1e5. Full detail in `validation_uiuc.ipynb` and `study_calibration.py`.")
    val = pd.DataFrame({
        "Check": ["Lift CL, median abs error (limit 0.08)", "Drag CD, median relative error (limit 25%)", "Moment CM, median abs error (limit 0.02)",
                  "Zero-lift angle, mean abs error", "Ranking airfoils by best L/D (Spearman, 1 = perfect)"],
        "UIUC: NeuralFoil": ["0.081", "9.8%", "0.012", "0.57°", "0.83"],
        "UIUC: trees": ["0.099", "8.3%", "0.012", "0.64°", "0.63"],
        "Princeton: NeuralFoil": ["0.087", "7.6%", "no data", "0.79°", "0.90"],
        "Princeton: trees": ["0.078", "8.3%", "no data", "0.76°", "0.73"],
    })
    st.dataframe(val, hide_index=True, width="stretch")
    st.markdown(f"""
**Lift calibration ({'ON' if lift_scale != 1.0 else 'OFF'}).** Raw NeuralFoil over-predicts section lift in cruise. One number (CL × {ac.CALIBRATED_LIFT_SCALE}) was fitted on the UIUC data,
chosen over an angle-of-attack offset by leave-airfoil-out cross-validation, **frozen**, and then tested once on the Princeton data: median cruise lift error fell from **0.087 to 0.049** (-44%).
Caveats: the same airfoil shapes appear in both data sets, so this tests a different *tunnel and era*, not different *airfoils*; at Re below 1e5 the correction slightly over-corrects
(bias -0.05); and maximum lift is also 9% lower, so predicted stall speed rises. The evidence on maximum lift is mixed (UIUC: too low by 0.08 after correction; Princeton: improved).

**What this means for you**
- **Trends and rankings are usable, absolute numbers are not exact.** Comparing two designs is far safer than quoting one number.
- **Lift** affects cruise angle, stall speed and static margin: with calibration on, expect section lift within about 0.05 (median) in cruise; with it off, about 0.07 too much. It changes glide ratio very little (in tests, between -1% and +4%).
- **Drag** drives L/D and sink rate: section drag is within about 8-10% (median) but **under-predicted by about 4-6%**, so L/D and sink rate are mildly optimistic. Fuselage and tail drag are your own estimate.
- **Zero-lift angle:** on UIUC data the models beat plain thin-airfoil theory (0.6° against 1.2° mean error); on Princeton data they do **not** (0.8° against 0.6°). Treat the camber-to-lift link as approximate.
- **The airfoil search is a suggestion, not a verdict.** NeuralFoil ranks best L/D at 0.83-0.90 (Spearman), which still leaves room for a wrong pick between close candidates.
- This checks the **section** only. The wing, centre of gravity and whole-aircraft performance have not been compared with a flight: do a glide test.
- Tunnel corrections and the moment reference point of the source data were not confirmed, and the airfoils are not fully independent designs.
""")
    if SURR is None:
        st.info("The gradient-boosting surrogate is not trained in this folder (`python train_model.py`), so its report is not shown.")
        render_footer()
        st.stop()
    st.divider()
    rep = SURR.meta["report"]
    st.subheader("The gradient-boosting surrogate (kept for comparison / fallback): how it was built and checked")
    st.caption("This section describes the surrogate's own test, on airfoils generated by the same random generator it was trained on, with NeuralFoil as the answer key. "
               "That is a self-consistency test, not a test against reality.")
    st.markdown(f"""
**Task.** Predict section **CL, CD, CM** from the camber shape (height sampled at 6 chord positions), thickness, angle of attack and Reynolds number.
**Data.** {rep['n_rows']:,} labelled rows from thousands of random airfoils (NACA-4 family and free-form incl. reflex camber), labelled by *{rep['teacher']}*.
**Model.** One gradient-boosting regressor per target ({', '.join(f'{k}: {v} trees' for k, v in rep['trees'].items())}); CD is modelled in log10 because it spans a decade.
**Leakage control.** Train / validation / test are split **by airfoil**, not by row; the script asserts that no airfoil appears in two sets. Tree count is chosen on validation airfoils only. All numbers below are on the **test airfoils the model never saw**.
""")
    cols = st.columns(3)
    for col, key, base_key, base_name, unit in ((cols[0], "CL", "thin_airfoil_baseline", "thin-airfoil theory", ""),
                                                (cols[1], "CD", "flat_plate_baseline", "flat-plate formula", ""),
                                                (cols[2], "CM", "mean_baseline", "constant (mean)", "")):
        r = rep[key]
        col.markdown(f"**{key}**")
        col.dataframe(pd.DataFrame({"ML surrogate": r["ml"], base_name: r[base_key]}).T.round(4), width="stretch")
    st.caption(f"Median relative CD error of the ML model: {rep['CD']['ml_median_rel_err_pct']:.1f}%. "
               "The baselines are what you would get by hand from textbook theory; the ML model has to beat them to justify itself, and on these test airfoils it does by a wide margin.")

    pr = np.load(os.path.join(ac.os.path.dirname(ac.MODEL_PATH), "test_preds.npz"))
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=pr["cl_true"], y=pr["cl_pred"], mode="markers", marker=dict(size=3, color=BLUE, opacity=0.35), name="test rows"))
        lim = [-1, 2.1]
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color=GREY, dash="dash"), name="perfect"))
        fig.update_xaxes(title="CL from teacher"); fig.update_yaxes(title="CL predicted", scaleanchor="x")
        fig.update_layout(title="CL on unseen airfoils")
        st.plotly_chart(fig_style(fig, 380), width="stretch")
    with c2:
        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=pr["cd_true"], y=pr["cd_pred"], mode="markers", marker=dict(size=3, color=ORANGE, opacity=0.35), name="test rows"))
        fig.add_trace(go.Scatter(x=[0.004, 0.4], y=[0.004, 0.4], mode="lines", line=dict(color=GREY, dash="dash"), name="perfect"))
        fig.update_xaxes(title="CD from teacher", type="log"); fig.update_yaxes(title="CD predicted", type="log")
        fig.update_layout(title="CD on unseen airfoils (log axes)")
        st.plotly_chart(fig_style(fig, 380), width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        ea = pd.DataFrame(rep["error_by_alpha"])
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        lab = [f"{a:.0f} to {b:.0f}°" for a, b in zip(ea.alpha_lo, ea.alpha_hi)]
        fig.add_trace(go.Bar(x=lab, y=ea.cl_mae, name="CL mean abs. error", marker_color=BLUE), secondary_y=False)
        fig.add_trace(go.Scatter(x=lab, y=ea.cd_median_rel_pct, name="CD median rel. error %", line=dict(color=ORANGE, width=3)), secondary_y=True)
        fig.update_layout(title="Failure analysis: where is the model worst? (by angle of attack)")
        fig.update_yaxes(title_text="CL MAE", secondary_y=False); fig.update_yaxes(title_text="CD error %", secondary_y=True)
        st.plotly_chart(fig_style(fig, 360), width="stretch")
    with c4:
        er = pd.DataFrame(rep["error_by_re"])
        lab = [f"{a:.0e}-{b:.0e}" for a, b in zip(er.re_lo, er.re_hi)]
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=lab, y=er.cl_mae, name="CL mean abs. error", marker_color=BLUE), secondary_y=False)
        fig.add_trace(go.Scatter(x=lab, y=er.cd_median_rel_pct, name="CD median rel. error %", line=dict(color=ORANGE, width=3)), secondary_y=True)
        fig.update_layout(title="Failure analysis by Reynolds number")
        fig.update_yaxes(title_text="CL MAE", secondary_y=False); fig.update_yaxes(title_text="CD error %", secondary_y=True)
        st.plotly_chart(fig_style(fig, 360), width="stretch")

    imp = pd.DataFrame({"CL": rep["importance_CL"], "log CD": rep["importance_logCD"]}).clip(lower=0)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=imp.index, x=imp["CL"], orientation="h", name="CL", marker_color=BLUE))
    fig.add_trace(go.Bar(y=imp.index, x=imp["log CD"], orientation="h", name="log CD", marker_color=ORANGE))
    fig.update_layout(title="What the model relies on (permutation importance, drop in R²)", barmode="group")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig_style(fig, 420), width="stretch")
    st.markdown("""
**Known limits (be honest about these in your report)**
- The labels are XFOIL-like predictions, **not wind-tunnel data**. Below Re ≈ 1×10⁵ real laminar separation bubbles are hard to predict even for XFOIL.
- **Survivorship caveat:** about 29% of generated rows were dropped because the teacher reported low confidence (analysis_confidence < 0.7). A fresh check (see model_report.ipynb) found most were dropped at high angles of attack (about half of the 14-19° rows) and at Re of roughly 0.8-1.5×10⁵, so the flat error-vs-alpha chart above is measured only on cases the teacher was sure about. Treat high-angle (near-stall) results as unvalidated.
- The model has only seen smooth camber lines up to 9% and thickness 4-18%. The app warns when you leave that range.
- It does not know about surface roughness, balsa sheeting steps, flaps, or turbulators.

**How you could extend / validate it (good project steps):** (1) fly a controlled glide test and compare measured sink rate and glide angle with the L/D predicted here;
(2) compare a few sections with published low-Re wind-tunnel polars (e.g. UIUC Low-Speed Airfoil Tests); (3) retrain the surrogate with richer shape features (thickness position, leading-edge radius) and compare it with NeuralFoil;
(4) add prediction intervals with an ensemble.
""")

render_footer()
