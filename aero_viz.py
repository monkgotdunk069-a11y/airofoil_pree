"""
Visual model of the whole aircraft (wing + fuselage + tail + prop) for the Streamlit app.

Everything here is *display geometry* derived from the numbers the analysis already uses (wing planform and
section, tail area and position, component positions). Fuselage shape, fin size and prop diameter are
sensible defaults, not outputs of the aerodynamic model -- the app says so.

Body frame: x aft from the root leading edge, y span (right wing +y), z up. Units: metres.
"""
from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go

import aero_core as ac

SCHEMES = {
    "NCC blue & white": dict(base="#f3f6fb", accent="#1f5fbf", dark="#14315f"),
    "Trainer yellow":   dict(base="#f4c430", accent="#c8372d", dark="#5a1a14"),
    "Red & white":      dict(base="#f6f2ee", accent="#c8372d", dark="#5a1a14"),
    "Stealth grey":     dict(base="#8b93a1", accent="#2b303a", dark="#14171c"),
}
INK = "#16233a"
ZOOM = 1.65            # camera distance factor: smaller = closer


# ------------------------------------------------------------------------------------------------
# Geometry
# ------------------------------------------------------------------------------------------------
@dataclass
class Airframe:
    pf: ac.Planform
    coords: np.ndarray          # wing section, closed loop, unit chord
    t: float
    zc: float                   # fuselage axis height
    fx: np.ndarray              # fuselage stations
    fw: np.ndarray              # width at each station
    fh: np.ndarray              # height at each station
    x_nose: float
    x_end: float
    tail: object                # ac.Tail or None
    tb: float = 0.0             # h-tail span
    tc: float = 0.0             # h-tail chord
    tx_le: float = 0.0
    fin_h: float = 0.0
    fin_cr: float = 0.0
    fin_ct: float = 0.0
    fin_sweep: float = 25.0
    fin_x_le: float = 0.0
    prop_r: float = 0.1
    prop_x: float = 0.0
    sym: np.ndarray = None      # symmetric section used for tail and fin


def _smooth(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def build_airframe(pf, coords, t, comps, tail):
    """Derive a plausible fuselage, fin and prop from the design inputs."""
    xs = [x for _, _, x in comps]
    x_nose = min(xs) - 0.045
    if tail is not None:
        tb = float(np.sqrt(tail.area * tail.aspect_ratio))
        tc = tail.area / tb
        tx_le = tail.x_ac - 0.25 * tc
        x_end = max(tx_le + tc, max(xs)) + 0.015
    else:
        tb = tc = tx_le = 0.0
        x_end = max(xs + [pf.c_root]) + 0.06
    L = x_end - x_nose
    d = float(np.clip(0.30 * pf.c_root, 0.045, 0.11))
    fx = np.linspace(x_nose, x_end, 70)
    s = (fx - x_nose) / L
    s1 = 0.13
    nose = np.where(s < s1, 0.16 + 0.84 * np.sqrt(np.clip(1 - ((s1 - s) / s1) ** 2, 0, 1)), 1.0)
    s_t = float(np.clip((pf.c_root + 0.04 - x_nose) / L, 0.40, 0.80))
    taper = 1 - 0.80 * _smooth((s - s_t) / (1 - s_t))
    r = nose * taper
    fw, fh = d * r, 1.18 * d * r

    sym = ac.airfoil_coordinates(ac.naca_camber(0.0, 0.4), 0.09, n=34)[0]
    af = Airframe(pf=pf, coords=coords, t=t, zc=0.0, fx=fx, fw=fw, fh=fh, x_nose=x_nose, x_end=x_end, tail=tail,
                  tb=tb, tc=tc, tx_le=tx_le, sym=sym)
    if tail is not None:
        lt = max(tail.x_ac - pf.x_ac, 0.1)
        sv = float(np.clip(0.04 * pf.area * pf.span / lt, 0.35 * tail.area, 0.9 * tail.area))
        h = float(np.sqrt(sv * 1.5))
        cr = sv / (0.775 * h)
        af.fin_h, af.fin_cr, af.fin_ct = h, cr, 0.55 * cr
        af.fin_x_le = tx_le + tc - cr                         # fin root trailing edge flush with the tail's
    af.prop_r = float(np.clip(0.11 * pf.span, 0.06, 0.20))
    af.prop_x = x_nose - 0.012
    return af


def _faces(ns, nc):
    a = np.arange(ns - 1)[:, None]
    b = np.arange(nc - 1)[None, :]
    v0 = (a * nc + b).ravel()
    v1, v2 = v0 + 1, v0 + nc
    v3 = v2 + 1
    return np.r_[v0, v1], np.r_[v1, v3], np.r_[v2, v2]


def loft(coords, s, chord, xle, twist_deg=None):
    """Stack scaled copies of an airfoil along a station coordinate s.
    Returns X (chordwise), S (station), N (normal-to-chord) arrays shaped (stations, points)."""
    X = xle[:, None] + chord[:, None] * coords[None, :, 0]
    N = chord[:, None] * coords[None, :, 1]
    if twist_deg is not None:
        tw = np.radians(twist_deg)[:, None]
        xq = xle[:, None] + 0.25 * chord[:, None]
        dx, dn = X - xq, N
        X = xq + dx * np.cos(tw) + dn * np.sin(tw)
        N = -dx * np.sin(tw) + dn * np.cos(tw)
    return X, np.repeat(s[:, None], coords.shape[0], axis=1), N


def _lit(**kw):
    return dict(lighting=dict(ambient=0.55, diffuse=0.85, specular=0.35, roughness=0.4, fresnel=0.25),
                lightposition=dict(x=-3000, y=-6000, z=8000), flatshading=False, **kw)


def _scale(base, accent):
    return [[0, base], [0.499, base], [0.501, accent], [1, accent]]


def wing_surface(af, ns=61):
    pf = af.pf
    ys = np.linspace(-pf.span / 2, pf.span / 2, ns)
    X, S, N = loft(af.coords, ys, pf.chord(ys), pf.x_le(ys), pf.twist(ys))
    Z = N + pf.z_dihedral(ys)[:, None] + af.zc
    tip = (np.abs(S) > 0.86 * pf.span / 2).astype(float)
    return X, S, Z, tip


def tail_surface(af, ns=13):
    ys = np.linspace(-af.tb / 2, af.tb / 2, ns)
    c = np.full(ns, af.tc)
    X, S, N = loft(af.sym, ys, c, np.full(ns, af.tx_le))
    tip = (np.abs(S) > 0.8 * af.tb / 2).astype(float)
    return X, S, N + af.zc, tip


def fin_surface(af, ns=11):
    zs = np.linspace(0, af.fin_h, ns)
    c = af.fin_cr + (af.fin_ct - af.fin_cr) * zs / af.fin_h
    xle = af.fin_x_le + zs * np.tan(np.radians(af.fin_sweep))
    X, S, N = loft(af.sym, zs, c, xle)
    tip = (S > 0.72 * af.fin_h).astype(float)
    return X, N, S + af.zc, tip


def fuselage_surface(af, nc=30):
    th = np.linspace(0, 2 * np.pi, nc)
    e = 2 / 2.7                                                          # super-ellipse: slightly boxy section
    cy = np.sign(np.cos(th)) * np.abs(np.cos(th)) ** e
    cz = np.sign(np.sin(th)) * np.abs(np.sin(th)) ** e
    X = np.repeat(af.fx[:, None], nc, 1)
    Y = af.fw[:, None] / 2 * cy[None, :]
    Z = af.zc + af.fh[:, None] / 2 * cz[None, :]
    s = (af.fx - af.x_nose) / (af.x_end - af.x_nose)
    accent = ((s[:, None] < 0.075) | ((np.abs(cy)[None, :] < 0.16) & (cz[None, :] > 0))).astype(float)
    return X, Y, Z, accent


def _mesh(X, Y, Z, inten, sc, **kw):
    ns, nc = X.shape
    i, j, k = _faces(ns, nc)
    return go.Mesh3d(x=X.ravel(), y=Y.ravel(), z=Z.ravel(), i=i, j=j, k=k, intensity=inten.ravel(), cmin=0, cmax=1,
                     colorscale=_scale(sc["base"], sc["accent"]), showscale=False, hoverinfo="skip", **_lit(), **kw)


def canopy(af, sc):
    L = af.x_end - af.x_nose
    a, xc = min(0.085, 0.11 * L), af.x_nose + 0.27 * L
    k = int(np.argmin(np.abs(af.fx - xc)))
    b, c = af.fw[k] * 0.36, af.fh[k] * 0.34
    u, v = np.meshgrid(np.linspace(0, np.pi, 18), np.linspace(0, np.pi, 14), indexing="ij")     # upper half-ellipsoid
    X = xc + a * np.cos(u)
    Y = b * np.sin(u) * np.cos(v)
    Z = af.zc + af.fh[k] * 0.38 + c * np.sin(u) * np.sin(v)
    i, j, kk = _faces(*X.shape)
    return go.Mesh3d(x=X.ravel(), y=Y.ravel(), z=Z.ravel(), i=i, j=j, k=kk, color=sc["dark"], opacity=0.78, hoverinfo="skip",
                     name="canopy", **_lit())


def prop_traces(af, sc, angle=0.0):
    """Translucent disc + two blades. Returns (disc, blades, spinner-less)."""
    R, x = af.prop_r, af.prop_x
    th = np.linspace(0, 2 * np.pi, 48)
    xs = np.r_[x, np.full(th.size, x)]
    ys = np.r_[0, R * np.cos(th)]
    zs = np.r_[af.zc, af.zc + R * np.sin(th)]
    n = th.size
    fi = np.zeros(n - 1, int); fj = np.arange(1, n); fk = np.arange(2, n + 1)
    disc = go.Mesh3d(x=xs, y=ys, z=zs, i=fi, j=fj, k=fk, color="#6b7380", opacity=0.14, hoverinfo="skip", name="prop disc",
                     lighting=dict(ambient=1, diffuse=0))
    return disc, prop_blades(af, angle)


def prop_blades(af, angle):
    R, x = af.prop_r, af.prop_x
    c, s = np.cos(angle), np.sin(angle)
    return go.Scatter3d(x=[x, x, x, x, x], y=[R * c, 0, -R * c, np.nan, 0], z=[af.zc + R * s, af.zc, af.zc - R * s, np.nan, af.zc],
                        mode="lines", line=dict(color=INK, width=11), hoverinfo="skip", name="propeller", showlegend=False)


def ribs(af, spacing):
    """Rib outlines slightly proud of the skin, on both half-wings."""
    pf = af.pf
    half = pf.span / 2
    n = max(int(half / spacing), 1)
    stations = np.r_[np.arange(0, n) * spacing, half]
    stations = np.r_[-stations[::-1], stations[1:]]
    cen = np.array([0.4, 0.0])
    P = (af.coords - cen) * 1.05 + cen
    xs, ys, zs = [], [], []
    for y in stations:
        c = float(pf.chord(y)); xl = float(pf.x_le(y))
        tw = np.radians(float(pf.twist(y)))
        xq = xl + 0.25 * c
        X = xl + c * P[:, 0]; N = c * P[:, 1]
        dx = X - xq
        Xr = xq + dx * np.cos(tw) + N * np.sin(tw)
        Nr = -dx * np.sin(tw) + N * np.cos(tw)
        xs += list(Xr) + [np.nan]; ys += [y] * len(Xr) + [np.nan]; zs += list(Nr + float(pf.z_dihedral(y)) + af.zc) + [np.nan]
    return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color="rgba(20,35,58,0.55)", width=2), hoverinfo="skip", name="ribs", showlegend=False)


def aircraft_figure(af, scheme="NCC blue & white", show_ribs=True, rib_spacing=0.06, xray=False, comps=None, x_cg=None, x_np=None,
                    spin_frames=72, height=640):
    sc = SCHEMES[scheme]
    pf = af.pf
    traces = []
    X, Y, Z, tip = wing_surface(af)
    traces.append(_mesh(X, Y, Z, tip, sc, name="wing"))
    X, Y, Z, a = fuselage_surface(af)
    traces.append(_mesh(X, Y, Z, a, sc, name="fuselage", opacity=0.22 if xray else 1.0))
    if not xray:
        traces.append(canopy(af, sc))
    if af.tail is not None:
        X, Y, Z, a = tail_surface(af); traces.append(_mesh(X, Y, Z, a, sc, name="horizontal tail"))
        X, Y, Z, a = fin_surface(af);  traces.append(_mesh(X, Y, Z, a, sc, name="fin"))
    if show_ribs:
        traces.append(ribs(af, rib_spacing))
    disc, blades = prop_traces(af, sc)
    traces.append(disc)
    traces.append(blades)
    i_blades = len(traces) - 1

    if xray and comps:
        mt = max(m for _, m, _ in comps)
        traces.append(go.Scatter3d(x=[x for _, _, x in comps], y=[0] * len(comps), z=[af.zc] * len(comps), mode="markers+text",
                                   text=[n for n, _, _ in comps], textposition=[("top center", "bottom center")[i % 2] for i in range(len(comps))], textfont=dict(size=10, color=INK),
                                   marker=dict(size=[7 + 16 * np.sqrt(m / mt) for _, m, _ in comps], color=sc["accent"], opacity=0.85,
                                               line=dict(color="white", width=1)),
                                   hovertext=[f"{n}: {m*1000:.0f} g at {x*1000:.0f} mm" for n, m, x in comps], hoverinfo="text", name="components", showlegend=False))
    if x_cg is not None:
        traces.append(go.Scatter3d(x=[x_cg], y=[0], z=[af.zc + 0.5 * float(np.interp(x_cg, af.fx, af.fh)) + 0.03], mode="markers+text", text=["CG"],
                                   textposition="top center", textfont=dict(color="#d64545", size=13),
                                   marker=dict(symbol="diamond", size=4, color="#d64545", line=dict(color="white", width=2)), name="centre of gravity",
                                   hovertext=f"CG at {x_cg*1000:.0f} mm", hoverinfo="text", showlegend=False))
    if x_np is not None:
        traces.append(go.Scatter3d(x=[x_np], y=[0], z=[af.zc + 0.5 * float(np.interp(x_np, af.fx, af.fh)) + 0.03], mode="markers+text", text=["NP"],
                                   textposition="bottom center", textfont=dict(color="#2f9e6b", size=12),
                                   marker=dict(symbol="circle-open", size=5, color="#2f9e6b", line=dict(color="#2f9e6b", width=3)), name="neutral point",
                                   hovertext=f"Neutral point at {x_np*1000:.0f} mm", hoverinfo="text", showlegend=False))

    # scene: true proportions
    xr = [af.x_nose - af.prop_r * 0.0 - 0.03, af.x_end + 0.03]
    yr = [-pf.span / 2 * 1.02, pf.span / 2 * 1.02]
    zhi = max(af.fin_h + 0.02, float(pf.z_dihedral(pf.span / 2)) + 0.03, af.prop_r)
    zlo = -max(af.prop_r, 0.05)
    zr = [zlo, zhi]
    ext = np.array([xr[1] - xr[0], yr[1] - yr[0], zr[1] - zr[0]])
    ext[2] = max(ext[2], 0.22 * ext[1])
    mid_z = 0.5 * (zr[0] + zr[1]); zr = [mid_z - ext[2] / 2, mid_z + ext[2] / 2]
    ratio = ext / ext.max() * 2.0
    hide = dict(visible=False, showbackground=False)
    cam = dict(eye=dict(x=-1.25 * ZOOM, y=-1.55 * ZOOM, z=0.85 * ZOOM), center=dict(x=0, y=0, z=-0.08), up=dict(x=0, y=0, z=1))
    scene = dict(aspectmode="manual", aspectratio=dict(x=ratio[0], y=ratio[1], z=ratio[2]),
                 xaxis=dict(range=xr, **hide), yaxis=dict(range=yr, **hide), zaxis=dict(range=zr, **hide), camera=cam, bgcolor="rgba(0,0,0,0)")
    fig = go.Figure(data=traces)

    # fly-around with spinning prop
    frames = []
    for k in range(spin_frames):
        phi = 2 * np.pi * k / spin_frames
        r = 1.98 * ZOOM
        eye = dict(x=-r * np.cos(phi + 0.75), y=-r * np.sin(phi + 0.75), z=0.85 * ZOOM)
        frames.append(go.Frame(data=[prop_blades(af, k * 1.45)], traces=[i_blades], name=str(k),
                               layout=go.Layout(scene_camera=dict(eye=eye, center=dict(x=0, y=0, z=-0.08), up=dict(x=0, y=0, z=1)))))
    fig.frames = frames

    def cam_btn(label, eye):
        return dict(label=label, method="relayout", args=[{"scene.camera": dict(eye=eye, center=dict(x=0, y=0, z=-0.08), up=dict(x=0, y=0, z=1))}])
    play = dict(label="▶ Fly-around", method="animate",
                args=[None, dict(frame=dict(duration=55, redraw=True), fromcurrent=True, transition=dict(duration=0), mode="immediate")])
    pause = dict(label="⏸ Pause", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))])
    fig.update_layout(
        scene=scene, height=height, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
        paper_bgcolor="#F1F5FB",
        updatemenus=[
            dict(type="buttons", showactive=False, x=0.01, y=0.99, xanchor="left", yanchor="top", direction="right", buttons=[play, pause],
                 bgcolor="white", bordercolor="#c9d3e3", font=dict(color=INK)),
            dict(type="buttons", showactive=False, x=0.01, y=0.90, xanchor="left", yanchor="top", direction="right", bgcolor="white",
                 bordercolor="#c9d3e3", font=dict(color=INK), buttons=[
                     cam_btn("3/4", dict(x=-1.25 * ZOOM, y=-1.55 * ZOOM, z=0.85 * ZOOM)), cam_btn("Top", dict(x=0.0, y=-0.001, z=2.5 * ZOOM)),
                     cam_btn("Side", dict(x=0.0, y=-2.6 * ZOOM, z=0.12)), cam_btn("Front", dict(x=-2.6 * ZOOM, y=0.0, z=0.12)),
                     cam_btn("Rear", dict(x=2.6 * ZOOM, y=0.0, z=0.25))]),
        ])
    return fig


# ------------------------------------------------------------------------------------------------
# Engineering three-view
# ------------------------------------------------------------------------------------------------
def _ellipse(w, h, zc, n=60, e=2.7):
    th = np.linspace(0, 2 * np.pi, n)
    p = 2 / e
    return w / 2 * np.sign(np.cos(th)) * np.abs(np.cos(th)) ** p, zc + h / 2 * np.sign(np.sin(th)) * np.abs(np.sin(th)) ** p


def three_views(af, x_cg=None, x_np=None, scheme="NCC blue & white"):
    sc = SCHEMES[scheme]
    pf = af.pf
    cm = 100.0
    fill = "rgba(31,95,191,0.16)"
    line = dict(color=INK, width=1.6)

    def base(title, h):
        f = go.Figure()
        f.update_layout(template="plotly_white", height=h, margin=dict(l=10, r=10, t=46, b=10), showlegend=False, title=dict(text=title, font=dict(size=15)),
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        f.update_yaxes(scaleanchor="x", scaleratio=1, showgrid=True, gridcolor="#e6ebf3", zeroline=False)
        f.update_xaxes(showgrid=True, gridcolor="#e6ebf3", zeroline=False)
        return f

    def poly(f, x, y, color=fill, name="", dash=None):
        f.add_trace(go.Scatter(x=np.asarray(x) * cm, y=np.asarray(y) * cm, fill="toself", mode="lines", fillcolor=color,
                               line=dict(color=INK, width=1.6, dash=dash), name=name, hoverinfo="skip"))

    # ---- top view: nose up
    ft = base(f"Top view   (span {pf.span*cm:.0f} cm,  length {(af.x_end-af.x_nose)*cm:.0f} cm)", 520)
    yy = np.linspace(-pf.span / 2, pf.span / 2, 101)
    xl, xt = pf.x_le(yy), pf.x_le(yy) + pf.chord(yy)
    poly(ft, np.r_[yy, yy[::-1]], -np.r_[xl, xt[::-1]], "rgba(31,95,191,0.20)")
    poly(ft, np.r_[af.fw / 2, -af.fw[::-1] / 2], -np.r_[af.fx, af.fx[::-1]], "rgba(120,130,150,0.35)")
    if af.tail is not None:
        poly(ft, [-af.tb / 2, af.tb / 2, af.tb / 2, -af.tb / 2], -np.array([af.tx_le, af.tx_le, af.tx_le + af.tc, af.tx_le + af.tc]), "rgba(47,158,107,0.22)")
        poly(ft, [-0.006, 0.006, 0.006, -0.006], -np.array([af.fin_x_le, af.fin_x_le, af.fin_x_le + af.fin_cr, af.fin_x_le + af.fin_cr]), "rgba(31,95,191,0.5)")
    ft.add_trace(go.Scatter(x=[-af.prop_r * cm, af.prop_r * cm], y=[af.prop_x * -cm] * 2, mode="lines", line=dict(color=INK, width=5), hoverinfo="skip"))
    if x_cg is not None:
        ft.add_trace(go.Scatter(x=[0], y=[-x_cg * cm], mode="markers+text", text=["CG"], textposition="middle right", textfont=dict(color="#d64545"),
                                marker=dict(symbol="x", size=13, color="#d64545", line=dict(width=3)), hoverinfo="skip"))
    if x_np is not None:
        ft.add_trace(go.Scatter(x=[0], y=[-x_np * cm], mode="markers+text", text=["NP"], textposition="middle left", textfont=dict(color="#2f9e6b"),
                                marker=dict(symbol="circle-open", size=12, color="#2f9e6b", line=dict(width=3)), hoverinfo="skip"))
    xt_ = np.arange(np.floor(af.x_nose * 10) / 10, af.x_end + 0.05, 0.1)
    ft.update_yaxes(tickvals=-xt_ * cm, ticktext=[f"{v*cm:.0f}" for v in xt_], title="← nose   cm aft of root LE")
    ft.update_xaxes(title="cm")

    # ---- side view: nose left
    fs = base("Side view", 300)
    poly(fs, np.r_[af.fx, af.fx[::-1]], np.r_[af.zc + af.fh / 2, (af.zc - af.fh / 2)[::-1]], "rgba(120,130,150,0.35)")
    poly(fs, af.coords[:, 0] * pf.c_root, af.coords[:, 1] * pf.c_root + af.zc, "rgba(31,95,191,0.30)")
    if af.tail is not None:
        poly(fs, af.tx_le + af.sym[:, 0] * af.tc, af.sym[:, 1] * af.tc + af.zc, "rgba(47,158,107,0.30)")
        tan = np.tan(np.radians(af.fin_sweep))
        poly(fs, [af.fin_x_le, af.fin_x_le + af.fin_cr, af.fin_x_le + af.fin_h * tan + af.fin_ct, af.fin_x_le + af.fin_h * tan],
             [af.zc, af.zc, af.zc + af.fin_h, af.zc + af.fin_h], "rgba(31,95,191,0.5)")
    fs.add_trace(go.Scatter(x=[af.prop_x * cm] * 2, y=[(af.zc - af.prop_r) * cm, (af.zc + af.prop_r) * cm], mode="lines", line=dict(color=INK, width=5), hoverinfo="skip"))
    if x_cg is not None:
        fs.add_trace(go.Scatter(x=[x_cg * cm], y=[af.zc * cm], mode="markers+text", text=["CG"], textposition="top center", textfont=dict(color="#d64545"),
                                marker=dict(symbol="x", size=13, color="#d64545", line=dict(width=3)), hoverinfo="skip"))
    fs.update_xaxes(title="cm aft of root LE"); fs.update_yaxes(title="cm")

    # ---- front view
    ff = base(f"Front view   (dihedral {pf.dihedral_deg:.1f}°)", 300)
    c = pf.chord(yy)
    zu, zl = af.coords[:, 1].max(), af.coords[:, 1].min()
    poly(ff, np.r_[yy, yy[::-1]], np.r_[pf.z_dihedral(yy) + c * zu, (pf.z_dihedral(yy) + c * zl)[::-1]] + af.zc, "rgba(31,95,191,0.30)")
    ex, ez = _ellipse(float(af.fw.max()), float(af.fh.max()), af.zc)
    poly(ff, ex, ez, "rgba(120,130,150,0.45)")
    if af.tail is not None:
        poly(ff, [-af.tb / 2, af.tb / 2, af.tb / 2, -af.tb / 2], af.zc + np.array([-0.5, -0.5, 0.5, 0.5]) * 0.09 * af.tc, "rgba(47,158,107,0.35)")
        poly(ff, [-0.004, 0.004, 0.002, -0.002], af.zc + np.array([0, 0, af.fin_h, af.fin_h]), "rgba(31,95,191,0.6)")
    th = np.linspace(0, 2 * np.pi, 80)
    ff.add_trace(go.Scatter(x=af.prop_r * cm * np.cos(th), y=(af.zc + af.prop_r * np.sin(th)) * cm, mode="lines", line=dict(color=INK, width=1, dash="dot"), hoverinfo="skip"))
    ff.update_xaxes(title="span, cm"); ff.update_yaxes(title="cm")
    return ft, fs, ff


# ------------------------------------------------------------------------------------------------
# Rib templates (true size, for printing)
# ------------------------------------------------------------------------------------------------
def rib_svg(coords, chords_mm, labels, pad=12.0):
    """One SVG, sized in millimetres, so it prints 1:1 at 100% scale. y/c is drawn upward."""
    w = max(chords_mm) + 2 * pad
    ymax = float(coords[:, 1].max()); ymin = float(coords[:, 1].min())
    rows, y0 = [], pad
    for c, lab in zip(chords_mm, labels):
        top = y0 + ymax * c
        pts = " ".join(f"{pad + x * c:.2f},{top - y * c:.2f}" for x, y in coords)
        rows.append(f'<polygon points="{pts}" fill="none" stroke="black" stroke-width="0.3"/>')
        rows.append(f'<line x1="{pad}" y1="{top:.2f}" x2="{pad + c}" y2="{top:.2f}" stroke="#2a6fdb" stroke-width="0.2" stroke-dasharray="2,1.5"/>')
        for f in (0.25, 0.5, 0.75):
            rows.append(f'<line x1="{pad + f*c:.2f}" y1="{top-2:.2f}" x2="{pad + f*c:.2f}" y2="{top+2:.2f}" stroke="#2a6fdb" stroke-width="0.2"/>')
        rows.append(f'<text x="{pad}" y="{top + (ymax - ymin) * c * 0.5 + 6:.2f}" font-size="4" font-family="sans-serif">{lab}: chord {c:.0f} mm, '
                    f'max thickness {(ymax-ymin)*c:.1f} mm (ticks at 25/50/75% chord)</text>')
        y0 += (ymax - ymin) * c + 14
    h = y0 + 16
    rows.append(f'<line x1="{pad}" y1="{h-8:.2f}" x2="{pad+50}" y2="{h-8:.2f}" stroke="black" stroke-width="0.5"/>')
    rows.append(f'<text x="{pad}" y="{h-3:.2f}" font-size="3.5" font-family="sans-serif">print check: this bar must measure 50 mm (print at 100%, no fit-to-page)</text>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.1f}mm" height="{h:.1f}mm" viewBox="0 0 {w:.1f} {h:.1f}">'
            + "".join(rows) + "</svg>")
