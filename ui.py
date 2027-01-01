"""AeroPredict user-interface kit: palette, CSS, logo, KPI tiles, chart theme.  Pure presentation, no analysis."""
import io

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

import aero_core as ac

__version__ = "1.0.0"
NAME = "AeroPredict"
TAGLINE = "Aerodynamic and stability prediction for model aircraft"

NAVY, INK, BLUE, SKY = "#0B2545", "#1B2B44", "#2563EB", "#38BDF8"
TEAL, AMBER, RED, SLATE = "#0E9F8E", "#F59E0B", "#DC2626", "#64748B"
LINE, BG, ORANGE, PURPLE = "#E2E8F0", "#F4F7FB", "#F08A24", "#7C3AED"
TONE = {"good": TEAL, "warn": AMBER, "bad": RED, "info": BLUE, "neutral": SLATE}
FONT = 'Inter, "Segoe UI", system-ui, -apple-system, Roboto, "Helvetica Neue", Arial, sans-serif'


# ---------------------------------------------------------------- logo (a real airfoil section) ----
def _airfoil_outline():
    cam = ac.naca_camber(0.045, 0.42)
    coords, _, _ = ac.airfoil_coordinates(cam, 0.13, n=60)
    return coords


def logo_svg(size=44):
    c = _airfoil_outline()
    th = np.radians(-9)                                   # pitched up
    x, y = c[:, 0] - 0.5, c[:, 1]
    xr, yr = x * np.cos(th) - y * np.sin(th), x * np.sin(th) + y * np.cos(th)
    pts = " ".join(f"{22 + 30 * a:.2f},{23 - 30 * b:.2f}" for a, b in zip(xr, yr))
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 44 44" xmlns="http://www.w3.org/2000/svg" aria-label="AeroPredict logo">'
            f'<defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#1D4ED8"/><stop offset="1" stop-color="{SKY}"/></linearGradient></defs>'
            f'<rect width="44" height="44" rx="11" fill="url(#lg)"/>'
            f'<polygon points="{pts}" fill="#fff"/>'
            f'<path d="M6 34 C 16 30, 26 31, 38 36" stroke="#fff" stroke-opacity=".55" stroke-width="1.6" fill="none" stroke-linecap="round"/>'
            f'</svg>')


def favicon():
    """PIL image for the browser tab (same mark as the logo)."""
    from PIL import Image, ImageDraw
    s = 128
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    grad = Image.new("RGBA", (s, s))
    gp = grad.load()
    for yy in range(s):
        for xx in range(s):
            t = (xx + yy) / (2 * s)
            gp[xx, yy] = (int(29 + (56 - 29) * t), int(78 + (189 - 78) * t), int(216 + (248 - 216) * t), 255)
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, s - 1, s - 1], radius=30, fill=255)
    img.paste(grad, (0, 0), mask)
    c = _airfoil_outline()
    th = np.radians(-9)
    x, y = c[:, 0] - 0.5, c[:, 1]
    xr, yr = x * np.cos(th) - y * np.sin(th), x * np.sin(th) + y * np.cos(th)
    poly = [(s / 2 + 0.78 * s * a, s * 0.52 - 0.78 * s * b) for a, b in zip(xr, yr)]
    d.polygon(poly, fill=(255, 255, 255, 255))
    return img


# ---------------------------------------------------------------- chart theme ----
def register_plotly_template():
    ax = dict(gridcolor="#E9EEF6", linecolor="#CBD5E1", zeroline=False, ticks="outside", tickcolor="#CBD5E1",
              title=dict(font=dict(size=12, color=SLATE)), tickfont=dict(size=11, color=SLATE))
    pio.templates["aeropredict"] = go.layout.Template(layout=dict(
        font=dict(family=FONT, color=INK, size=13), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        colorway=[BLUE, ORANGE, TEAL, RED, SLATE, PURPLE], xaxis=ax, yaxis=ax,
        title=dict(font=dict(size=14, color=NAVY), x=0.01), legend=dict(font=dict(size=11, color=SLATE)),
        hoverlabel=dict(font=dict(family=FONT, size=12), bgcolor="#fff", bordercolor=LINE)))
    return "aeropredict"


# ---------------------------------------------------------------- CSS ----
CSS = f"""
<style>
html, body, [class*="css"], .stApp, button, input, textarea, select {{font-family: {FONT};}}
.stApp {{background: {BG};}}
.block-container {{padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1480px;}}
header[data-testid="stHeader"] {{background: transparent;}}
.stAppDeployButton, [data-testid="stAppDeployButton"], #MainMenu, footer {{display: none !important;}}
h1, h2, h3, h4 {{color: {NAVY}; letter-spacing: -.01em;}}
h2 {{font-size: 1.35rem !important; font-weight: 700 !important;}}
h3 {{font-size: 1.12rem !important; font-weight: 650 !important; margin-top: .4rem;}}
h4 {{font-size: 1rem !important; font-weight: 650 !important;}}
p, li {{color: {INK};}}
.stCaptionContainer, [data-testid="stCaptionContainer"] {{color: {SLATE};}}

/* sidebar */
section[data-testid="stSidebar"] {{background: #fff; border-right: 1px solid {LINE};}}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{padding-top: 1rem;}}
.side-h {{font-size: .72rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; color: {SLATE}; margin: 2px 0 10px;}}
section[data-testid="stSidebar"] details {{border: 1px solid {LINE}; border-radius: 12px; background: #FBFCFE; margin-bottom: 10px;}}
section[data-testid="stSidebar"] details summary {{font-weight: 650; color: {NAVY};}}
section[data-testid="stSidebar"] label p {{font-size: .84rem; color: {INK};}}

/* brand bar */
.brandbar {{display:flex; align-items:center; justify-content:space-between; gap:18px; flex-wrap:wrap;
  background: linear-gradient(100deg, {NAVY} 0%, #12376A 55%, #1B4F94 100%); border-radius: 18px; padding: 16px 24px;
  box-shadow: 0 8px 28px rgba(11,37,69,.22); margin-bottom: 14px;}}
.brand {{display:flex; align-items:center; gap:14px;}}
.brand-name {{font-size: 1.65rem; font-weight: 800; color:#fff; letter-spacing:-.02em; line-height:1.05;}}
.brand-name span {{color: {SKY};}}
.brand-tag {{font-size:.82rem; color: rgba(255,255,255,.72); margin-top:3px;}}
.pills {{display:flex; gap:8px; flex-wrap:wrap;}}
.pill {{font-size:.76rem; font-weight:600; padding:5px 12px; border-radius:999px; color:#E2ECFA; background: rgba(255,255,255,.10);
  border:1px solid rgba(255,255,255,.22);}}
.pill.ok {{background: rgba(14,159,142,.22); border-color: rgba(94,234,212,.45); color:#CCFBF1;}}
.pill.warn {{background: rgba(245,158,11,.20); border-color: rgba(252,211,77,.5); color:#FEF3C7;}}

/* design line + KPI tiles + status */
.design-line {{display:flex; gap:10px; flex-wrap:wrap; align-items:center; margin: 2px 0 12px; font-size:.9rem; color:{SLATE};}}
.design-line b {{color:{NAVY};}}
.design-line .sep {{color:#CBD5E1;}}
.kpis {{display:grid; grid-template-columns: repeat(6, minmax(0,1fr)); gap: 12px; margin-bottom: 12px;}}
@media (max-width: 1100px) {{ .kpis {{grid-template-columns: repeat(3, minmax(0,1fr));}} }}
@media (max-width: 640px) {{ .kpis {{grid-template-columns: repeat(2, minmax(0,1fr));}} }}
.kpi {{background:#fff; border:1px solid {LINE}; border-radius:14px; padding:13px 16px 12px; border-top: 3px solid var(--tone);
  box-shadow: 0 1px 2px rgba(15,42,74,.05);}}
.kpi-l {{font-size:.7rem; font-weight:700; letter-spacing:.09em; text-transform:uppercase; color:{SLATE};}}
.kpi-v {{font-size:1.75rem; font-weight:750; color:{NAVY}; letter-spacing:-.02em; line-height:1.15; margin-top:3px;}}
.kpi-v small {{font-size:.85rem; font-weight:600; color:{SLATE}; margin-left:3px;}}
.kpi-s {{font-size:.78rem; color:{SLATE}; margin-top:2px;}}
.kpi-s b {{color: var(--tone);}}
.status {{display:flex; gap:10px; flex-wrap:wrap; align-items:center; background:#fff; border:1px solid {LINE}; border-radius:12px;
  padding:9px 14px; margin-bottom: 14px; font-size:.86rem; color:{INK};}}
.dot {{width:9px; height:9px; border-radius:50%; display:inline-block; background: var(--tone); margin-right:6px;}}
.tag {{font-size:.74rem; font-weight:650; padding:3px 10px; border-radius:999px; background:#F1F5F9; color:#334155; border:1px solid {LINE};}}
.tag.crit {{background:#FEE2E2; color:#991B1B; border-color:#FECACA;}}
.tag.warn {{background:#FEF3C7; color:#92400E; border-color:#FDE68A;}}
.tag.info {{background:#DBEAFE; color:#1E40AF; border-color:#BFDBFE;}}
.tag.good {{background:#CCFBF1; color:#115E59; border-color:#99F6E4;}}

/* navigation (segmented control) */
div[data-testid="stButtonGroup"] {{gap: 6px; flex-wrap: wrap;}}
div[data-testid="stButtonGroup"] button {{border-radius: 10px !important; padding: .5rem 1.05rem; font-weight: 600; background:#fff; color:#334155;
  border: 1px solid #D5DDEA !important; box-shadow:none;}}
div[data-testid="stButtonGroup"] button:hover {{border-color:{BLUE} !important; color:{BLUE};}}
div[data-testid="stButtonGroup"] button p {{color: inherit !important; margin: 0; font-size: .92rem;}}
div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"], div[data-testid="stButtonGroup"] button[aria-checked="true"],
div[data-testid="stButtonGroup"] button[aria-pressed="true"] {{background:{NAVY} !important; color:#fff !important; border-color:{NAVY} !important;}}

/* cards: metrics, bordered containers, charts, tables, expanders */
div[data-testid="stMetric"] {{background:#fff; border:1px solid {LINE}; border-radius:12px; padding:11px 15px; box-shadow:0 1px 2px rgba(15,42,74,.05);}}
div[data-testid="stMetricLabel"] p {{font-size:.74rem; font-weight:650; letter-spacing:.05em; text-transform:uppercase; color:{SLATE};}}
div[data-testid="stMetricValue"] {{font-size:1.5rem; font-weight:750; color:{NAVY};}}
div[data-testid="stVerticalBlockBorderWrapper"] {{border-radius:14px;}}
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"] .adv) {{background:#fff; border-color:{LINE};}}
.stPlotlyChart {{border:1px solid {LINE}; border-radius:14px; background:#fff; padding:6px; box-shadow:0 1px 2px rgba(15,42,74,.04);}}
div[data-testid="stDataFrame"] {{border:1px solid {LINE}; border-radius:12px; overflow:hidden;}}
div[data-testid="stExpander"] details {{border:1px solid {LINE}; border-radius:12px; background:#fff;}}
div[data-testid="stExpander"] summary {{font-weight:650; color:{NAVY};}}
div[data-testid="stAlert"] {{border-radius:12px;}}
.ribbox {{background:#fff; border:1px solid {LINE}; border-radius:12px; padding:10px;}}
.ribbox svg {{max-width:100%; height:auto;}}
.adv-t {{font-weight:650; color:{NAVY};}}

/* footer */
.foot {{margin-top: 28px; padding: 16px 4px 4px; border-top: 1px solid {LINE}; font-size:.78rem; color:{SLATE}; line-height:1.55;}}
.foot b {{color:{NAVY};}}
</style>
"""


# ---------------------------------------------------------------- HTML builders ----
def brand_bar(pills):
    """pills: list of (text, kind) with kind in {'', 'ok', 'warn'}."""
    ph = "".join(f'<span class="pill {k}">{t}</span>' for t, k in pills)
    return (f'<div class="brandbar"><div class="brand">{logo_svg(48)}<div><div class="brand-name">Aero<span>Predict</span></div>'
            f'<div class="brand-tag">{TAGLINE}</div></div></div><div class="pills">{ph}</div></div>')


def design_line(items):
    sep = '<span class="sep">|</span>'
    return '<div class="design-line">' + sep.join(f"<span>{i}</span>" for i in items) + "</div>"


def kpi(label, value, unit="", sub="", tone="neutral"):
    u = f"<small>{unit}</small>" if unit else ""
    return (f'<div class="kpi" style="--tone:{TONE[tone]}"><div class="kpi-l">{label}</div><div class="kpi-v">{value}{u}</div>'
            f'<div class="kpi-s">{sub}</div></div>')


def kpi_grid(tiles):
    return '<div class="kpis">' + "".join(tiles) + "</div>"


def status_strip(tone, headline, tags):
    """tags: list of (text, kind) kind in {'', 'crit','warn','info','good'}."""
    th = "".join(f'<span class="tag {k}">{t}</span>' for t, k in tags)
    return f'<div class="status" style="--tone:{TONE[tone]}"><span><span class="dot"></span><b>{headline}</b></span>{th}</div>'


def badge(sev):
    lab = {"critical": "Critical", "warning": "Warning", "info": "Note", "good": "Good"}[sev]
    cls = {"critical": "crit", "warning": "warn", "info": "info", "good": "good"}[sev]
    return f'<span class="tag {cls}">{lab}</span>'


def footer(model_text):
    return (f'<div class="foot"><b>{NAME} {__version__}</b> &nbsp;·&nbsp; {model_text}<br>'
            'Section aerodynamics are a model (XFOIL-derived), checked against UIUC and Princeton wind-tunnel data; lift is over-predicted '
            'without calibration and section drag is about 4-6% low. Wing, balance and whole-aircraft results are <b>not</b> yet validated against flight tests. '
            'Use this tool to compare designs, and confirm anything important with a glide test.</div>')
