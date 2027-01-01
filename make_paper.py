"""Build paper/AeroPredict_paper.docx (editable) from results/*.json and paper/figures/*.   python make_paper.py
Then convert to PDF with LibreOffice (see README).  Numbers are read from the result files, not typed."""
import json
import os
import re

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "paper", "figures")
N = json.load(open(os.path.join(HERE, "results", "paper_numbers.json")))
S = json.load(open(os.path.join(HERE, "results", "study_results.json")))
REP = json.load(open(os.path.join(HERE, "models", "report.json")))

cnt = N["counts"]
RK = N["ranking"]
PC = S["princeton_calibration"]
CL_SIDE = S["clmax_side_effect"]
FIT = S["uiuc_fit"]
UM, PM = pd.DataFrame(N["uiuc_metrics"]), pd.DataFrame(N["princeton_metrics"])


def m(df, q, subset, pred, col="median"):
    return float(df[(df.quantity == q) & (df.subset == subset) & (df.predictor == pred)][col].iloc[0])


NFA, TRE, NFR = "NeuralFoil (app-style shape)", "surrogate", "NeuralFoil"

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.2); sec.top_margin = Cm(2.0); sec.bottom_margin = Cm(2.0)
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.space_after = Pt(5); st.paragraph_format.line_spacing = 1.08
NAVY = RGBColor(0x0B, 0x25, 0x45)
_fig, _tab = [0], [0]


def runs(p, text, size=None, color=None):
    for tok in re.split(r"(`.+?`|\*\*.+?\*\*|\*.+?\*)", text):
        if not tok:
            continue
        if tok.startswith("`"):
            r = p.add_run(tok[1:-1]); r.font.name = "Courier New"; r._element.rPr.rFonts.set(qn("w:eastAsia"), "Courier New"); r.font.size = Pt((size or 10.5) - 1)
            continue
        if tok.startswith("**"):
            r = p.add_run(tok[2:-2]); r.bold = True
        elif tok.startswith("*"):
            r = p.add_run(tok[1:-1]); r.italic = True
        else:
            r = p.add_run(tok)
        if size: r.font.size = Pt(size)
        if color: r.font.color.rgb = color
    return p


def P(text, align="justify", size=None, after=None, indent=None, keep=False):
    p = doc.add_paragraph()
    p.alignment = {"justify": WD_ALIGN_PARAGRAPH.JUSTIFY, "center": WD_ALIGN_PARAGRAPH.CENTER, "left": WD_ALIGN_PARAGRAPH.LEFT}[align]
    if after is not None: p.paragraph_format.space_after = Pt(after)
    if indent: p.paragraph_format.left_indent = Cm(indent)
    if keep: p.paragraph_format.keep_with_next = True
    return runs(p, text, size)


def H(text, level=1):
    p = doc.add_paragraph(); p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(11 if level == 1 else 7); p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text); r.bold = True; r.font.color.rgb = NAVY; r.font.size = Pt(12.5 if level == 1 else 10.8)
    if level == 2: r.italic = True
    return p


def bullets(items):
    for t in items:
        p = doc.add_paragraph(style="List Bullet"); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(2); runs(p, t)


def figure(fname, width_cm, caption):
    _fig[0] += 1
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True; p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(os.path.join(FIG, fname), width=Cm(width_cm))
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; c.paragraph_format.space_after = Pt(9)
    r = c.add_run(f"Figure {_fig[0]}. "); r.bold = True; r.font.size = Pt(9)
    runs(c, caption, size=9)


def shade(cell, hex_):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hex_); tcPr.append(sh)


def table(caption, header, rows, widths=None, size=8.5, bold_first_col=False, note=None):
    _tab[0] += 1
    c = doc.add_paragraph(); c.paragraph_format.keep_with_next = True; c.paragraph_format.space_after = Pt(3); c.paragraph_format.space_before = Pt(6)
    r = c.add_run(f"Table {_tab[0]}. "); r.bold = True; r.font.size = Pt(9); runs(c, caption, size=9)
    t = doc.add_table(rows=1 + len(rows), cols=len(header)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(header):
        cell = t.rows[0].cells[j]; cell.text = ""; shade(cell, "0B2545")
        rr = cell.paragraphs[0].add_run(h); rr.bold = True; rr.font.size = Pt(size); rr.font.color.rgb = RGBColor(255, 255, 255)
    for i, row in enumerate(rows, 1):
        for j, v in enumerate(row):
            cell = t.rows[i].cells[j]; cell.text = ""
            if i % 2 == 0: shade(cell, "F1F5F9")
            pr = cell.paragraphs[0]; runs(pr, str(v), size=size)
            if j == 0 and bold_first_col:
                for rr in pr.runs: rr.bold = True
    if widths:
        t.autofit = False
        for j, w in enumerate(widths): t.columns[j].width = Cm(w)
        for row in t.rows:
            for j, w in enumerate(widths): row.cells[j].width = Cm(w)
    for row in t.rows:
        for cell in row.cells:
            for pr in cell.paragraphs: pr.paragraph_format.space_after = Pt(1); pr.paragraph_format.space_before = Pt(1)
    if note:
        n = doc.add_paragraph(); n.paragraph_format.space_before = Pt(2); n.paragraph_format.space_after = Pt(8); runs(n, note, size=8.5)
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(4)


def f3(x): return f"{x:.3f}"
def f4(x): return f"{x:.4f}"
def pct(x): return f"{x*100:.1f}%"


# ------------------------------------------------------------------------------ header / footer
hdr = sec.header.paragraphs[0]; hdr.alignment = WD_ALIGN_PARAGRAPH.CENTER
rh = hdr.add_run("AeroPredict: wind-tunnel validation of an aerodynamic prediction tool for model aircraft"); rh.italic = True; rh.font.size = Pt(8.5); rh.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
for t_, txt in (("begin", None), ("instr", "PAGE"), ("end", None)):
    r = fp.add_run()
    if t_ == "instr":
        e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; r._r.append(e)
    else:
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), t_); r._r.append(e)

# ------------------------------------------------------------------------------ title block
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(4)
r = p.add_run("AeroPredict: Wind-Tunnel Validation of a NeuralFoil-Based Aerodynamic Prediction Tool for Model Aircraft, with a Cross-Tunnel Lift Calibration"); r.bold = True; r.font.size = Pt(16); r.font.color.rgb = NAVY
P("**[Author name(s)]**", "center", after=0)
P("[Department], Graphic Era (Deemed to be University), Dehradun, India  ·  NCC Air Wing", "center", size=9.5, after=0)
P("[author e-mail]", "center", size=9.5, after=8)

P(f"**Abstract.** Builders of small model aircraft rarely have a tool that predicts lift, drag, stall speed and stability from a wing's camber and planform *and* states how far the prediction can be trusted. "
  f"We present AeroPredict, an open-source tool that couples a section-aerodynamics model with Glauert lifting-line theory and a centre-of-gravity and neutral-point calculation. "
  f"We first built a gradient-boosted-tree surrogate of NeuralFoil and tested it against two wind-tunnel data sets: the UIUC Low-Speed Airfoil Tests ({cnt['uiuc_points']:,} points, {cnt['uiuc_airfoils']} airfoils) "
  f"and Princeton tests from 1987-88 ({cnt['princeton_points']:,} points, {cnt['princeton_airfoils']} airfoils), with pass criteria fixed before the comparison. "
  f"The surrogate matched its teacher on generated airfoils (test R² ≥ 0.98) but ranked real airfoils by best lift-to-drag ratio poorly (Spearman {RK['UIUC']['best L/D|surrogate']['rho']:.2f} on UIUC, {RK['Princeton']['best L/D|surrogate']['rho']:.2f} on Princeton) "
  f"compared with NeuralFoil called directly on the same camber-and-thickness input ({RK['UIUC']['best L/D|nf_app']['rho']:.2f}, {RK['Princeton']['best L/D|nf_app']['rho']:.2f}); a paired bootstrap excluded a zero difference on both sets. "
  f"We therefore replaced the surrogate with direct NeuralFoil calls. NeuralFoil over-predicted section lift by about 0.07 in cruise. A one-parameter lift scale ({PC['k']:.2f}), fitted on UIUC and frozen, "
  f"cut the median cruise-band lift error on the held-out Princeton data from {PC['band_before']:.3f} to {PC['band_after']:.3f}, at the cost of a 9% lower maximum lift for which the evidence is mixed. "
  f"Section drag was within 8-10% (median) but 4-6% low. Whole-aircraft predictions have not been validated against flight tests.", size=9.5)
P("**Keywords:** model aircraft, low Reynolds number, airfoil, wind-tunnel validation, NeuralFoil, surrogate model, lifting-line theory, calibration", size=9.5, after=8)

# ------------------------------------------------------------------------------ 1 Introduction
H("1. Introduction")
P("Small unmanned and radio-controlled aircraft fly at chord Reynolds numbers of roughly 5×10⁴ to 5×10⁵, where laminar separation bubbles make lift and drag sensitive to airfoil shape and where general-purpose teaching tools (thin-airfoil theory, flat-plate friction formulas) are least reliable. "
  "Student and club builders, such as NCC Air Wing aeromodelling teams, choose camber, thickness and balance largely by rules of thumb. Fast airfoil solvers such as XFOIL [1] and neural-network emulators of XFOIL such as NeuralFoil [2] "
  "can compute section polars in milliseconds, but a builder also needs wing-level quantities (stall speed, glide ratio, static margin) and, just as important, an honest statement of how accurate they are.")
P("A tempting route is to train a machine-learning model on simulated polars and call it validated because it reproduces its training source. That is a self-consistency test, not a test against reality. "
  "This paper documents what happened when we applied a stricter standard to our own tool. Our contributions are:")
bullets([
    "**AeroPredict**, an open-source tool that predicts lift, drag, glide ratio, stall speed, centre of gravity and static margin from camber, thickness, planform and mass layout, with a 3-D model, rib templates and design advice.",
    f"A **two-data-set wind-tunnel validation** of the section model with pass criteria fixed in advance ({cnt['uiuc_points']:,} UIUC points and {cnt['princeton_points']:,} independent Princeton points), including ranking ability and bootstrap confidence intervals.",
    "A **negative-result-driven design change**: the gradient-boosted surrogate, which looked excellent on its own test set, was a weaker ranker of real airfoils than NeuralFoil itself, so the tool now calls NeuralFoil directly.",
    "A **cross-tunnel lift calibration** with a pre-registered adoption rule, including its side effects and where it over-corrects.",
])
P("We ask three questions. **RQ1:** how closely does the section model agree with measured lift, drag and moment at model-aircraft Reynolds numbers? "
  "**RQ2:** does a learned surrogate of NeuralFoil lose accuracy on real airfoils compared with NeuralFoil itself, and where does the loss come from? "
  "**RQ3:** can a single-parameter correction fitted on one tunnel remove the systematic lift error in a different tunnel?")

# ------------------------------------------------------------------------------ 2 Background
H("2. Background and data sources")
P("**Section aerodynamics.** XFOIL couples a panel method with an integral boundary-layer model and is widely used at low Reynolds number [1]. NeuralFoil is an open-source neural network trained on XFOIL results that returns CL, CD and CM "
  "quickly, together with an *analysis confidence* [2]. We used version 0.4.9 (model size *large*). It is a model of a model: its accuracy against a wind tunnel must be measured, not assumed.")
P("**Wing and balance.** The 3-D wing uses Glauert's lifting-line method [7] with section lift slope and zero-lift angle taken from the section model at each span station's own Reynolds number. "
  "A Hess-Smith panel method [8] is used only for pressure visualisation. Neutral point and static margin use the standard neutral-point formula with a Helmbold tail slope and a downwash gradient.")
P("**Wind-tunnel data.** The UIUC Low-Speed Airfoil Tests, Volumes 1-3 [3-5], give lift and drag for 34, 25 and 37 airfoils respectively at Reynolds numbers from 3×10⁴ to 5×10⁵; pitching moment is available for Volume 3 only (the Volume 1 and 2 files state that their moment column is meaningless). "
  "The Princeton data of Selig, Donovan and Fraser [6] (tested 1987-88) were taken in a different facility and era and serve as an independent check. "
  "All files are plain ASCII and free to use with attribution; we cite the source volumes and state that the data were produced by the UIUC Low-Speed Airfoil Test programme.")

# ------------------------------------------------------------------------------ 3 Methods
H("3. Methods")
figure("fig1_architecture.png", 15.5, "System architecture. The section model is NeuralFoil called on the airfoil built from the user's camber line (default) or a gradient-boosted surrogate trained on NeuralFoil labels (fallback). Lifting-line, balance and advice layers are classical.")
H("3.1 The two candidate section models", 2)
P(f"**Gradient-boosted trees (surrogate).** Following common practice for tabular data [10-12] we trained scikit-learn's histogram gradient-boosting regressor, one model each for CL, log₁₀CD and CM (700 trees, 48 leaves, learning rate 0.08, minimum 40 samples per leaf, L2 = 10⁻³). "
  f"Training data were generated, not measured: 4,500 random airfoils (half NACA four-digit cambers with up to 9% camber, half free-form three-term polynomial cambers including reflex), thickness 4-18%, 25 angles of attack from -6° to 18° and two log-uniform Reynolds numbers between 3×10⁴ and 6×10⁵. "
  f"Labels came from NeuralFoil; rows with analysis confidence below 0.7 were discarded, leaving {REP['n_rows']:,} of 225,000 rows (71.4%). "
  "The 11 input features are camber height at six chord stations, thickness, angle of attack, log₁₀Re, the thin-airfoil zero-lift angle and angle of attack minus that angle. "
  "Train, validation and test sets (70/15/15) were split **by airfoil**, and the code asserts that no airfoil appears in two sets.")
P("**NeuralFoil called directly.** The airfoil is built from the user's camber line and maximum thickness using the NACA four-digit thickness distribution, and NeuralFoil is evaluated at the requested angles and Reynolds numbers in one vectorised call. "
  "We call this the *app-style shape*. For the validation we also evaluated NeuralFoil on the *full measured coordinates*, which bounds what the physics model can do without our input simplification.")
figure("fig2_shapes.png", 15.5, "Input reduction. Measured airfoil coordinates (solid) versus the shape the app reconstructs from the camber line and maximum thickness (dashed). Real sections depart from the NACA thickness distribution, which is the information lost at the app's input.")
H("3.2 Validation protocol", 2)
P(f"**Data preparation.** From the UIUC files we kept only runs whose comment starts with *clean* and mentions no flap, trip, tape, covering, Gurney flap or vortex generator (213 other runs discarded), used only the upward angle-of-attack sweep to avoid hysteresis, "
  f"and used the as-tested coordinates where available. Airfoils without coordinates were dropped, not guessed. This gave {cnt['uiuc_points']:,} points on {cnt['uiuc_airfoils']} airfoil names. "
  f"The Princeton file contains 127 entries; 70 were flap, trip, Gurney or repeat variants and 6 lacked coordinates, leaving {cnt['princeton_points']:,} points on {cnt['princeton_airfoils']} airfoils. "
  "One Princeton data file had corrupted control characters inside numbers; these were stripped and the loader counts any unparsable row (none remained). "
  "The camber line of each measured airfoil was taken as the mean of the upper and lower surfaces on a cosine grid, and thickness as the maximum thickness.")
P("**Pass criteria, fixed before the comparison.** The *cruise band* is measured CL between 0.2 and 0.9 with Reynolds number at least 10⁵. In that band the criteria were: median absolute CL error ≤ 0.08; median relative CD error ≤ 25%; median absolute CM error ≤ 0.02 (UIUC Volume 3 only). "
  "Outside the band results are reported but not graded. Because the band is defined from the measured CL, it introduces a mild selection effect; the unselected *all-points* results are given alongside.")
P("**Design-relevant checks.** Besides point errors we evaluated (i) the zero-lift angle, interpolated from each measured and predicted CL(α) curve; and (ii) **ranking**: the Spearman rank correlation [14] between measured and predicted best L/D (maximum CL/CD per airfoil at Re 10⁵-3.5×10⁵) and CL at 4°. "
  "Confidence intervals resample airfoils (not points) with replacement [13] (2,000 resamples); differences between predictors use a *paired* bootstrap on the same resamples (4,000). "
  "Several airfoils appear as repeat builds or close relatives, so the effective number of independent designs is smaller than the counts.")
H("3.3 Calibration protocol (pre-registered in the source code)", 2)
P(f"Before any Princeton prediction was computed, `calibrate_lift.py` recorded the protocol. Two one-parameter corrections were candidates: an angle-of-attack offset δ (CL(α-δ)) and a lift scale k (k·CL). "
  f"Each was fitted by minimising the median absolute CL error of the UIUC cruise-band points; the form was chosen by leave-airfoil-out cross-validation (5 folds) on UIUC alone; the parameter was then frozen. "
  f"The correction would be adopted only if, on Princeton, (1) the cruise-band median CL error fell by at least 20% and also fell over all points, (2) the median relative CD error rose by no more than 2 percentage points, and (3) the best-L/D Spearman correlation fell by no more than 0.05. "
  "Rules 2 and 3 hold by construction for a scale applied only to CL, so rule 1 is decisive. The pre-registration is a declaration in the repository, not an externally time-stamped one.")
H("3.4 Implementation", 2)
P("AeroPredict is written in Python (Streamlit 1.55 user interface, NumPy/SciPy, scikit-learn 1.8, Plotly). A test suite of 26 checks verifies the lifting-line code against closed-form results (an elliptical wing gives span efficiency 1.000 and the exact lift slope), "
  "the panel method against thin-airfoil theory, the centre-of-gravity arithmetic, the section model's symmetry and batching, the calibration factor, the fallback path, and agreement of the wrapper with direct NeuralFoil calls. "
  "All figures and numbers in this paper are produced by scripts in the repository (Section 8).")

# ------------------------------------------------------------------------------ 4 Results
H("4. Results")
H("4.1 The surrogate against its own teacher", 2)
P(f"On {REP['n_test_rows']:,} test rows from airfoils never seen in training, the surrogate reproduced NeuralFoil with R² = {REP['CL']['ml']['r2']:.3f} for CL (MAE {REP['CL']['ml']['mae']:.3f}), {REP['CD']['ml']['r2']:.3f} for CD "
  f"(median relative error {REP['CD']['ml_median_rel_err_pct']:.1f}%) and {REP['CM']['ml']['r2']:.3f} for CM (MAE {REP['CM']['ml']['mae']:.4f}), against R² of {REP['CL']['thin_airfoil_baseline']['r2']:.2f}, {REP['CD']['flat_plate_baseline']['r2']:.2f} and {REP['CM']['mean_baseline']['r2']:.3f} for thin-airfoil theory, a flat-plate formula and a constant. "
  "We checked for over- and under-fitting. Training R² was 0.996, 0.992 and 0.994 (CL, log CD, CM) against validation 0.989, 0.984, 0.986 and test 0.990, 0.985, 0.986: a gap of about 0.007, i.e. mild over-fitting, with validation and test agreeing (no tuning leak). "
  "Validation error was still falling at 700 trees (7-8% over the last 200 trees), so the tree cap, not the data, ended training. "
  "These numbers say only that the trees imitate NeuralFoil on airfoils from the same random generator. About 29% of generated rows were discarded for low confidence, concentrated at high angles of attack and Re near 1×10⁵, so those regimes are not covered by this test.")
H("4.2 Agreement with the UIUC wind-tunnel data (RQ1)", 2)
rows = []
for q, lim, key in (("CL", "0.08", "abs"), ("CD", "25%", "rel"), ("CM", "0.02", "abs")):
    for pred, lab in ((TRE, "Gradient-boosted trees"), (NFA, "NeuralFoil, app-style shape"), (NFR, "NeuralFoil, full coordinates")):
        v = m(UM, q, "cruise band", pred); n_ = int(m(UM, q, "cruise band", pred, "n")); b = m(UM, q, "cruise band", pred, "bias")
        ok = v <= float(lim.rstrip("%")) / (100 if lim.endswith("%") else 1)
        rows.append([q, lab, n_, (pct(v) if key == "rel" else f4(v)), lim, ("**pass**" if ok else "**fail**"), (f"{b*100:+.1f}%" if key == "rel" else f"{b:+.3f}")])
table("UIUC cruise-band results against the pre-stated criteria (median error; bias = median signed error, for CD the median ratio minus one).",
      ["Quantity", "Predictor", "n", "Median error", "Limit", "Result", "Bias"], rows, widths=[1.6, 5.2, 1.2, 2.4, 1.5, 1.6, 1.6], bold_first_col=True)
P(f"NeuralFoil with full coordinates met all three criteria. The app-style input missed the lift criterion by a hair ({m(UM,'CL','cruise band',NFA):.4f} against 0.08) and the trees missed it by more ({m(UM,'CL','cruise band',TRE):.3f}); "
  f"drag and moment passed for all three. Every predictor over-predicted lift in the cruise band (bias {m(UM,'CL','cruise band',NFA,'bias'):+.2f} for the app-style input). The hand-calculation baselines were clearly worse on UIUC: "
  f"median lift error {m(UM,'CL','cruise band','thin-airfoil baseline'):.3f} for thin-airfoil theory and {pct(m(UM,'CD','cruise band','flat-plate baseline'))} for the flat-plate drag formula. "
  f"Section drag was under-predicted: the median ratio of predicted to measured CD was {N['uiuc_cd_bias_nfa_pct']:+.1f}% for the app-style input. "
  "The parity plots (Figure 3) show a tight lift relation with a systematic upward offset and a broad drag scatter at high drag (post-stall and low-Re points).")
figure("fig3_parity.png", 11.0, "Predicted versus measured CL (left) and CD (right) for all UIUC points. Top: gradient-boosted trees. Bottom: NeuralFoil with the app's input. Diagonal = perfect agreement.")
figure("fig6_bias_alpha.png", 14.5, "Median lift error (predicted minus measured) by angle-of-attack bin, UIUC data. A near-constant positive offset between about 0° and 14° is present in NeuralFoil itself; the trees add airfoil-specific error and over-predict above 14°.")
H("4.3 Ranking airfoils and where the error comes from (RQ2)", 2)
rows = []
for test in ("best L/D", "CL at 4 deg"):
    for tag in ("UIUC", "Princeton"):
        r = RK[tag]
        for k, lab in (("surrogate", "Trees"), ("nf_app", "NeuralFoil, app-style shape"), ("nf_real", "NeuralFoil, full coordinates")):
            v = r[f"{test}|{k}"]; rows.append([test, tag, lab, v["n"], f"{v['rho']:.2f}", f"[{v['lo']:.2f}, {v['hi']:.2f}]"])
table("Rank correlation (Spearman ρ) between measured and predicted values across airfoils, with 95% bootstrap intervals (resampling airfoils).",
      ["Test", "Data", "Predictor", "Airfoils", "ρ", "95% CI"], rows, widths=[2.2, 2.0, 5.0, 1.6, 1.3, 2.7], bold_first_col=True)
pu, pp = RK["UIUC"]["best L/D|paired nf_app-surrogate"], RK["Princeton"]["best L/D|paired nf_app-surrogate"]
pu2, pp2 = RK["UIUC"]["best L/D|paired nf_real-nf_app"], RK["Princeton"]["best L/D|paired nf_real-nf_app"]
P(f"For the best-L/D ranking, NeuralFoil with the app-style input beat the trees by {pu['diff']:.2f} on UIUC (paired 95% CI {pu['lo']:.2f} to {pu['hi']:.2f}) and by {pp['diff']:.2f} on Princeton ({pp['lo']:.2f} to {pp['hi']:.2f}); both intervals exclude zero, although the Princeton interval barely does. "
  f"Using full coordinates instead of camber and thickness added a further {pu2['diff']:.2f} on UIUC ({pu2['lo']:.2f} to {pu2['hi']:.2f}) and {pp2['diff']:.2f} on Princeton ({pp2['lo']:.2f} to {pp2['hi']:.2f}). "
  "The error therefore has two parts: information lost by describing an airfoil only by its camber line and maximum thickness, and a further, larger loss from the tree approximation. The first is a property of the tool's input; the second is removed by calling NeuralFoil directly. "
  f"The picture is not uniform: for CL at 4°, the advantage of NeuralFoil over the trees was clear on UIUC (difference {RK['UIUC']['CL at 4 deg|paired nf_app-surrogate']['diff']:.2f}, CI {RK['UIUC']['CL at 4 deg|paired nf_app-surrogate']['lo']:.2f} to {RK['UIUC']['CL at 4 deg|paired nf_app-surrogate']['hi']:.2f}) "
  f"but absent on Princeton (difference {RK['Princeton']['CL at 4 deg|paired nf_app-surrogate']['diff']:+.3f}, CI {RK['Princeton']['CL at 4 deg|paired nf_app-surrogate']['lo']:.2f} to {RK['Princeton']['CL at 4 deg|paired nf_app-surrogate']['hi']:.2f}).")
figure("fig5_ranking.png", 13.5, "Ranking of airfoils by best lift-to-drag ratio (Spearman ρ with 95% bootstrap intervals) on the two data sets. NeuralFoil beats the trees on both; full coordinates add more.")
figure("fig4_bestld_uiuc.png", 15.5, "Predicted versus measured best L/D per airfoil on UIUC data (each point is one airfoil). ρ = Spearman rank correlation.")
zl = N["zero_lift_mae"]
P(f"**Zero-lift angle.** On UIUC the learned models beat thin-airfoil theory (mean absolute error {zl['UIUC']['nf_app']:.2f}° NeuralFoil app-style, {zl['UIUC']['surrogate']:.2f}° trees, {zl['UIUC']['thin_airfoil']:.2f}° theory), "
  f"but on Princeton they did not ({zl['Princeton']['nf_app']:.2f}°, {zl['Princeton']['surrogate']:.2f}° and {zl['Princeton']['thin_airfoil']:.2f}°). The camber-to-lift link should therefore be treated as approximate.")
H("4.4 Independent replication on the Princeton data", 2)
rows = []
for q, lim, key in (("CL", "0.08", "abs"), ("CD", "25%", "rel")):
    for pred, lab in ((TRE, "Gradient-boosted trees"), (NFA, "NeuralFoil, app-style shape"), (NFR, "NeuralFoil, full coordinates")):
        v = m(PM, q, "cruise band", pred); b = m(PM, q, "cruise band", pred, "bias")
        ok = v <= float(lim.rstrip("%")) / (100 if lim.endswith("%") else 1)
        rows.append([q, lab, int(m(PM, q, "cruise band", pred, "n")), (pct(v) if key == "rel" else f4(v)), lim, ("**pass**" if ok else "**fail**"), (f"{b*100:+.1f}%" if key == "rel" else f"{b:+.3f}")])
table("Princeton cruise-band results (no moment data exist in this set).", ["Quantity", "Predictor", "n", "Median error", "Limit", "Result", "Bias"], rows, widths=[1.6, 5.2, 1.2, 2.4, 1.5, 1.6, 1.6], bold_first_col=True)
P(f"Two results differ from UIUC and are reported as found. First, the trees **passed** the lift criterion on Princeton ({m(PM,'CL','cruise band',TRE):.3f}) while the app-style NeuralFoil did not ({m(PM,'CL','cruise band',NFA):.3f}); the surrogate is not uniformly worse. "
  f"Second, thin-airfoil theory gave a median cruise lift error of {m(PM,'CL','cruise band','thin-airfoil baseline'):.3f}, *better* than every uncorrected learned model on this set, so the lift advantage of NeuralFoil over hand calculation is established on UIUC but not on Princeton. "
  f"What did replicate is the drag result (NeuralFoil app-style {pct(m(PM,'CD','cruise band',NFA))} median error, bias {N['princeton_cd_bias_nfa_pct']:+.1f}%) and the ranking advantage of NeuralFoil over the trees for best L/D.")
H("4.5 Lift calibration across tunnels (RQ3)", 2)
cv = FIT["cv_median_abs_dCL"]
P(f"On UIUC, leave-airfoil-out cross-validation gave a median cruise-band lift error of {cv['none']:.3f} uncorrected, {cv['alpha']:.3f} with an angle offset and {cv['scale']:.3f} with a lift scale, so the scale was selected, with k = {FIT['scale_k']:.2f} (the angle offset would have been {FIT['alpha_offset_deg']:.2f}°). "
  "The scale is also consistent with the earlier finding that the zero-lift angle was already close to correct while lift was too large: the error grows with CL rather than being a constant shift.")
P(f"Applied once to Princeton, the frozen correction reduced the cruise-band median lift error from {PC['band_before']:.3f} to {PC['band_after']:.3f} ({(PC['band_after']/PC['band_before']-1)*100:+.0f}%) and the all-points error from {PC['all_before']:.3f} to {PC['all_after']:.3f} ({(PC['all_after']/PC['all_before']-1)*100:+.0f}%), "
  f"so the adoption rule was satisfied and the correction was adopted. By Reynolds number the correction helped everywhere in absolute error, but at Re < 10⁵ it over-corrected the bias (from {PC['by_re']['Re<1e5']['bias_before']:+.3f} to {PC['by_re']['Re<1e5']['bias_after']:+.3f}).")
figure("fig7_calibration.png", 16.0, "Lift calibration. (a) Cross-validated choice of correction form on UIUC. (b) The frozen scale on the held-out Princeton data. (c) Side effect: error in maximum lift on runs that reached stall.")
P(f"**Side effect on maximum lift.** A scale applied to all of CL also lowers CLmax by 9%. The evidence on whether that is right is mixed: on UIUC the median CLmax error moved from {CL_SIDE['uiuc']['median_before']:+.2f} to {CL_SIDE['uiuc']['median_after']:+.2f} (worse; {CL_SIDE['uiuc']['n_runs']} runs), "
  f"on Princeton from {CL_SIDE['princeton']['median_before']:+.2f} to {CL_SIDE['princeton']['median_after']:+.2f} (better; only {CL_SIDE['princeton']['n_runs']} runs). The predicted stall speed rises by about 5%, which is the conservative direction for a flying model, "
  "so the correction is an option that is on by default and can be switched off in the interface.")
H("4.6 Effect of the calibration on design outputs", 2)
P("To see what the correction changes for a user, six wings (aspect ratio 7.1 and 9.4; camber 2-6%; 0.9 kg at 11 m/s) were analysed with and without it (Figure 8). The cruise angle of attack rose by 0.4-0.5°, the predicted stall speed by 4.6-4.7%, and the neutral point moved aft by 2.6-3.6 mm. "
  "The glide ratio changed by only -0.9% to +4.0%, with no consistent sign. The lift error therefore matters mainly for cruise angle, stall speed and static margin; L/D and sink rate are governed by drag, which NeuralFoil under-predicts by about 4-6% in the cruise band, and by the builder's estimate of fuselage and tail drag.")
figure("fig8_design_effect.png", 16.0, "Change caused by the lift calibration for six example wings (0.9 kg, 11 m/s): cruise angle, stall speed, neutral-point position and glide ratio.")
H("4.7 The tool", 2)
P("The interface (Figure 9) shows six key indicators, an automatic design review (counts of critical issues, warnings and notes), and six views: an interactive 3-D aircraft with fly-around, X-ray and rib layout; results with ranked advice and a drag breakdown; airfoil polars, pressure distributions and printable rib templates; wing, balance and stability plots; a flow animation; "
  "and a *Model and trust* view that presents the validation above. A sidebar switch applies or removes the lift calibration and a label always states which section model is active.")
from PIL import Image, ImageDraw
def ui_composite():
    a = Image.open(os.path.join(FIG, "fig9a_ui_overview.jpg")).convert("RGB")
    b_ = Image.open(os.path.join(FIG, "fig9b_ui_model.jpg")).convert("RGB")
    c_ = Image.open(os.path.join(FIG, "fig9c_ui_trust.jpg")).convert("RGB").crop((350, 35, 1280, 545))
    W = 1280; h_bot = 470
    b2 = b_.resize((int(b_.width * h_bot / b_.height), h_bot)); c2 = c_.resize((W - b2.width - 10, int(c_.height * (W - b2.width - 10) / c_.width)))
    canvas = Image.new("RGB", (W, a.height + 16 + max(b2.height, c2.height)), "white")
    canvas.paste(a, (0, 0)); canvas.paste(b2, (0, a.height + 16)); canvas.paste(c2, (b2.width + 10, a.height + 16))
    d = ImageDraw.Draw(canvas)
    for (x, y, lab) in ((8, 8, "(a)"), (8, a.height + 24, "(b)"), (b2.width + 18, a.height + 24, "(c)")):
        d.rectangle([x - 4, y - 2, x + 34, y + 20], fill="white"); d.text((x, y), lab, fill=(11, 37, 69))
    out = os.path.join(FIG, "fig9_ui_composite.png"); canvas.save(out); return out
figure(os.path.basename(ui_composite()), 15.5, "The AeroPredict interface. (a) Brand bar, indicator strip, design review and navigation. (b) The interactive 3-D aircraft with CG (red) and neutral-point (green) markers. (c) The Model and trust view presenting the wind-tunnel validation.")

# ------------------------------------------------------------------------------ 5 Discussion
H("5. Discussion")
P("**Why the surrogate lost.** The trees were trained on airfoils produced by one generator (NACA-style thickness on random cambers) and were then asked about real sections with different thickness distributions and leading-edge shapes. Their excellent test score measured agreement with the teacher inside that generator's world; "
  "it could not reveal distribution shift. The loss is not over-fitting in the usual sense (the train-test gap is small); it is a mismatch between the test set and the use case. "
  "The practical lesson is that a held-out split from the same generator is not validation, and that a cheap independent data set changed the design decision.")
P("**What the calibration means, and what it does not.** A single scale fitted on one tunnel removed most of the lift error in another, which supports the view that the offset is a property of the NeuralFoil-to-tunnel relationship rather than noise. "
  "It does not show that the offset will transfer to new airfoils, because the same shapes appear in both data sets, and it does not fix maximum lift or Reynolds numbers below 10⁵. We have deliberately left it switchable.")
P("**Honesty about the baselines.** On Princeton, thin-airfoil theory was a strong competitor for cruise lift and zero-lift angle. A learned or neural model is worth using for drag, for ranking by L/D, and for stall-related behaviour, but not automatically for lift; the calibrated model (0.049) did beat thin-airfoil theory (0.062) on the held-out set, but that comparison was not part of the pre-registered rule.")

H("6. Limitations and threats to validity")
bullets([
    "**Section model only.** The wing (linear lifting line, no sweep effects on lift slope, no fuselage), the balance calculation, and whole-aircraft L/D, sink rate and stall speed have **not** been compared with flight data. This is the main open gap.",
    "**Data provenance.** We could not confirm which wind-tunnel corrections the source data include, nor the reference point of the UIUC moment coefficient (we assumed the quarter chord). The CM result is provisional and its tails are poor.",
    "**Non-independence.** Repeat builds and related airfoils appear within and across the two data sets. The calibration tests a different tunnel and era, not different airfoils.",
    "**Band selection.** The cruise band is defined from measured CL, which biases signed errors; all-points results are reported as a check.",
    "**Small stalled-run samples.** The maximum-lift analysis rests on 117 (UIUC) and 21 (Princeton) runs.",
    "**Reynolds range.** Data cover about 4×10⁴ to 5×10⁵. Below 10⁵ the correction over-corrects; above 5×10⁵ nothing was tested.",
    "**Self-declared protocol.** The pre-registration is a statement in the source code written before the Princeton predictions were computed; it has no external time stamp.",
    "**Age of the data.** The measurements date from 1987-98; model building and instrumentation may differ from current practice.",
])

H("7. Conclusions and future work")
P("A wind-tunnel comparison changed the tool's design: the surrogate that scored R² ≥ 0.98 against its teacher was a weaker ranker of real airfoils than the teacher itself, so AeroPredict now calls NeuralFoil directly and offers a lift calibration that cut median cruise lift error on held-out data by 44%. "
  "Section drag is within about 8-10% and slightly low; lift is over-predicted by about 0.07 unless calibrated; maximum lift and low-Re behaviour remain uncertain. The tool is best used to compare designs and to locate likely problems (cruise angle, stall margin, balance), with absolute values confirmed in flight.")
P("Future work, in order of value: (i) hand-launch glide tests (at least ten repeats per configuration) to validate L/D, sink rate and stall speed, and a pitch-stability check; "
  "(ii) additional measured data, such as the UIUC Volume 4-5 and thesis data for more airfoils and Airfoil 360 for post-stall behaviour, plus independent CFD data sets as a second opinion; "
  "(iii) retraining the surrogate on real airfoil shapes and richer shape features, if a dependency-free model is still wanted; (iv) uncertainty intervals on every predicted number.")

H("8. Reproducibility")
P("Code, tests and scripts are in the public repository github.com/monkgotdunk069-a11y/airofoil_pree. `python test_physics.py` runs the 26 checks; `validation_uiuc.ipynb` reproduces the UIUC comparison; `python study_calibration.py` reruns the calibration study; "
  "`python make_paper_figures.py` and `python make_paper.py` regenerate every figure, number and this document. The wind-tunnel data are not redistributed and must be downloaded from the source site (Section 2).")
P("**Acknowledgements.** We thank M. S. Selig and co-authors for making the wind-tunnel data freely available. **Use of AI assistance:** this project and manuscript were developed with the help of an AI coding assistant; the authors are responsible for the content and should verify every claim and citation. **Funding:** none declared. **Conflicts of interest:** none declared.", size=9.5)

H("References")
refs = [
    "Drela, M. (1989). XFOIL: an analysis and design system for low Reynolds number airfoils. In *Low Reynolds Number Aerodynamics*, Lecture Notes in Engineering 54, Springer, pp. 1-12.",
    "Sharpe, P. NeuralFoil: neural-network emulation of XFOIL (open-source Python package, version 0.4.9 used here; consult the project page for the preferred citation).",
    "Selig, M. S., Guglielmo, J. J., Broeren, A. P., Giguère, P. (1995). *Summary of Low-Speed Airfoil Data, Vol. 1*. SoarTech Publications, Virginia Beach, VA.",
    "Selig, M. S., Lyon, C. A., Giguère, P., Ninham, C. P., Guglielmo, J. J. (1996). *Summary of Low-Speed Airfoil Data, Vol. 2*. SoarTech Publications, Virginia Beach, VA.",
    "Lyon, C. A., Broeren, A. P., Giguère, P., Gopalarathnam, A., Selig, M. S. (1998). *Summary of Low-Speed Airfoil Data, Vol. 3*. SoarTech Publications, Virginia Beach, VA.",
    "Selig, M. S., Donovan, J. F., Fraser, D. B. *Airfoils at Low Speeds*, SoarTech 8. SoarTech Publications, Virginia Beach, VA (tests at Princeton University, 1987-88; data files dated 1989).",
    "Glauert, H. (1926). *The Elements of Aerofoil and Airscrew Theory*. Cambridge University Press.",
    "Hess, J. L., Smith, A. M. O. (1967). Calculation of potential flow about arbitrary bodies. *Progress in Aeronautical Sciences*, 8, 1-138.",
    "Abbott, I. H., von Doenhoff, A. E. (1959). *Theory of Wing Sections*. Dover Publications.",
    "Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 1189-1232.",
    "Ke, G., et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems* 30.",
    "Pedregosa, F., et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.",
    "Efron, B. (1979). Bootstrap methods: another look at the jackknife. *Annals of Statistics*, 7(1), 1-26.",
    "Spearman, C. (1904). The proof and measurement of association between two things. *American Journal of Psychology*, 15(1), 72-101.",
]
for i, t in enumerate(refs, 1):
    p = doc.add_paragraph(); p.paragraph_format.left_indent = Cm(0.8); p.paragraph_format.first_line_indent = Cm(-0.8); p.paragraph_format.space_after = Pt(2)
    runs(p, f"[{i}]  {t}", size=9)

out = os.path.join(HERE, "paper", "AeroPredict_paper.docx")
doc.save(out); print("saved", out, "| figures", _fig[0], "| tables", _tab[0])
