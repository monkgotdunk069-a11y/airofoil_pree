# NCC Aeromodelling Analyzer

Input a wing's **camber shape, thickness, span, chords, washout, mass layout** and get **lift, drag, L/D,
stall speed, centre of gravity, static margin**, plots, a **3-D model of the whole aircraft** (orbit, fly-around, X-ray of components, ribs, three-view drawing), a **3-D airflow animation**, printable **rib templates** (SVG / CSV, true size), and design suggestions.

`model_report.ipynb` explains the algorithm, the data source, the performance table and the limits, with outputs included.

`aero_viz.py` builds the aircraft picture. Wing, tail size, section, CG and neutral point come from your inputs; the fuselage shape, fin size, canopy and prop diameter are display defaults, not analysed.

## Run

```powershell
pip install -r requirements.txt
python train_model.py        # once, ~6 min: builds data, trains and validates the ML surrogate
streamlit run app.py
```

## How it works (four layers, each testable on its own)

| Layer | File | What it does | How it is checked |
|---|---|---|---|
| Panel method | `aero_core.py` | Inviscid 2-D flow: Cp, streamlines for the animation | `python aero_core.py` compares with thin-airfoil theory (lift slope 6.88 vs 6.86 /rad, alpha_L0 = -2.08 deg, CM = -0.055 for NACA 2412) |
| ML surrogate | `train_model.py` | Gradient boosting: section CL, CD, CM from camber, thickness, alpha, Re | Split by airfoil (no leakage), compared with hand-theory baselines, error analysis by alpha and Re |
| Lifting line | `aero_core.py` | 3-D wing: CL, induced drag, span loading, tip-stall check | `python test_physics.py`: elliptical planform gives e = 1.0000 and the exact lift slope; Helmbold check for a rectangular wing |
| Balance | `aero_core.py` | CG from components, neutral point, static margin, tail trim load | CG arithmetic and ballast maths unit-tested; formulas are standard textbook (neutral point with tail and downwash) |

## Validation results (unseen test airfoils, split by airfoil)

| Target | ML R² | Hand-theory baseline R² | Note |
|---|---|---|---|
| CL | 0.990 (MAE 0.046) | 0.535 (thin-airfoil theory) | |
| CD | 0.982 (median error 5.4%) | -0.31 (flat-plate formula) | modelled in log10 |
| CM | 0.986 (MAE 0.0067) | -0.004 (constant) | |

About 29% of the generated rows were dropped because the teacher flagged low confidence (a fresh 4000-row check in `model_report.ipynb` found the drop rate highest at high angles of attack, about 53% at 14-19 deg, and at Re of roughly 0.8-1.5e5, about 43%),
so those regimes are **not** validated.

## Limits
Training labels come from NeuralFoil (XFOIL-trained), not a wind tunnel. Fuselage and tail drag are user estimates.
The lifting-line model is linear and stops at the first section stall. Always confirm with a test glide.
