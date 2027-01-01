# AeroPredict

*Aerodynamic and stability prediction for model aircraft.* Built for NCC Air Wing aeromodelling.

Input a wing's **camber shape, thickness, span, chords, washout, mass layout** and get **lift, drag, L/D,
stall speed, centre of gravity, static margin**, plots, a **3-D model of the whole aircraft** (orbit, fly-around, X-ray of components, ribs, three-view drawing), a **3-D airflow animation**, printable **rib templates** (SVG / CSV, true size), and design suggestions.

`validation_uiuc.ipynb` compares the section model with real wind-tunnel data and explains why the app uses NeuralFoil directly. `model_report.ipynb` documents the gradient-boosting surrogate (algorithm, data source, performance table, limits), which is now the fallback.

`aero_viz.py` builds the aircraft picture. Wing, tail size, section, CG and neutral point come from your inputs; the fuselage shape, fin size, canopy and prop diameter are display defaults, not analysed.

## Run

```powershell
pip install -r requirements.txt
python -m streamlit run app.py   # run from this folder; uses NeuralFoil for section aerodynamics
python train_model.py            # OPTIONAL, ~6 min: trains the fallback surrogate (used only if neuralfoil is not installed)
```

Or double-click / run `run_app.bat`, which works from any folder.

**If `streamlit run app.py` says "An Application Control policy has blocked this file":** Windows is blocking `streamlit.exe`, not Python.
Use `python -m streamlit run app.py` (as above) or `run_app.bat`. Also make sure you are inside the `aeromodeler` folder (where `app.py` is).

## How it works (four layers, each testable on its own)

| Layer | File | What it does | How it is checked |
|---|---|---|---|
| Panel method | `aero_core.py` | Inviscid 2-D flow: Cp, streamlines for the animation | `python aero_core.py` compares with thin-airfoil theory (lift slope 6.88 vs 6.86 /rad, alpha_L0 = -2.08 deg, CM = -0.055 for NACA 2412) |
| Section model | `aero_core.py` (`NeuralFoilSection`) | **NeuralFoil** called directly on the airfoil built from your camber + thickness: section CL, CD, CM | Compared with 8,155 UIUC wind-tunnel points (`validation_uiuc.ipynb`); symmetry, zero-lift angle and batching checked in `test_physics.py` |
| Fallback surrogate | `train_model.py` | Gradient boosting that imitates NeuralFoil; used automatically if `neuralfoil` is not installed | Split by airfoil (no leakage), compared with hand-theory baselines, error analysis by alpha and Re |
| Lifting line | `aero_core.py` | 3-D wing: CL, induced drag, span loading, tip-stall check | `python test_physics.py`: elliptical planform gives e = 1.0000 and the exact lift slope; Helmbold check for a rectangular wing |
| Balance | `aero_core.py` | CG from components, neutral point, static margin, tail trim load | CG arithmetic and ballast maths unit-tested; formulas are standard textbook (neutral point with tail and downwash) |

## Surrogate results (the fallback model; unseen test airfoils, split by airfoil)

| Target | ML R² | Hand-theory baseline R² | Note |
|---|---|---|---|
| CL | 0.990 (MAE 0.046) | 0.535 (thin-airfoil theory) | |
| CD | 0.982 (median error 5.4%) | -0.31 (flat-plate formula) | modelled in log10 |
| CM | 0.986 (MAE 0.0067) | -0.004 (constant) | |

About 29% of the generated rows were dropped because the teacher flagged low confidence (a fresh 4000-row check in `model_report.ipynb` found the drop rate highest at high angles of attack, about 53% at 14-19 deg, and at Re of roughly 0.8-1.5e5, about 43%),
so those regimes are **not** validated.

## Validation against real wind-tunnel data

The table above compares the surrogate with its own teacher (NeuralFoil). `validation_uiuc.ipynb` compares both with **measurements**:
UIUC Low-Speed Airfoil Tests, Vols 1-3 (Selig et al., SoarTech Publications), 8,155 points on 73 airfoils at Re about 4e4-5e5.
Data is not in this repo (GPL-licensed, free to download; see the notebook). `uiuc_data.py` parses it and `validate_uiuc.py` runs the comparison.

Pass criteria were fixed before the first run. In the cruise band (measured CL 0.2-0.9, Re >= 1e5), median error:

| Quantity | Criterion | Surrogate | NeuralFoil as used in the app | 
|---|---|---|---|
| CL | abs error <= 0.08 | 0.099 **fail** | 0.081 (misses by 0.0005; over-predicts lift by about 0.07) |
| CD | rel error <= 25% | 8.3% pass | 9.8% pass |
| CM (Vol 3 only) | abs error <= 0.02 | 0.012 pass* | 0.012 pass* |

\* moment reference point unconfirmed; both have bad tails.

Design-relevant checks: ranking airfoils by best L/D has Spearman **0.83** for NeuralFoil given only camber + thickness (all the app knows;
0.95 with full real coordinates) against **0.63** for the surrogate, so **the app was switched to call NeuralFoil directly**. Zero-lift
angle error is 0.57 deg mean absolute (surrogate 0.64; thin-airfoil theory 1.23). Lift bias mainly shifts cruise angle, stall speed and static margin; NeuralFoil's section drag is about 4-6% low in the cruise band, so predicted L/D and sink rate are mildly optimistic. Treat the
airfoil *search* as a suggestion. This validates the **section** model only, not the whole aircraft.

## Independent check and lift calibration (Princeton data)

`study_calibration.py` runs a pre-registered study end to end. A one-parameter lift scale was fitted on UIUC data only (chosen over an angle offset by
leave-airfoil-out cross-validation), frozen, and tested once on a different tunnel and era (SoarTech 8 / Princeton 1987-88, 3,630 points, 51 airfoils).
The rule was written into `calibrate_lift.py` before any Princeton prediction was computed.

| | Uncorrected | With CL x 0.91 |
|---|---|---|
| Princeton, cruise band, median abs CL error | 0.087 | 0.049 (-44%) |
| Princeton, all points | 0.092 | 0.062 (-33%) |

Side effects, stated plainly: maximum lift is also 9% lower (predicted stall speed about +5%; evidence on real CLmax is mixed); at Re below 1e5 the
correction slightly over-corrects; and on Princeton thin-airfoil theory was already competitive for cruise lift (0.062). The switch is in the app sidebar
(Model) and is on by default.

## Research paper

`paper/AeroPredict_paper.docx` (editable) and `paper/AeroPredict_paper.pdf` document the method, both validations, the ranking analysis, the calibration,
the limitations and the interface, with 9 figures and 3 tables. `python make_paper_figures.py` then `python make_paper.py` regenerate everything from the
result files. Fill in the author block and verify every reference before submission.

## Files

| File | Purpose |
|---|---|
| `app.py`, `ui.py` | The AeroPredict interface and its design system |
| `aero_core.py` | Physics, section models (`NeuralFoilSection`, `Surrogate`), lifting line, balance, search |
| `uiuc_data.py`, `validate_uiuc.py` | Loaders and comparison code for UIUC and Princeton data |
| `calibrate_lift.py`, `study_calibration.py` | The calibration protocol and the study runner |
| `validation_uiuc.ipynb`, `model_report.ipynb` | Validation notebook; documentation of the fallback surrogate |
| `test_physics.py` | 26 checks |

## Limits
Training labels come from NeuralFoil (XFOIL-trained), not a wind tunnel. Fuselage and tail drag are user estimates.
The lifting-line model is linear and stops at the first section stall. Always confirm with a test glide.
