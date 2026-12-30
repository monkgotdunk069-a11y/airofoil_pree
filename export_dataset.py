"""
export_dataset.py -- write the exact training dataset to data/airfoil_dataset.csv

It re-runs the same generator as train_model.py with the same random seed (42), so the rows are identical to the
ones the model was trained on.  Needs NeuralFoil (pip install neuralfoil).  Takes about a minute.

Columns
  airfoil_id          which random airfoil the row belongs to (rows of one airfoil share a split)
  camber_x005 ...     camber line height (fraction of chord) at x/c = 0.05, 0.15, 0.30, 0.50, 0.70, 0.85
  thickness           max thickness / chord
  alpha_deg           angle of attack
  reynolds            chord Reynolds number
  alpha0_thin_deg     zero-lift angle from thin-airfoil theory (computed from the camber line)
  CL, CD, CM          NeuralFoil outputs (CM about the quarter chord)  <- the labels
  confidence          NeuralFoil analysis_confidence (0..1)
  kept                True if the row passed the filter used for training (confidence >= 0.7 and finite)
  split               train / val / test for kept rows, 'dropped' otherwise
"""
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import aero_core as ac
import train_model as tm

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    X, CL, CD, CM, gid, conf = tm.generate()
    keep = (conf >= 0.7) & (CD > 1e-4) & np.isfinite(CL) & np.isfinite(CD) & np.isfinite(CM)

    split = np.full(len(CL), "dropped", dtype=object)
    idx = np.where(keep)[0]
    Xk, gk = X[idx], gid[idx]
    tv, te = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=1).split(Xk, groups=gk))
    tr_rel, va_rel = next(GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=2).split(Xk[tv], groups=gk[tv]))
    split[idx[te]] = "test"
    split[idx[tv[tr_rel]]] = "train"
    split[idx[tv[va_rel]]] = "val"

    cols = {"airfoil_id": gid}
    for j, x in enumerate(ac.FEATURE_X):
        cols[f"camber_x{int(round(x * 100)):03d}"] = X[:, j]
    cols.update(thickness=X[:, 6], alpha_deg=X[:, 7], reynolds=10 ** X[:, 8], alpha0_thin_deg=X[:, 9],
                CL=CL, CD=CD, CM=CM, confidence=conf, kept=keep, split=split)
    df = pd.DataFrame(cols)
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    path = os.path.join(HERE, "data", "airfoil_dataset.csv")
    df.to_csv(path, index=False, float_format="%.6g")
    print(f"saved {path}")
    print(f"rows {len(df)}, kept {int(keep.sum())}, split counts:\n{df['split'].value_counts().to_string()}")
    print(f"airfoils {df['airfoil_id'].nunique()}, size {os.path.getsize(path)/1e6:.1f} MB")


if __name__ == "__main__":
    main()
