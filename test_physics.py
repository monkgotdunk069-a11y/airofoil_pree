"""
Physics checks (sections 1-8 use a stub section model; section 9 checks the NeuralFoil section model).
Run:  python test_physics.py
Each check compares our code with a closed-form or textbook value.
"""
import os

import numpy as np

import aero_core as ac


class IdealSection:
    """Stub section model: CL = 2*pi*alpha (rad), zero drag.  Lets us test the lifting-line code alone."""

    def predict_grid(self, camber, t, alphas, res):
        alphas = np.asarray(alphas, float)
        cl = np.tile(2 * np.pi * np.radians(alphas), (len(np.atleast_1d(res)), 1))
        return cl, np.full_like(cl, 0.01), np.zeros_like(cl)

    def predict(self, camber, t, alpha, re):
        a = np.atleast_1d(np.asarray(alpha, float))
        return 2 * np.pi * np.radians(a), np.full_like(a, 0.01), np.zeros_like(a)


def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"{'PASS' if ok else 'FAIL'}  {name}: got {got:.4f}, expected {want:.4f} (+/-{tol})")
    return ok


def main():
    ok = True
    sec, cam = IdealSection(), ac.naca_camber(0, 0.4)

    # 1. EXACT check: elliptical planform. Lifting-line theory gives e = 1 and a = a0 / (1 + a0/(pi*AR)).
    class Elliptical(ac.Planform):
        @property
        def area(self): return np.pi * self.span * self.c_root / 4
        def chord(self, y): return self.c_root * np.sqrt(np.clip(1 - (2 * np.asarray(y) / self.span) ** 2, 1e-9, None))

    pe = Elliptical(span=1.2, c_root=0.25, c_tip=0.0)
    ll = ac.lifting_line(pe, sec, cam, 0.1, 10.0, alpha_root_deg=5.0)
    ar = pe.aspect_ratio
    ok &= check(f"elliptical wing (AR={ar:.2f}) span efficiency e", ll["e"], 1.0, 0.005)
    ok &= check("elliptical wing lift slope (/rad)", ll["CL_slope"], 2 * np.pi / (1 + 2 * np.pi / (np.pi * ar)), 0.03)
    ok &= check("CDi = CL^2/(pi AR e) identity", ll["CDi"], ll["CL"] ** 2 / (np.pi * ar * ll["e"]), 1e-9)

    # 2. Straight rectangular wing AR=6 against the independent Helmbold approximation (an approximate formula: 3% tolerance)
    pf = ac.Planform(span=1.2, c_root=0.2, c_tip=0.2)
    ll = ac.lifting_line(pf, sec, cam, 0.1, 10.0, alpha_root_deg=5.0)
    ok &= check("rectangular AR=6 lift slope vs Helmbold (/rad)", ll["CL_slope"], 2 * np.pi * 6 / (2 + np.sqrt(4 + 36)), 0.14)

    # 3. Taper 0.45 is near-elliptical for a straight wing: e should be about 0.99 (textbook)
    pf = ac.Planform(span=1.2, c_root=0.2, c_tip=0.09)
    ll = ac.lifting_line(pf, sec, cam, 0.1, 10.0, alpha_root_deg=4.0)
    ok &= check("taper 0.45 span efficiency e", ll["e"], 0.99, 0.015)

    # 4. Rectangular wing e is lower than a tapered one (ordering check)
    pr = ac.Planform(span=1.2, c_root=0.2, c_tip=0.2)
    e_rect = ac.lifting_line(pr, sec, cam, 0.1, 10.0, alpha_root_deg=4.0)["e"]
    print(f"{'PASS' if e_rect < ll['e'] else 'FAIL'}  rectangular e ({e_rect:.3f}) < tapered e ({ll['e']:.3f})")
    ok &= e_rect < ll["e"]

    # 5. Washout reduces tip loading, so lift at the tip station drops relative to the root
    pw = ac.Planform(span=1.2, c_root=0.2, c_tip=0.12, washout_deg=3.0)
    pn = ac.Planform(span=1.2, c_root=0.2, c_tip=0.12, washout_deg=0.0)
    cw = ac.lifting_line(pw, sec, cam, 0.1, 10.0, cl_target=0.5)["cl_local"]
    cn = ac.lifting_line(pn, sec, cam, 0.1, 10.0, cl_target=0.5)["cl_local"]
    print(f"{'PASS' if cw[-1] / cw[0] < cn[-1] / cn[0] else 'FAIL'}  washout unloads the tip (tip/root cl {cw[-1]/cw[0]:.2f} vs {cn[-1]/cn[0]:.2f})")
    ok &= cw[-1] / cw[0] < cn[-1] / cn[0]

    # 5b. Planform geometry: MAC of a trapezoid
    pf = ac.Planform(span=1.0, c_root=0.2, c_tip=0.1)
    ok &= check("MAC of trapezoid (m)", pf.mac, 2 / 3 * 0.2 * (1 + 0.5 + 0.25) / 1.5, 1e-9)
    ok &= check("wing area (m^2)", pf.area, 0.15, 1e-12)

    # 6. Centre of gravity is the mass-weighted mean
    m, x = ac.centre_of_gravity([("a", 0.1, 0.0), ("b", 0.3, 0.2)])
    ok &= check("CG of two masses (m)", x, 0.15, 1e-12)
    mb = ac.mass_to_move_cg(0.4, 0.15, 0.10, -0.2)
    x_new = (0.4 * 0.15 + mb * -0.2) / (0.4 + mb)
    ok &= check("CG after adding that ballast (m)", x_new, 0.10, 1e-9)

    # 7. A tail moves the neutral point aft of the wing aerodynamic centre
    pf = ac.Planform(span=1.0, c_root=0.2, c_tip=0.14)
    np_tail, k = ac.neutral_point(pf, 4.5, ac.Tail(0.03, 0.55))
    print(f"{'PASS' if np_tail > pf.x_ac else 'FAIL'}  neutral point with tail ({np_tail*1000:.0f} mm) is aft of wing AC ({pf.x_ac*1000:.0f} mm)")
    ok &= np_tail > pf.x_ac

    # 8. Panel method vs thin-airfoil theory (NACA 2412)
    cam2 = ac.naca_camber(0.02, 0.4)
    coords, _, _ = ac.airfoil_coordinates(cam2, 0.12, 100)
    sol = ac.PanelSolution(coords)
    cl0, cl8 = sol.surface(0)[1], sol.surface(8)[1]
    ok &= check("panel lift slope (/rad), 2pi(1+0.77t)", (cl8 - cl0) / np.radians(8), 2 * np.pi * (1 + 0.77 * 0.12), 0.1)
    ok &= check("NACA 2412 CM c/4 (literature about -0.05)", sol.surface(2)[2], -0.05, 0.015)

    # 9. The NeuralFoil section model (what the app uses by default)
    try:
        nfs = ac.NeuralFoilSection()
    except ImportError:
        print("SKIP  section 9: neuralfoil is not installed")
        nfs = None
    if nfs is not None:
        import warnings
        warnings.filterwarnings("ignore")
        sym = ac.naca_camber(0.0, 0.4)
        al = np.array([-4.0, -2.0, 2.0, 4.0])
        clp = nfs.predict(sym, 0.12, al, 2e5)[0]
        ok &= check("symmetric section CL(alpha=0)", float(nfs.predict(sym, 0.12, 0.0, 2e5)[0][0]), 0.0, 0.01)
        ok &= check("symmetric section antisymmetry CL(+4)+CL(-4)", float(clp[3] + clp[0]), 0.0, 0.02)
        a_grid = np.arange(-6.0, 8.1, 1.0)
        c2412 = nfs.predict(ac.naca_camber(0.02, 0.4), 0.12, a_grid, 5e5)[0]
        a0 = float(np.interp(0.0, c2412, a_grid))
        ok &= check("NACA 2412 zero-lift angle (deg, literature about -2.1)", a0, -2.1, 0.6)
        # batching must equal one-by-one evaluation (array Reynolds numbers)
        cam3 = ac.naca_camber(0.04, 0.4)
        A, R_ = np.array([0.0, 2.0, 4.0, 6.0]), np.array([6e4, 9e4, 1.2e5, 1.5e5])
        batch = nfs.predict(cam3, 0.10, A, R_)
        one = [nfs.predict(cam3, 0.10, a_, r_) for a_, r_ in zip(A, R_)]
        ok &= check("batched vs single call, max |dCL|", float(np.abs(batch[0] - np.array([o[0][0] for o in one])).max()), 0.0, 1e-9)
        ok &= check("batched vs single call, max |dCD|", float(np.abs(batch[1] - np.array([o[1][0] for o in one])).max()), 0.0, 1e-9)
        # the wrapper must give exactly what a direct NeuralFoil call gives for the same coordinates
        import neuralfoil as nf
        co = ac.airfoil_coordinates(cam3, 0.10, n=80)[0]
        ref = nf.get_aero_from_coordinates(co, A, R_, model_size="large")
        ok &= check("wrapper vs direct NeuralFoil, max |dCL|", float(np.abs(batch[0] - ref["CL"]).max()), 0.0, 1e-9)
        # lift calibration: scales CL exactly, leaves CD and CM alone
        cal_sec = ac.NeuralFoilSection(lift_scale=ac.CALIBRATED_LIFT_SCALE)
        raw, scl = nfs.predict(cam3, 0.10, A, R_), cal_sec.predict(cam3, 0.10, A, R_)
        ok &= check("calibrated CL / raw CL (mean ratio)", float(np.mean(scl[0][np.abs(raw[0]) > 0.1] / raw[0][np.abs(raw[0]) > 0.1])), ac.CALIBRATED_LIFT_SCALE, 1e-9)
        ok &= check("calibration leaves CD unchanged, max |dCD|", float(np.abs(scl[1] - raw[1]).max()), 0.0, 1e-12)
        ok &= check("calibration leaves CM unchanged, max |dCM|", float(np.abs(scl[2] - raw[2]).max()), 0.0, 1e-12)
        # the full 3-D chain runs on it and gives sane numbers
        pf = ac.Planform(span=1.2, c_root=0.2, c_tip=0.14)
        W = 0.9 * ac.G
        perf = ac.wing_performance(pf, nfs, cam3, 0.10, 11.0, W, 0.0009)
        sane = bool(np.isfinite(perf["ld"]) and 3 < perf["ld"] < 40 and 0 < perf["cd_profile"] < 0.05 and 0.85 < perf["ll"]["e"] <= 1.0)
        print(f"{'PASS' if sane else 'FAIL'}  wing_performance on NeuralFoil: L/D {perf['ld']:.1f}, CD profile {perf['cd_profile']:.4f}, e {perf['ll']['e']:.3f}")
        ok &= sane
        rows = ac.search_airfoils(nfs, perf["cl_req"], 1.2e5)
        good = [r for r in rows if r["ok"]]
        print(f"{'PASS' if good else 'FAIL'}  airfoil search returns candidates ({len(rows)} evaluated, {len(good)} meet the stall margin)")
        ok &= bool(good)
        # fallback: if NeuralFoil cannot be imported the loader must return the trained surrogate
        if os.path.exists(ac.MODEL_PATH):
            orig = ac.NeuralFoilSection.__init__
            def boom(self, *a, **k): raise ImportError("simulated")
            ac.NeuralFoilSection.__init__ = boom
            try:
                fb = ac.load_section_model()
            finally:
                ac.NeuralFoilSection.__init__ = orig
            print(f"{'PASS' if isinstance(fb, ac.Surrogate) else 'FAIL'}  loader falls back to the surrogate when NeuralFoil is unavailable")
            ok &= isinstance(fb, ac.Surrogate)

    print("\nALL PASSED" if ok else "\nSOME CHECKS FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
