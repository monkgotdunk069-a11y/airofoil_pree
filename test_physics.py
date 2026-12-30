"""
Physics checks that do not depend on the ML model.   Run:  python test_physics.py
Each check compares our code with a closed-form or textbook value.
"""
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

    print("\nALL PASSED" if ok else "\nSOME CHECKS FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
