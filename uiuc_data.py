"""Loader for the UIUC Low-Speed Airfoil Tests (LSAT) wind-tunnel data, Volumes 1-3.

Source: Selig et al., "Summary of Low-Speed Airfoil Data", Vols 1-3, SoarTech Publications.
Files (plain ASCII, GPL-licensed by the authors) come from m-selig.ae.illinois.edu/pd/pub/lsat/
Extract volume01.zip / volume02.zip / volume03.zip into data_uiuc/vol01/, vol02/, vol03/.

What is parsed
  DRAG0N.TXT : alpha, CL, CD (average of spanwise wake-rake CDs) for every Reynolds number
  LIFT0N.TXT : alpha, CL, CM  (CM is meaningless in Vol 1 and 2 - the authors say so - so only Vol 3 is used)
  COORD0N.TXT: airfoil coordinates ('.dap' = as tested, '.dat' = as designed)

Only runs whose comment starts with 'clean' and mention no flap / trip / tape / covering / gurney
are kept: the model has no such devices, so comparing against them would be unfair.
"""
import os
import re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "data_uiuc")

BAD_WORDS = ("flap", "trip", "tape", "cover", "gurney", "vortex", "open bay", "obechi", "incorrect")


def _norm(name):
    n = name.upper()
    n = re.sub(r"\((SMOOTHED|ORIGINAL)\)", "", n)
    n = re.sub(r"\bSMOOTHED\b", "", n)
    return re.sub(r"\s+", " ", n).strip()


def _loose(name):
    return re.sub(r"[^A-Z0-9]", "", _norm(name))


def find_coords(coords, polar_name):
    """Exact normalised title first; then ignoring punctuation (PT-40 vs PT40); then the same airfoil
    without its '(A)/(B)' build letter. Returns None if nothing fits (never guesses further)."""
    key = _norm(polar_name)
    if key in coords:
        return key, coords[key]
    loose = {_loose(k): k for k in coords}
    if _loose(key) in loose:
        k = loose[_loose(key)]
        return k, coords[k]
    base = re.sub(r"\s*\([A-Z]\)\s*$", "", key)
    for cand in (base,):
        if _loose(cand) in loose:
            k = loose[_loose(cand)]
            return k, coords[k]
    return None


def _vol_dir(v):
    return os.path.join(ROOT, f"vol{v:02d}", f"volume{v:02d}")


def _floats(line):
    try:
        return [float(t) for t in line.split()]
    except ValueError:
        return None


def _split_files(text):
    """Split a concatenated 'more'-style dump on '::::' marker blocks -> {filename: body}."""
    # a marker is  ::::\n<file name>\n::::  - match whole triples so one malformed marker can't shift the rest
    hdr = list(re.finditer(r"^:{10,}[ \t]*\r?\n[ \t]*([^\s:][^\r\n]*?)[ \t]*\r?\n:{10,}[ \t]*\r?\n", text, flags=re.M))
    out = {}
    for k, m in enumerate(hdr):
        end = hdr[k + 1].start() if k + 1 < len(hdr) else len(text)
        out[m.group(1).strip()] = text[m.end():end]
    return out


def read_coords(vol):
    """-> dict{ normalised title: {'x','y','file','kind'} } preferring 'as tested' (.dap)."""
    with open(os.path.join(_vol_dir(vol), f"COORD{vol:02d}.TXT"), errors="replace") as f:
        files = _split_files(f.read())
    found = {}
    for fname, body in files.items():
        lines = [l for l in body.splitlines() if l.strip()]
        if not lines:
            continue
        title = _norm(lines[0])
        pts = [fl for fl in (_floats(l) for l in lines[1:]) if fl and len(fl) == 2]
        if len(pts) < 20:
            continue
        p = np.array(pts)
        if p[0, 0] > 1.5 and p[0, 1] > 1.5:       # Lednicer format: first row = point counts
            nu, nl = int(p[0, 0]), int(p[0, 1])
            up, lo = p[1:1 + nu], p[1 + nu:1 + nu + nl]
            p = np.vstack([up[::-1], lo[1:]])
        kind = "tested" if fname.lower().endswith(".dap") else ("smoothed" if "sm" in fname.lower() else "design")
        rank = {"tested": 0, "design": 1, "smoothed": 2}[kind]
        if title not in found or rank < found[title]["rank"]:
            found[title] = dict(x=p[:, 0], y=p[:, 1], file=fname, kind=kind, rank=rank)
    return found


def _parse_polars(text, with_cd):
    """Parse DRG or LFT blocks -> list of dict(airfoil, comment, re, alpha, cl, cd|cm)."""
    rows = []
    for fname, body in _split_files(text).items():
        lines = body.splitlines()
        name = comment = ""
        i = 0
        cur = None
        while i < len(lines):
            s = lines[i].strip()
            if s.startswith("Airfoil:"):
                name = s.split(":", 1)[1].strip()
            elif s.startswith("Comment:"):
                comment = s.split(":", 1)[1].strip()
            elif s.startswith("Average Reynolds"):
                i += 1
                while not lines[i].strip():
                    i += 1
                cur = dict(file=fname, airfoil=name, comment=comment, re=float(lines[i].split()[0]),
                           alpha=[], cl=[], y=[])
                rows.append(cur)
            elif cur is not None and s:
                v = _floats(s)
                if v and len(v) >= 3:
                    cur["alpha"].append(v[0]); cur["cl"].append(v[1]); cur["y"].append(v[2])
            i += 1
    for r in rows:
        for k in ("alpha", "cl", "y"):
            r[k] = np.array(r[k])
        r["kind"] = "CD" if with_cd else "CM"
    return rows


def _upward(alpha):
    """Mask of the monotonic upward alpha sweep (drops the return sweep taken for hysteresis)."""
    if len(alpha) == 0:
        return np.array([], bool)
    imax = int(np.argmax(alpha))
    m = np.zeros(len(alpha), bool)
    m[:imax + 1] = True
    keep = np.ones(len(alpha), bool)
    run = alpha[0]
    for i in range(1, imax + 1):
        if alpha[i] <= run:
            keep[i] = False
        else:
            run = alpha[i]
    return m & keep


def is_clean(comment):
    c = comment.lower().strip()
    return c.startswith("clean") and not any(w in c for w in BAD_WORDS)


def load(vols=(1, 2, 3)):
    """Return (points, airfoils).
    points : list of dict(vol, airfoil, comment, re, alpha, cl, cd, cm) one per measured point
    airfoils: {(vol,name): coordinates dict}  (only airfoils whose coordinates were found)
    """
    pts, airfoils, skipped = [], {}, {"no_coords": set(), "not_clean": 0}
    for v in vols:
        coords = read_coords(v)
        d = _vol_dir(v)
        with open(os.path.join(d, f"DRAG{v:02d}.TXT"), errors="replace") as f:
            drag = _parse_polars(f.read(), True)
        lift = []
        if v == 3:                                  # Vol 1-2 moment data is meaningless (per authors)
            with open(os.path.join(d, f"LIFT{v:02d}.TXT"), errors="replace") as f:
                lift = _parse_polars(f.read(), False)
        cm_runs = {}
        for r in lift:
            cm_runs.setdefault((r["file"].rsplit(".", 1)[0], round(r["re"], -3)), []).append(r)
        for r in drag:
            if not is_clean(r["comment"]):
                skipped["not_clean"] += 1
                continue
            hit = find_coords(coords, r["airfoil"])
            if hit is None:
                skipped["no_coords"].add((v, r["airfoil"]))
                continue
            key, c = _norm(r["airfoil"]), hit[1]
            airfoils[(v, key)] = c
            m = _upward(r["alpha"])
            for a, cl, cd in zip(r["alpha"][m], r["cl"][m], r["y"][m]):
                pts.append(dict(vol=v, airfoil=key, comment=r["comment"], re=r["re"], alpha=a, cl=cl, cd=cd,
                                cm=np.nan, file=r["file"]))
        # attach Cm (Vol 3) as separate points: no CD there, keyed by file, nearest Re
        for r in lift:
            if not is_clean(r["comment"]):
                continue
            hit = find_coords(coords, r["airfoil"])
            if hit is None:
                skipped["no_coords"].add((v, r["airfoil"]))
                continue
            key, c = _norm(r["airfoil"]), hit[1]
            airfoils[(v, key)] = c
            m = _upward(r["alpha"])
            for a, cl, cm in zip(r["alpha"][m], r["cl"][m], r["y"][m]):
                pts.append(dict(vol=v, airfoil=key, comment=r["comment"], re=r["re"], alpha=a, cl=cl, cd=np.nan,
                                cm=cm, file=r["file"]))
    return pts, airfoils, skipped


def section_shape(c, n=61):
    """Camber line and max thickness from raw coordinates (Selig order, TE->upper->LE->lower->TE).
    Returns (xs, camber_y, thickness_max, coords_normalised)."""
    x, y = np.asarray(c["x"], float), np.asarray(c["y"], float)
    x0, x1 = x.min(), x.max()
    x, y = (x - x0) / (x1 - x0), y / (x1 - x0)
    ile = int(np.argmin(x))
    up, lo = np.column_stack([x[:ile + 1], y[:ile + 1]])[::-1], np.column_stack([x[ile:], y[ile:]])
    if up[:, 1].mean() < lo[:, 1].mean():           # some files list lower surface first
        up, lo = lo, up
    xs = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    yu = np.interp(xs, up[:, 0], up[:, 1])
    yl = np.interp(xs, lo[:, 0], lo[:, 1])
    camber = 0.5 * (yu + yl)
    camber = camber - camber[0] * (1 - xs) - camber[-1] * xs      # force closed ends (0,0) and (1,0)
    th = float(np.max(yu - yl))
    coords = np.column_stack([x, y])
    return xs, camber, th, coords


# --------------------------------------------------------------------------------------------
# SoarTech 8 / "Airfoils at Low Speeds" (Princeton, 1987-88): an independent tunnel and era.
# Files: ALL.PD (CL, CD, alpha at each Re), ALL.DAP (as-measured coordinates), *.COR (design coordinates)
# Only entries whose header is just the airfoil name are used ("UST", "F0", "NF3", "REPEAT", "GF1" ... are flap,
# trip, Gurney or repeat variants and are excluded, same principle as the UIUC 'clean' filter).
# --------------------------------------------------------------------------------------------
ST8_DIR = os.path.join(ROOT, "soartech8", "stec8")


def _st8_coords():
    out = {}
    # design coordinates: first line = name
    for fn in sorted(os.listdir(ST8_DIR)):
        if fn.upper().endswith(".COR"):
            with open(os.path.join(ST8_DIR, fn), errors="replace") as f:
                lines = [l for l in f.read().splitlines() if l.strip()]
            pts = [fl for fl in (_floats(l) for l in lines[1:]) if fl and len(fl) == 2]
            if len(pts) >= 20:
                out[_norm(lines[0])] = dict(x=np.array([p[0] for p in pts]), y=np.array([p[1] for p in pts]),
                                            file=fn, kind="design", rank=1)
    # as-measured profiles (preferred, like '.dap' in the UIUC files)
    with open(os.path.join(ST8_DIR, "ALL.DAP"), errors="replace") as f:
        lines = f.read().splitlines()
    cur, buf = None, []

    def flush():
        if cur and len(buf) >= 20:
            out[cur] = dict(x=np.array([p[0] for p in buf]), y=np.array([p[1] for p in buf]),
                            file="ALL.DAP", kind="tested", rank=0)
    for l in lines:
        fl = _floats(l) if l.strip() else None
        if fl and len(fl) == 2:
            buf.append(fl)
        elif l.strip():
            flush()
            cur, buf = _norm(re.split(r"\s+profiler data", l, flags=re.I)[0]), []
    flush()
    return out


def load_soartech8():
    """-> (points, airfoils, skipped) in the same shape as load()."""
    coords = _st8_coords()
    with open(os.path.join(ST8_DIR, "ALL.PD"), errors="replace") as f:
        lines = [l.rstrip() for l in f.read().splitlines()]
    pts, airfoils, skipped = [], {}, dict(no_coords=set(), not_clean=0)
    i = 0
    while i < len(lines):
        if not lines[i].startswith("Airfoil"):
            i += 1
            continue
        head = lines[i].split()[1:]
        i += 2                                       # skip Builder line
        nre = int(float(lines[i].split()[0])); i += 1
        runs = []
        for _ in range(nre):
            re_ = float(lines[i].split()[0]); n = int(float(lines[i + 1].split()[0])); i += 2
            rows = []
            for k in range(n):
                txt = re.sub(r"[\x00-\x1f]", "", lines[i + k])      # 1989 disk: stray control characters inside numbers
                try:
                    v = [float(t) for t in txt.split()[:3]]
                    if len(v) == 3:
                        rows.append(v)
                        continue
                except ValueError:
                    pass
                skipped["bad_rows"] = skipped.get("bad_rows", 0) + 1
            i += n
            runs.append((re_, np.array(rows).reshape(-1, 3)))
        if len(head) != 1:
            skipped["not_clean"] += 1
            continue
        hit = find_coords(coords, head[0])
        if hit is None:
            skipped["no_coords"].add((8, head[0]))
            continue
        key = _norm(head[0])
        airfoils[(8, key)] = hit[1]
        for re_, a in runs:
            m = _upward(a[:, 2])
            for cl, cd, al in a[m]:
                pts.append(dict(vol=8, airfoil=key, comment="clean", re=re_, alpha=al, cl=cl, cd=cd,
                                cm=np.nan, file="ALL.PD"))
    return pts, airfoils, skipped
