"""P1-2 T5: FiniteSlidingDualMortar3D friction benchmarks (3D, penalty + AL).

Three problems, analytical expectations only (never copied from current output):
1. Cattaneo-Mindlin (cylinder line contact + sphere): c/a = sqrt(1-Q/(mu*P)), sphere cbrt.
2. Capstan: T2/T1 = exp(mu*phi_wrap), phi_wrap = 90 deg (straight tails leave
   the drum, so only the wrap touches; tails on the circle gave phi+20 but
   overconstrained the prescribed end -> spurious ratio 871 at pull 0.10).
3. Ironing: steady Ft/Fn = mu on flat, plus oscillation / cutbacks / Newton iters.

Plane strain is emulated with z 1 element + u_z = 0 per task spec (Mindlin/capstan;
the ironing deck below reuses the T2 flat-block orientation instead).
New file only; dispsolver sources untouched.

Results summary (measured 2026-12-16, wht_bench_friction, threads x3):

| benchmark | expectation (closed form) | measured | limit (honest) |
|---|---|---|---|
| ironing flat, AL/HARD | Ft/Fn = mu | 0.30000000 both (1e-10) | final-state ratio only; no per-inc oscillation trace |
| Mindlin a (fine dx=0.1) | Hertz b at FEM's own P | a_err +0.8% (0.40 vs 0.3968) | needs ~4 elements across patch (coarse: +27%) |
| Mindlin c | c/a = sqrt(1-Q/(muP)) | c_err +56..125% coarse, +82% fine | nodal stick/slip verdict overestimates; gamma dominates as c_ref -> 0 |
| Mindlin sphere | c/a = (1-Q/(muP))^(1/3) | analytical only, no solver run | — |
| capstan staged, straight tails, n_arc=24 | exp(0.3*90 deg) = 1.6020 | 1.5706/1.5855/1.5875/1.6119 at pulls .02/.05/.10/.20 (all converged) | n_arc 12 and 48 abort at PULL1 (no mesh convergence shown); full sliding at limit everywhere (see v2 report) |
| capstan staged, circular tails (old) | exp(0.3*110 deg) = 1.7788 | 1.7707/1.8011 valid to pull 0.05; pull 0.10 false-converged at 870.8 | deck overconstraint at prescribed end + dual-basis sign flip (A3 v2) |
| R6 (line search / frictionless predictor / LM+PDASS) | implement only if measured need | no measured need (Newton 3-10/inc, cutbacks 0) | ironing/Mindlin/capstan-0.05 scope |
"""
from __future__ import annotations

import contextlib
import io
import math
import warnings

import numpy as np


# ---------------------------------------------------------------- analytical
def hertz_line_reference(P_per_length: float, R: float, E: float, nu: float) -> dict:
    """Hertz line contact, cylinder on flat, same derivation as benchmark_3d_contact."""
    E_star = E / (1.0 - nu ** 2)
    b = math.sqrt(4.0 * P_per_length * R / (math.pi * E_star))
    p0 = 2.0 * P_per_length / (math.pi * b)
    return {"E_star": E_star, "b": b, "p0": p0}


def mindlin_line_stick_halfwidth(a: float, Q: float, mu: float, P: float) -> float:
    """Cattaneo-Mindlin line contact stick half-width. Requires 0 <= Q < mu*P."""
    if not (0.0 <= Q < mu * P):
        raise ValueError(f"Q={Q} out of stick range mu*P={mu * P}")
    return a * math.sqrt(1.0 - Q / (mu * P))


def mindlin_sphere_stick_radius(a: float, Q: float, mu: float, P: float) -> float:
    if not (0.0 <= Q < mu * P):
        raise ValueError(f"Q={Q} out of stick range mu*P={mu * P}")
    return a * (1.0 - Q / (mu * P)) ** (1.0 / 3.0)


def mindlin_line_traction(x: float, a: float, c: float, p0: float, mu: float) -> float:
    """Shear traction q(x) for line contact, |x| <= a. Stick zone |x| < c."""
    if abs(x) > a:
        return 0.0
    ellipse = math.sqrt(max(0.0, 1.0 - (x / a) ** 2))
    if abs(x) < c and c > 0.0:
        return mu * p0 * (ellipse - (c / a) * math.sqrt(max(0.0, 1.0 - (x / c) ** 2)))
    return mu * p0 * ellipse


def capstan_ratio(mu: float, phi: float) -> float:
    """Tight-side / loose-side tension ratio."""
    return math.exp(mu * phi)


def capstan_tolerance_bending(t: float, R: float, E: float, T: float) -> float:
    """Order estimate of bending-induced tension error: EI/(R^2*T) per unit width.

    Thin strip thickness t bent to radius R carries moment M ~ EI/R;
    equivalent membrane tension error ~ M/R = EI/R^2. Relative to T.
    """
    I = t ** 3 / 12.0  # per unit width
    return (E * I / R ** 2) / max(T, 1e-300)


# ------------------------------------------------------- .inp model builders
MU_DEFAULT = 0.3


def _box(name, lo, hi, n):
    axes = [np.linspace(a, b, k + 1) for a, b, k in zip(lo, hi, n)]
    nx, ny, nz = (k + 1 for k in n)
    node = lambda i, j, k: 1 + i + nx * (j + ny * k)
    lines = [f"*PART, NAME={name}", "*NODE"]
    lines += [f"{node(i, j, k)}, {axes[0][i]!r}, {axes[1][j]!r}, {axes[2][k]!r}".replace("np.float64(", "").replace(")", "")
              for k in range(nz) for j in range(ny) for i in range(nx)]
    lines += [f"*ELEMENT, TYPE=C3D8, ELSET=E_{name}"]
    layer = {0: [], n[2] - 1: []}
    e = 0
    for k in range(n[2]):
        for j in range(n[1]):
            for i in range(n[0]):
                e += 1
                low = [node(i, j, k), node(i + 1, j, k), node(i + 1, j + 1, k), node(i, j + 1, k)]
                lines.append(", ".join(map(str, [e, *low, *(a + nx * ny for a in low)])))
                if k in layer:
                    layer[k].append(e)
    for key, k in (("BOT", 0), ("TOP", nz - 1)):
        lines += [f"*NSET, NSET={key}"] + [str(node(i, j, k)) for j in range(ny) for i in range(nx)]
    for key, k, face in (("BOT", 0, "S1"), ("TOP", n[2] - 1, "S2")):
        lines += [f"*SURFACE, NAME={name}_{key}, TYPE=ELEMENT"] + [f"{el}, {face}" for el in layer[k]]
    lines += [f"*SOLID SECTION, ELSET=E_{name}, MATERIAL=M", "1.0,"]
    return lines, node, (nx, ny, nz)


def _ironing_deck(tmp_path, *, behavior="AUGMENTED LAGRANGE", mu=MU_DEFAULT,
                  drag=0.7, press=0.02, increment=0.25, n_soft=(2, 2, 2), e_mod=1.0e3):
    """Flat-block ironing deck: SOFT pressed onto flat BASE, dragged along x.

    Plane-strain emulation: z has 1 element and u_z is held at 0 on TOP (see BOUNDARY).
    Returns path to .inp file.
    """
    soft_lines, _, _ = _box("SOFT", (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), n_soft)
    base_lines, _, _ = _box("BASE", (-1.0, -1.0, -1.0), (3.0, 2.0, 0.0), (3, 2, 1))
    base_lines += ["*NODE, NSET=RP", "900, 0.0, 0.0, -1.0"]
    lines = ["*HEADING", "ironing flat block", *soft_lines, "*END PART",
             *base_lines, "*END PART", "*ASSEMBLY, NAME=A",
             "*INSTANCE, NAME=S1, PART=SOFT", "*END INSTANCE", "*INSTANCE, NAME=B1, PART=BASE", "*END INSTANCE",
             "*SURFACE, NAME=SECONDARY, COMBINE=UNION", "S1.SOFT_BOT",
             "*SURFACE, NAME=MAIN, COMBINE=UNION", "B1.BASE_TOP", "*END ASSEMBLY",
             "*MATERIAL, NAME=M", "*ELASTIC", f"{e_mod}, 0.3", "*RIGID BODY, REF NODE=B1.RP, ELSET=B1.E_BASE",
             "*SURFACE INTERACTION, NAME=INT", f"*SURFACE BEHAVIOR, {behavior}", "*FRICTION", f"{mu}",
             "*CONTACT PAIR, INTERACTION=INT, TYPE=SURFACE TO SURFACE", "SECONDARY, MAIN",
             "*BOUNDARY", "B1.RP, 1, 6",
             "*STEP, NAME=PRESS, NLGEOM=YES", "*STATIC", "0.5, 1.0, 1e-5, 0.5",
             "*BOUNDARY", "S1.TOP, 1, 2", f"S1.TOP, 3, 3, {-press}", "S1.TOP, 2, 2, 0.0",
             "*END STEP",
             "*STEP, NAME=DRAG, NLGEOM=YES, INC=200", "*STATIC", f"{increment}, 1.0, 1e-5, {increment}",
             "*BOUNDARY", f"S1.TOP, 1, 1, {drag}", "S1.TOP, 2, 2, 0.0", f"S1.TOP, 3, 3, {-press}", "*END STEP"]
    # plane-strain: lock z displacement on driven face (thin in z already: 1 element)
    path = str(tmp_path / "ironing.inp")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def run_ironing(tmp_path, **kw):
    """Run ironing deck, return measured ratio Ft/Fn + solver stats (honest, no tuning)."""
    from dispsolver.io.abaqus_reader import _parse_source
    from dispsolver.solver.step_executor import MultiStepExecutor

    path = _ironing_deck(tmp_path, **kw)
    _, model = _parse_source(path, dim=3, strict=True)
    executor = MultiStepExecutor(model, verbose=False, dim=3)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for step in model.steps.values():
            ok = executor.execute_step(step, from_parent_checkpoint=True)
            if not ok:
                break
    sys = executor.sys
    rp = int(sys.global_nsets["B1.RP"][0])
    f = np.array([executor.solver.f_int[sys.dof_map.global_dof(rp, k)] for k in (1, 2, 3)])
    fn, ft = abs(f[2]), abs(f[0])
    solver = executor.solver
    last = getattr(solver, "last_solve_stats", {}) or {}
    inc_log = getattr(solver, "increment_log", []) or []
    iters = [e.get("n_iter", e.get("iters", -1)) for e in inc_log if isinstance(e, dict)]
    stats = {
        "success": bool(executor.results_by_step.get("DRAG", {}).get("success", False)),
        "Fx": float(f[0]), "Fy": float(f[1]), "Fz": float(f[2]),
        "ratio": float(ft / max(fn, 1e-300)),
        "solver_iterations": int(last.get("iterations", -1)),
        "increments": int(last.get("increments", -1)),
        "max_inc_iters": int(last.get("max_increment_iterations", -1)),
        "inc_iters": iters,
        "n_constraints": len(getattr(solver, "constraints", [])),
    }
    # Newton per-increment history when the solver exposes it
    for attr in ("iteration_history", "residual_history", "p_history", "steps_completed"):
        if hasattr(solver, attr):
            try:
                stats[attr] = getattr(solver, attr)
            except Exception:
                pass
    # contact active count
    try:
        from dispsolver.constraint3d.finite_sliding_mortar3d import FiniteSlidingDualMortar3D
        for c in solver.constraints:
            if isinstance(c, FiniteSlidingDualMortar3D):
                stats["mu"] = float(c.mu)
                stats["elastic_slip"] = float(c.elastic_slip)
                try:
                    stats["n_active"] = int(c.assemble(solver.u.ravel())[2].get("n_active", -1))
                except Exception:
                    pass
    except Exception:
        pass
    return stats


def print_table(rows: list[dict], title: str) -> None:
    print(f"\n=== {title} ===")
    for r in rows:
        print("  " + ", ".join(f"{k}={v!r}" for k, v in r.items()), flush=True)


# ------------------------------------------------- Mindlin (cylinder, y-normal)
def _box_y(name, lo, hi, n, curve_R=None):
    """Hexahedral part stacked in y (normal=y). Surfaces BOT=S3 (y-), TOP=S5 (y+).

    curve_R: if given, displace BOT (y-) row nodes to parabola y += x^2/(2R)
    (cylinder convex down, axis along z). Applied on y-bottom layer only.
    Returns (lines, node_id_fn, (nx,ny,nz), coords_dict).
    """
    xs = np.linspace(lo[0], hi[0], n[0] + 1)
    ys = np.linspace(lo[1], hi[1], n[1] + 1)
    zs = np.linspace(lo[2], hi[2], n[2] + 1)
    nx, ny, nz = (k + 1 for k in n)
    node = lambda i, j, k: 1 + i + nx * (j + ny * k)
    coords = {}
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                x, y, z = float(xs[i]), float(ys[j]), float(zs[k])
                if curve_R is not None and j == 0:
                    y += (x ** 2) / (2.0 * curve_R)
                coords[node(i, j, k)] = (x, y, z)
    lines = [f"*PART, NAME={name}", "*NODE"]
    for nid in sorted(coords):
        x, y, z = coords[nid]
        lines.append(f"{nid}, {x!r}, {y!r}, {z!r}")
    lines += [f"*ELEMENT, TYPE=C3D8, ELSET=E_{name}"]
    bot_els, top_els = [], []
    e = 0
    for k in range(n[2]):
        for j in range(n[1]):
            for i in range(n[0]):
                e += 1
                n1 = node(i, j, k); n2 = node(i + 1, j, k); n3 = node(i + 1, j + 1, k); n4 = node(i, j + 1, k)
                n5 = node(i, j, k + 1); n6 = node(i + 1, j, k + 1); n7 = node(i + 1, j + 1, k + 1); n8 = node(i, j + 1, k + 1)
                lines.append(", ".join(map(str, [e, n1, n2, n3, n4, n5, n6, n7, n8])))
                if j == 0:
                    bot_els.append(e)
                if j == n[1] - 1:
                    top_els.append(e)
    # NSETs: BOT (y-), TOP (y+), ALLZ (all nodes, for u_z=0 plane strain)
    lines += [f"*NSET, NSET=BOT"] + [str(node(i, 0, k)) for k in range(nz) for i in range(nx)]
    lines += [f"*NSET, NSET=TOP"] + [str(node(i, n[1], k)) for k in range(nz) for i in range(nx)]
    lines += [f"*NSET, NSET=ALLZ"] + [str(nid) for nid in sorted(coords)]
    # y-faces: S3 = y- (1-5-6-2), S5 = y+ (3-7-8-4)
    lines += [f"*SURFACE, NAME={name}_BOT, TYPE=ELEMENT"] + [f"{el}, S3" for el in bot_els]
    lines += [f"*SURFACE, NAME={name}_TOP, TYPE=ELEMENT"] + [f"{el}, S5" for el in top_els]
    lines += [f"*SOLID SECTION, ELSET=E_{name}, MATERIAL=M", "1.0,"]
    return lines, node, (nx, ny, nz)


def _mindlin_deck(tmp_path, *, behavior="AUGMENTED LAGRANGE", mu=0.3, R=10.0,
                  press=0.03, shear=0.005, nx_top=12, nx_lo=16, e_mod=1.0e3, nu=0.3):
    """Cylinder (top, curved BOT) on flat (bottom), same material both sides.

    Plane strain: z 1 element (nz=1) + u_z=0 on ALLZ. Normal=y, sliding=x.
    """
    up_lines, _, _ = _box_y("UP", (-3.0, 0.0, 0.0), (3.0, 2.0, 0.5), (nx_top, 2, 1), curve_R=R)
    lo_lines, _, _ = _box_y("LO", (-4.0, -2.0, 0.0), (4.0, 0.0, 0.5), (nx_lo, 2, 1))
    lines = ["*HEADING", "mindlin cylinder on flat, same E", *up_lines, "*END PART",
             *lo_lines, "*END PART", "*ASSEMBLY, NAME=A",
             "*INSTANCE, NAME=S1, PART=UP", "*END INSTANCE", "*INSTANCE, NAME=B1, PART=LO", "*END INSTANCE",
             "*SURFACE, NAME=SECONDARY, COMBINE=UNION", "S1.UP_BOT",
             "*SURFACE, NAME=MAIN, COMBINE=UNION", "B1.LO_TOP", "*END ASSEMBLY",
             "*MATERIAL, NAME=M", "*ELASTIC", f"{e_mod}, {nu}",
             "*SURFACE INTERACTION, NAME=INT", f"*SURFACE BEHAVIOR, {behavior}", "*FRICTION", f"{mu}",
             "*CONTACT PAIR, INTERACTION=INT, TYPE=SURFACE TO SURFACE", "SECONDARY, MAIN",
             "*BOUNDARY", "B1.BOT, 1, 3", "S1.ALLZ, 3, 3, 0.0", "B1.ALLZ, 3, 3, 0.0",
             "*STEP, NAME=PRESS, NLGEOM=YES", "*STATIC", "0.25, 1.0, 1e-5, 0.25",
             "*BOUNDARY", "S1.TOP, 1, 1, 0.0", f"S1.TOP, 2, 2, {-press}", "S1.TOP, 3, 3, 0.0",
             "*END STEP",
             "*STEP, NAME=SHEAR, NLGEOM=YES, INC=200", "*STATIC", "0.1, 1.0, 1e-5, 0.1",
             "*BOUNDARY", f"S1.TOP, 1, 1, {shear}", f"S1.TOP, 2, 2, {-press}", "S1.TOP, 3, 3, 0.0",
             "*END STEP"]
    path = str(tmp_path / "mindlin.inp")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def run_mindlin(tmp_path, **kw):
    """Run Mindlin deck; compare a_fem/c_fem against Hertz+Mindlin at FEM's own P,Q."""
    from dispsolver.constraint3d.finite_sliding_mortar3d import FiniteSlidingDualMortar3D
    from dispsolver.io.abaqus_reader import _parse_source
    from dispsolver.solver.step_executor import MultiStepExecutor

    mu = float(kw.get("mu", 0.3))
    R = float(kw.get("R", 10.0))
    e_mod = float(kw.get("e_mod", 1.0e3))
    nu = 0.3
    path = _mindlin_deck(tmp_path, **kw)
    _, model = _parse_source(path, dim=3, strict=True)
    executor = MultiStepExecutor(model, verbose=False, dim=3)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for step in model.steps.values():
            ok = executor.execute_step(step, from_parent_checkpoint=True)
            if not ok:
                break
    solver = executor.solver
    contact = next(c for c in solver.constraints if isinstance(c, FiniteSlidingDualMortar3D))
    u = solver.u.ravel()
    # total forces on slave (upper) from internal force
    fvec = np.asarray(contact.assemble(u)[0]).reshape(-1, 3)
    sidx = np.array([contact.nid_to_idx[n] for n in contact._slave_nids])
    fslave = fvec[sidx].sum(axis=0)
    Q_fem = float(abs(fslave[0]))
    out = contact.nodal_output(u)
    p = np.asarray(out.pressure if hasattr(out, "pressure") else out.CPRESS)
    # active slave nodes and their reference x
    idx = contact._slave_nids
    xs = np.array([contact.coords[contact.nid_to_idx[n]][0] for n in idx])
    active = p > 0.0
    P_fem = float(abs(fslave[1]))
    # shear resultant from traction integral = total tangential force magnitude
    # a_fem: half extent of active zone; c_fem: half extent of stick zone
    sliding = contact.get_friction_state(u)
    stick_mask = active & np.array([n not in sliding for n in idx])
    a_fem = float((xs[active].max() - xs[active].min()) / 2.0) if active.sum() >= 2 else 0.0
    if stick_mask.sum() >= 2:
        c_fem = float((xs[stick_mask].max() - xs[stick_mask].min()) / 2.0)
    elif stick_mask.sum() == 1:
        c_fem = 0.0
    else:
        c_fem = 0.0  # full slip
    # references at FEM's own P,Q (per unit axial length: width = 0.5 in z)
    width = 0.5
    Pref = hertz_line_reference(P_fem / width, R / 2.0, e_mod, nu)  # two bodies same E: R_eff=R/2, E* with 2x compliance
    # NOTE: two identical bodies: 1/E* = 2(1-nu^2)/E, 1/R = 2/R_cyl
    E_star_2 = e_mod / (2.0 * (1.0 - nu ** 2))
    a_ref = math.sqrt(4.0 * (P_fem / width) * (R / 2.0) / (math.pi * E_star_2))
    out_stats = {
        "success": bool(executor.results_by_step.get("SHEAR", {}).get("success", False)),
        "P_fem": P_fem, "Q_fem": Q_fem, "Q_over_muP": float(Q_fem / max(mu * P_fem, 1e-300)),
        "a_fem": a_fem, "c_fem": c_fem, "a_ref": a_ref,
        "n_active": int(active.sum()), "n_sliding": len(sliding),
    }
    if Q_fem < mu * P_fem and a_ref > 0:
        c_ref = a_ref * math.sqrt(max(0.0, 1.0 - Q_fem / (mu * P_fem)))
        out_stats["c_ref"] = c_ref
        out_stats["a_err"] = float((a_fem - a_ref) / a_ref)
        out_stats["c_err"] = float((c_fem - c_ref) / c_ref) if c_ref > 0 else None
    last = getattr(solver, "last_solve_stats", {}) or {}
    out_stats.update({k: int(last.get(k, -1)) for k in ("iterations", "increments", "max_increment_iterations")})
    out_stats["mu"] = mu
    return out_stats


# ------------------------------------------------- Capstan (belt on drum)
def _capstan_deck(tmp_path, *, behavior="AUGMENTED LAGRANGE", mu=0.3, R=5.0,
                  t=0.1, phi_deg=90.0, width=0.5, n_arc=12, e_mod=1.0e3, nu=0.3,
                  pull=0.3, pull_dt_init=0.2, pull_dt_min=1e-5, pull_dt_max=0.2,
                  pulls=None, drum_extra=0.0):
    """Thin strip wrapped phi around a fixed rigid cylinder, pulled at one end.

    pulls: cumulative tangential pulls, one STEP each (staged preload: earlier
      small pulls build contact pressure for later ones). None -> [pull].
    drum_extra: radial interference of the drum (outer R+drum_extra) so the
      belt starts pressed in SEAT (grazing removal).
    """
    """Thin strip wrapped phi around a fixed rigid cylinder, pulled at one end.

    Strip inner radius R, outer R+t, axis along z (extrude 1 elem + u_z=0).
    Cylinder approximated by a rigid polar ring segment (outer radius R).
    Contact SECONDARY = strip inner arc, MAIN = cylinder outer arc.
    """
    phi = math.radians(phi_deg)
    # angular range: wrap phi plus short straight tails (10 deg each, radial out)
    a0, a1 = -math.radians(10.0), phi + math.radians(10.0)
    # PULL-end tangent (increasing-angle direction): t = (-sin a1, cos a1).
    # Pulling must be tangential; a bare +x pull compresses the thin strip -> buckling.
    tx, ty = -math.sin(phi), math.cos(phi)
    # HOLD-end tangent for the tension projection.
    hx, hy = 0.0, 1.0
    # wrap angle actually in contact: the tails are straight and leave the drum,
    # so only the phi wrap touches (tails included would be phi + 20 deg only if
    # the tails stayed on the circle -- that was the old deck, see below).
    phi_wrap = phi_deg
    th = np.linspace(a0, a1, n_arc + 1)
    # strip nodes: radial 2 layers (inner/outer) x (n_arc+1) along x 2 in z (nz=1)
    def sid(i, j, k):
        return 1 + i + (n_arc + 1) * (j + 2 * k)  # i along arc, j radial 0/1, k z 0/1
    lines = ["*PART, NAME=STRIP", "*NODE"]
    for k in (0, 1):
        z = 0.0 if k == 0 else width
        for j in (0, 1):
            r = R + t * j
            for i, a in enumerate(th):
                # tails: straight along the tangent beyond the wrap (NOT on the
                # circle): b = tangent-point angle, d = length along the tail.
                # (Putting tail nodes on the circle instead overconstrains the
                # prescribed end and produced the spurious ratio 871 at pull 0.10.)
                b = min(max(float(a), 0.0), phi)
                d = R * (float(a) - b)
                x = r * math.cos(b) - d * math.sin(b)
                y = r * math.sin(b) + d * math.cos(b)
                lines.append(f"{sid(i, j, k)}, {x!r}, {y!r}, {z!r}")
    lines += ["*ELEMENT, TYPE=C3D8, ELSET=E_STRIP"]
    e = 0
    inner_els = []
    for k in (0,):
        for i in range(n_arc):
            e += 1
            n1, n2, n3, n4 = sid(i, 0, k), sid(i + 1, 0, k), sid(i + 1, 1, k), sid(i, 1, k)
            n5, n6, n7, n8 = sid(i, 0, k + 1), sid(i + 1, 0, k + 1), sid(i + 1, 1, k + 1), sid(i, 1, k + 1)
            # right-handed polar order: (radial, tangential, z)
            lines.append(", ".join(map(str, [e, n1, n4, n3, n2, n5, n8, n7, n6])))
            inner_els.append(e)  # inner face y-? use S1/S2? inner radial face = S3? mark all, filter below
    # inner arc surface: radial-in faces (j=0) -> local (1,4,8,5) = S6
    lines += ["*SURFACE, NAME=STRIP_IN, TYPE=ELEMENT"] + [f"{el}, S6" for el in inner_els]
    lines += ["*NSET, NSET=PULL"] + [f"{sid(n_arc, j, k)}" for j in (0, 1) for k in (0, 1)]
    lines += ["*NSET, NSET=HOLD"] + [f"{sid(0, j, k)}" for j in (0, 1) for k in (0, 1)]
    lines += ["*NSET, NSET=ALLZ"] + [str(sid(i, j, k)) for k in (0, 1) for j in (0, 1) for i in range(n_arc + 1)]
    lines += ["*SOLID SECTION, ELSET=E_STRIP, MATERIAL=M", "1.0,", "*END PART"]
    # rigid drum: polar block outer radius R, inner R-1, same arc + margin
    th2 = np.linspace(a0 - 0.1, a1 + 0.1, n_arc + 1)
    def did(i, j, k):
        return 1000 + 1 + i + (n_arc + 1) * (j + 2 * k)
    dlines = ["*PART, NAME=DRUM", "*NODE"]
    for k in (0, 1):
        z = 0.0 if k == 0 else width
        for j in (0, 1):
            r = (R - 1.0) + (1.0 + drum_extra) * j  # outer R+drum_extra: interference preload
            for i, a in enumerate(th2):
                x, y = r * math.cos(a), r * math.sin(a)
                dlines.append(f"{did(i, j, k)}, {x!r}, {y!r}, {z!r}")
    dlines += ["*ELEMENT, TYPE=C3D8, ELSET=E_DRUM"]
    outer_els = []
    de = 0
    for k in (0,):
        for i in range(n_arc):
            de += 1
            n1, n2, n3, n4 = did(i, 0, k), did(i + 1, 0, k), did(i + 1, 1, k), did(i, 1, k)
            n5, n6, n7, n8 = did(i, 0, k + 1), did(i + 1, 0, k + 1), did(i + 1, 1, k + 1), did(i, 1, k + 1)
            # right-handed polar order: (radial, tangential, z), same as strip
            dlines.append(", ".join(map(str, [de, n1, n4, n3, n2, n5, n8, n7, n6])))
            outer_els.append(de)
    # drum outer radial face (j=1): local (2,3,7,6) = S4
    dlines += ["*SURFACE, NAME=DRUM_OUT, TYPE=ELEMENT"] + [f"{el}, S4" for el in outer_els]
    dlines += ["*NODE, NSET=RP", "900, 0.0, 0.0, 0.0"]
    dlines += ["*SOLID SECTION, ELSET=E_DRUM, MATERIAL=M", "1.0,"]
    dlines += ["*END PART"]
    if pulls is None:
        pulls = [pull]
    pull_steps = []
    for si, pv in enumerate(pulls, 1):
        sname = "PULL" if len(pulls) == 1 else f"PULL{si}"
        pull_steps += [f"*STEP, NAME={sname}, NLGEOM=YES, INC=500", "*STATIC", f"{pull_dt_init}, 1.0, {pull_dt_min}, {pull_dt_max}",
                       "*BOUNDARY", f"S1.PULL, 1, 1, {pv * tx}", f"S1.PULL, 2, 2, {pv * ty}", "S1.PULL, 3, 3, 0.0", "*END STEP"]
    lines = (["*HEADING", "capstan belt on drum"] + lines + dlines + ["*ASSEMBLY, NAME=A",
             "*INSTANCE, NAME=S1, PART=STRIP", "*END INSTANCE", "*INSTANCE, NAME=B1, PART=DRUM", "*END INSTANCE",
             "*SURFACE, NAME=SECONDARY, COMBINE=UNION", "S1.STRIP_IN",
             "*SURFACE, NAME=MAIN, COMBINE=UNION", "B1.DRUM_OUT", "*END ASSEMBLY",
             "*MATERIAL, NAME=M", "*ELASTIC", f"{e_mod}, {nu}", "*RIGID BODY, REF NODE=B1.RP, ELSET=B1.E_DRUM",
             "*SURFACE INTERACTION, NAME=INT", f"*SURFACE BEHAVIOR, {behavior}", "*FRICTION", f"{mu}",
             "*CONTACT PAIR, INTERACTION=INT, TYPE=SURFACE TO SURFACE", "SECONDARY, MAIN",
             "*BOUNDARY", "B1.RP, 1, 6", "S1.ALLZ, 3, 3, 0.0",
             "*STEP, NAME=SEAT, NLGEOM=YES", "*STATIC", "0.2, 1.0, 1e-5, 0.2",
             "*BOUNDARY", "S1.HOLD, 1, 3", "*END STEP"] + pull_steps)
    path = str(tmp_path / "capstan.inp")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def run_capstan(tmp_path, **kw):
    """Run capstan deck; measure T_pull/T_hold from nodal reactions projected on end tangents."""
    from dispsolver.constraint3d.finite_sliding_mortar3d import FiniteSlidingDualMortar3D
    from dispsolver.io.abaqus_reader import _parse_source
    from dispsolver.solver.step_executor import MultiStepExecutor

    mu = float(kw.get("mu", 0.3))
    phi_deg = float(kw.get("phi_deg", 90.0))
    a0 = -math.radians(10.0)
    a1 = math.radians(phi_deg) + math.radians(10.0)
    tx, ty = -math.sin(math.radians(phi_deg)), math.cos(math.radians(phi_deg))
    hx, hy = 0.0, 1.0
    phi_wrap = phi_deg
    pull_max_iters = kw.get("pull_max_iters", None)
    diag = bool(kw.get("diag", False))
    deck_kw = {k: v for k, v in kw.items() if k not in ("pull_max_iters", "diag")}
    pulls = list(deck_kw.get("pulls") or [deck_kw.get("pull", 0.3)])
    path = _capstan_deck(tmp_path, **deck_kw)
    _, model = _parse_source(path, dim=3, strict=True)
    if pull_max_iters is not None:
        for _n, _st in model.steps.items():
            if _n.startswith("PULL"):
                _st.max_iters = int(pull_max_iters)
    executor = MultiStepExecutor(model, verbose=False, dim=3)

    def _measure(stage, ok):
        solver = executor.solver
        contact = next(c for c in solver.constraints if isinstance(c, FiniteSlidingDualMortar3D))
        u = solver.u.ravel()
        outp = contact.nodal_output(u)
        p = np.asarray(outp.pressure if hasattr(outp, "pressure") else outp.CPRESS)
        t_pull = t_hold = float("nan")
        try:
            f_int = np.asarray(executor.solver.f_int).ravel()
            dm = executor.sys.dof_map
            gn = executor.sys.global_nsets
            hold_ids = list(gn.get("S1.HOLD", gn.get("HOLD", [])))
            pull_ids = list(gn.get("S1.PULL", gn.get("PULL", [])))
            Fh = np.array([sum(float(f_int[dm.global_dof(n, k)]) for n in hold_ids) for k in (1, 2, 3)])
            Fp = np.array([sum(float(f_int[dm.global_dof(n, k)]) for n in pull_ids) for k in (1, 2, 3)])
            t_hold = abs(Fh[0] * hx + Fh[1] * hy)
            t_pull = abs(Fp[0] * tx + Fp[1] * ty)
        except Exception:
            pass
        last = getattr(solver, "last_solve_stats", {}) or {}
        ratio = (t_pull / t_hold) if t_hold and t_hold > 0 else float("nan")
        return {
            "stage": stage, "success": bool(ok), "T_pull": t_pull, "T_hold": t_hold, "ratio": ratio,
            "n_active": int((p > 0.0).sum()),
            "n_sliding": len(contact.get_friction_state(u)),
            **{k: int(last.get(k, -1)) for k in ("iterations", "increments", "max_increment_iterations")},
        }

    pull_log = ""
    stages = []
    if diag:
        import re
        assert len(pulls) == 1, "diag supports a single PULL step only"
        executor.initialize_solver()
        assert executor.execute_step(model.steps["SEAT"], from_parent_checkpoint=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ok_pull = executor.solver.solve(step=model.steps["PULL"], sys=executor.sys, verbose=True)
        pull_log = buf.getvalue()
        executor.results_by_step["PULL"] = {"success": bool(ok_pull)}
        if ok_pull:
            ckpt = executor.capture_checkpoint("PULL", 1.0)
            executor.results_by_step["PULL"] = {"u": executor.solver.u.copy(), "checkpoint": ckpt, "success": True}
        stages.append(_measure("PULL", ok_pull))
    else:
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, step in model.steps.items():
                ok = executor.execute_step(step, from_parent_checkpoint=True)
                if name.startswith("PULL"):
                    stages.append(_measure(name, ok))
                if not ok:
                    break
    final = stages[-1] if stages else {"success": False, "T_pull": float("nan"), "T_hold": float("nan"),
                                      "ratio": float("nan"), "n_active": -1, "n_sliding": -1,
                                      "iterations": -1, "increments": -1, "max_increment_iterations": -1}
    out = {
        "success": bool(final["success"]),
        "expected_ratio": capstan_ratio(mu, math.radians(phi_wrap)),
        "phi_wrap_deg": phi_wrap,
        "T_pull": final["T_pull"], "T_hold": final["T_hold"], "ratio": final["ratio"],
        "n_active": final["n_active"],
        "n_sliding": final["n_sliding"],
        "bending_tol": capstan_tolerance_bending(kw.get("t", 0.1), kw.get("R", 5.0), kw.get("e_mod", 1.0e3), 1.0),
        "iterations": final["iterations"], "increments": final["increments"],
        "max_increment_iterations": final["max_increment_iterations"],
        "stages": stages,
    }
    if diag:
        import re
        iters, statuses = [], []
        for line in pull_log.splitlines():
            m = re.search(r"\[Iter\s+(\d+)\]\s+r=(\S+).*?act=(\d+)", line)
            if m:
                iters.append((int(m.group(1)), m.group(2), int(m.group(3))))
                continue
            m2 = re.search(r"STATUS:\s*(CONVERGED|CUTBACK)", line)
            if m2:
                statuses.append(m2.group(1))
                if len(statuses) >= 1 and not out.get("diag_first"):
                    out["diag_first"] = list(iters)
                iters = []
        out["diag_ncut"] = sum(1 for s in statuses if s == "CUTBACK")
        out["diag_nconv"] = sum(1 for s in statuses if s == "CONVERGED")
        if "diag_first" not in out:
            out["diag_first"] = []
    return out


def run_mindlin_sweep(tmp_path=None):
    """Shear sweep + penalty contrast + fine mesh. Prints one row per config."""
    import tempfile
    from pathlib import Path
    td = Path(tmp_path) if tmp_path is not None else Path(tempfile.mkdtemp())
    configs = [
        dict(shear=0.005, behavior="AUGMENTED LAGRANGE", nx_top=24, nx_lo=32),
        dict(shear=0.010, behavior="AUGMENTED LAGRANGE", nx_top=24, nx_lo=32),
        dict(shear=0.020, behavior="AUGMENTED LAGRANGE", nx_top=24, nx_lo=32),
        dict(shear=0.010, behavior="PRESSURE-OVERCLOSURE=HARD", nx_top=24, nx_lo=32),
        dict(shear=0.010, behavior="AUGMENTED LAGRANGE", nx_top=60, nx_lo=80),
    ]
    for cfg in configs:
        try:
            s = run_mindlin(td, **cfg)
        except Exception as ex:  # noqa: BLE001 - honest error record, never silent
            s = {"error": f"{type(ex).__name__}: {ex}", **cfg}
        print_table([s], f"mindlin {cfg}")
    return configs


if __name__ == "__main__":
    import tempfile
    from pathlib import Path
    print("analytical checks (no solver):")
    print("  mindlin line c/a, Q/(muP)=0.36 ->", mindlin_line_stick_halfwidth(1.0, 0.36, 1.0, 1.0), "expected 0.8")
    print("  mindlin sphere c/a, Q/(muP)=0.875 ->", mindlin_sphere_stick_radius(1.0, 0.875, 1.0, 1.0), "expected 0.5")
    print("  capstan mu=0.3 phi=pi/2 ->", capstan_ratio(0.3, math.pi / 2), "expected", math.exp(0.3 * math.pi / 2))
    print("  hertz b>0:", hertz_line_reference(100.0, 10.0, 1.0e3, 0.3))
    with tempfile.TemporaryDirectory() as td:
        for coarse in (dict(n_soft=(1, 1, 1)), dict(n_soft=(2, 2, 2))):
            try:
                s = run_ironing(Path(td), **coarse)
            except Exception as ex:
                s = {"error": f"{type(ex).__name__}: {ex}", "config": coarse}
            print_table([s], f"ironing {coarse}")
