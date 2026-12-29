"""P5-1a T2 (seam S2): C3D8 subtracts the thermal strain at the material point.

docs/prd/P5-1a_prescribed_temperature_thermal_strain.md. Abaqus: eps_el = eps - eps_th - eps_pl
(Theory Guide), eps_th = alpha (theta - theta_I) for a constant alpha (Materials Guide, Thermal
Expansion). Unit cube, E = 200000, nu = 0.3, alpha = 1.5e-5, initial 20, step to 120 (dT = 100).
Closed-form expected values:
  * free expansion: u = alpha dT X, every stress component 0;
  * x held at both ends, y and z free: S11 = -E alpha dT = -300, S22 = S33 = 0.
Before T2 the free cube reported S = 750 = E alpha dT / (1 - 2 nu) (equivalent load, PRD §2.4).
"""
import numpy as np
import pytest

from dispsolver.io.abaqus_reader import execute_inp
from dispsolver.output.recovery3d import recover_3d_fields

E, NU, ALPHA, DT = 200000.0, 0.3, 1.5e-5, 100.0
CUBE = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
FREE = "1,1,3\n2,2,3\n4,1,1\n4,3,3\n5,1,2\n"                 # rigid-body motion only
X_HELD = "XLO,1,1\nXHI,1,1\n1,2,3\n4,3,3\n5,2,2\n"             # x held at both ends


def run(tmp_path, bcs, nlgeom):
    nodes = "".join(f"{i}, {x}., {y}., {z}.\n" for i, (x, y, z) in enumerate(CUBE, 1))
    text = (f"*HEADING\nt\n*NODE\n{nodes}*ELEMENT, TYPE=C3D8, ELSET=E\n1,1,2,3,4,5,6,7,8\n"
            "*NSET, NSET=ALLN, GENERATE\n1,8,1\n*NSET, NSET=XLO\n1,4,5,8\n*NSET, NSET=XHI\n2,3,6,7\n"
            "*SOLID SECTION, ELSET=E, MATERIAL=M\n1.,\n"
            f"*MATERIAL, NAME=M\n*ELASTIC\n{E}, {NU}\n*EXPANSION\n{ALPHA}\n"
            "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nALLN, 20.\n"
            f"*BOUNDARY\n{bcs}"
            f"*STEP, NAME=S1, NLGEOM={'YES' if nlgeom else 'NO'}\n*STATIC\n0.5, 1.0\n"
            f"*TEMPERATURE\nALLN, {20.0 + DT}\n*END STEP\n")
    path = tmp_path / "d.inp"
    path.write_text(text)
    out = execute_inp(str(path), verbose=False)
    assert out["converged"]
    solver = out["solver"]
    S = np.asarray(recover_3d_fields(solver, ["S"])["S"].data)
    return solver, S


@pytest.mark.parametrize("nlgeom", [False, True])
def test_free_expansion_has_no_stress(tmp_path, nlgeom):
    solver, S = run(tmp_path, FREE, nlgeom)
    row = solver.mesh.node_id_to_index()
    u7 = solver.dof_map.gather_translational(solver.u).reshape(-1, 3)[row[7]]
    np.testing.assert_allclose(u7, ALPHA * DT, rtol=1e-9)
    np.testing.assert_allclose(S, 0.0, atol=1e-8 * E * ALPHA * DT)


def test_bar_held_at_both_ends(tmp_path):
    _, S = run(tmp_path, X_HELD, False)
    np.testing.assert_allclose(S[:, 0], -E * ALPHA * DT, rtol=1e-9)
    np.testing.assert_allclose(S[:, 1:], 0.0, atol=1e-8 * E * ALPHA * DT)


def _fd_tangent_gap(small_strain, eps_th):
    """|K - dF/du| / |dF/du| of the C3D8 kernel on a distorted element turned 0.5 rad (seam S5)."""
    from dispsolver.element3d.c3d8_corotational_numba import (
        compute_c3d8_corotational_element_umat_numba as kernel)
    from dispsolver.material3d.numba_materials import MAT_LINEAR_ELASTIC

    rng = np.random.default_rng(0)
    X = np.array(CUBE, float) + 0.1 * rng.standard_normal((8, 3))
    c, s = np.cos(0.5), np.sin(0.5)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    u = (X @ rot.T - X).ravel() + 0.01 * rng.standard_normal(24)
    props, sdvs = np.array([E, NU]), np.zeros((8, 0))

    def force(v):
        return kernel(X, v, MAT_LINEAR_ELASTIC, props, sdvs, 1.0,
                      small_strain=small_strain, eps_th=eps_th)[0]

    K = kernel(X, u, MAT_LINEAR_ELASTIC, props, sdvs, 1.0,
               small_strain=small_strain, eps_th=eps_th)[1]
    h = 1e-7
    K_fd = np.column_stack([(force(u + h * e) - force(u - h * e)) / (2 * h) for e in np.eye(24)])
    return np.linalg.norm(K - K_fd) / np.linalg.norm(K_fd)


def test_thermal_strain_keeps_the_small_strain_tangent_exact():
    assert _fd_tangent_gap(True, ALPHA * DT) < 1e-7


def test_thermal_strain_does_not_widen_the_nlgeom_tangent_gap():
    # The co-rotational NLGEOM tangent is not the exact Jacobian even without temperature
    # (measured 2.3e-2 here on 2026-12-22: the rotation's derivative is left out). The thermal
    # strain is constant in u, so it must not make that gap any wider (measured 1.9e-2).
    assert _fd_tangent_gap(False, ALPHA * DT) <= 1.05 * _fd_tangent_gap(False, 0.0)


@pytest.mark.parametrize("material", [
    "*HYPERELASTIC, NEO HOOKE\n0.5, 0.01\n",
    f"*ELASTIC\n{E}, {NU}\n*PLASTIC\n250., 0.\n",
])
def test_expansion_with_a_material_not_yet_split_is_refused(tmp_path, material):
    # Hyperelastic (J_el = J/(1+eps_th)^3) and plastic (eps_el = eps - eps_th - eps_pl) are slice T4.
    # Until then *EXPANSION with a temperature field on them stops instead of running unchecked.
    nodes = "".join(f"{i}, {x}., {y}., {z}.\n" for i, (x, y, z) in enumerate(CUBE, 1))
    text = (f"*HEADING\nt\n*NODE\n{nodes}*ELEMENT, TYPE=C3D8, ELSET=E\n1,1,2,3,4,5,6,7,8\n"
            "*NSET, NSET=ALLN, GENERATE\n1,8,1\n*SOLID SECTION, ELSET=E, MATERIAL=M\n1.,\n"
            f"*MATERIAL, NAME=M\n{material}*EXPANSION\n{ALPHA}\n"
            "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nALLN, 20.\n"
            f"*BOUNDARY\n{FREE}*STEP, NAME=S1\n*STATIC\n0.5, 1.0\n"
            f"*TEMPERATURE\nALLN, {20.0 + DT}\n*END STEP\n")
    path = tmp_path / "d.inp"
    path.write_text(text)
    with pytest.raises(NotImplementedError, match="EXPANSION"):
        execute_inp(str(path), verbose=False)


# Abaqus 2024 reference, local run 2026-12-22 (one C3D8 free, one held in x, NLGEOM=YES,
# E = 200000, nu = 0.3, alpha = 1e-3, 0 -> 100 deg, so alpha dT = 0.1):
#   free:  U at (1,1,1) = 0.10517604 = exp(0.1) - 1, LE = THE = 0.1, S = 0
#   held:  S11 = -20000, S22 = S33 = 0, lateral U = 0.13883997 = exp(0.13) - 1
# Abaqus subtracts THE additively from the log strain LE.
ABQ_ALPHA, ABQ_DT = 1.0e-3, 100.0


def _run_abaqus_pair(tmp_path):
    held = [(x + 2.0, y, z) for x, y, z in CUBE]
    nodes = "".join(f"{i}, {x}, {y}, {z}\n" for i, (x, y, z) in enumerate(CUBE + held, 1))
    text = (f"*HEADING\nt\n*NODE\n{nodes}"
            "*ELEMENT, TYPE=C3D8, ELSET=EFREE\n1,1,2,3,4,5,6,7,8\n"
            "*ELEMENT, TYPE=C3D8, ELSET=EHELD\n2,9,10,11,12,13,14,15,16\n"
            "*NSET, NSET=ALLN, GENERATE\n1,16,1\n*NSET, NSET=XLO\n9,12,13,16\n*NSET, NSET=XHI\n10,11,14,15\n"
            "*SOLID SECTION, ELSET=EFREE, MATERIAL=M\n1.,\n*SOLID SECTION, ELSET=EHELD, MATERIAL=M\n1.,\n"
            f"*MATERIAL, NAME=M\n*ELASTIC\n{E}, {NU}\n*EXPANSION\n{ABQ_ALPHA}\n"
            "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nALLN, 0.\n"
            f"*BOUNDARY\n{FREE}XLO,1,1\nXHI,1,1\n9,2,3\n12,3,3\n13,2,2\n"
            f"*STEP, NLGEOM=YES\n*STATIC\n0.1, 1.0\n*TEMPERATURE\nALLN, {ABQ_DT}\n*END STEP\n")
    path = tmp_path / "d.inp"
    path.write_text(text)
    out = execute_inp(str(path), verbose=False)
    assert out["converged"]
    solver = out["solver"]
    row = solver.mesh.node_id_to_index()
    U = solver.dof_map.gather_translational(solver.u).reshape(-1, 3)
    S = np.asarray(recover_3d_fields(solver, ["S"])["S"].data)
    return U[row[7]], U[row[15]], S


def test_large_thermal_strain_stress_matches_abaqus(tmp_path):
    _, _, S = _run_abaqus_pair(tmp_path)
    np.testing.assert_allclose(S[0], 0.0, atol=1e-6 * E * ABQ_ALPHA * ABQ_DT)
    np.testing.assert_allclose(S[1], [-20000.0, 0, 0, 0, 0, 0], atol=1e-6 * 20000.0)


@pytest.mark.xfail(strict=True, reason=(
    "C3D8 NLGEOM kernel measures strain as stretch - 1, Abaqus as log strain: measured 2026-12-22 "
    "U = 0.1 / 0.13 against Abaqus 0.10518 / 0.13884. Same gap in plain mechanical large strain; "
    "kernel strain measure is a separate item, not the thermal split"))
def test_large_thermal_strain_displacement_matches_abaqus(tmp_path):
    u_free, u_held, _ = _run_abaqus_pair(tmp_path)
    np.testing.assert_allclose(u_free, 0.10517604, rtol=1e-6)
    np.testing.assert_allclose(u_held[1:], 0.13883997, rtol=1e-6)
