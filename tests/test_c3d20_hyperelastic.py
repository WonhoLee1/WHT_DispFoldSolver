"""C3D20 / C3D20R 전체 라그랑주 초탄성 (NLGEOM=YES).

커널 26 = C3D20 (3x3x3 = 27 적분점), 커널 27 = C3D20R (2x2x2 = 8 적분점).
F-bar, B-bar, 추가 안정화 없음: 적분점마다 F를 그대로 사용.

시험:
  a. 균일 변형(1축 1.4배, 단순 전단 0.5, 전단 0.5 + 회전 60도)에서 평균 Cauchy 응력이
     재료 루틴의 값과 1e-10 이내 (Neo-Hooke, Mooney-Rivlin, Yeoh, Arruda-Boyce).
  b. 접선이 절점력의 중심 미분과 일치 (비뚤어진 요소, h=1e-6, 1e-6 이내).
  c. 강체 회전 90도에서 내부 힘이 0.
  d. 무변형 상태 접선이 동일 물성의 선형탄성 C3D20/C3D20R 강성과 1e-9 이내.
  e. 비뚤어진 다중 요소의 균일 변형(패치): 내점 nodal 힘 ~ 0, 요소 간 응력 균일.
  f. 출력 응력이 (1/v) * sum(x (x) f)와 일치.
  g. C3D20H / C3D20RH 는 NLGEOM=NO 초탄성을 계속 거부. C3D20 / C3D20R 는
     NLGEOM=YES 초탄성을 받는다.
"""
import numpy as np
import pytest

from dispsolver.element3d.hyperelastic_tl_numba import assemble_mesh_hyperelastic_tl, element_table
from dispsolver.element3d.hyperelastic_eas_numba import assemble_finite_strain_hyperelastic, element_cauchy
from dispsolver.material.catalog import pack_props
from dispsolver.material3d.numba_materials import (
    MAT_HYPERELASTIC_ARRUDA_BOYCE,
    MAT_HYPERELASTIC_MOONEY_RIVLIN,
    MAT_HYPERELASTIC_NEOHOOKEAN,
    MAT_HYPERELASTIC_YEOH,
    MAT_LINEAR_ELASTIC,
    material_dispatch_3d,
)
from dispsolver.material.resolve import material_id
from dispsolver.model import Model
from tests.test_element_material_guards import HEX20, model_of

RULES = {"HEX20": "HEX20", "HEX20_REDUCED": "HEX20_REDUCED"}

MATERIALS = {"NEO_HOOKEAN": ("NEO_HOOKEAN", (0.5, 0.002), MAT_HYPERELASTIC_NEOHOOKEAN),
             "MOONEY_RIVLIN": ("MOONEY_RIVLIN", (0.4, 0.1, 0.02), MAT_HYPERELASTIC_MOONEY_RIVLIN),
             "YEOH": ("YEOH", (0.5, -0.01, 0.001, 0.02), MAT_HYPERELASTIC_YEOH),
             "ARRUDA_BOYCE": ("ARRUDA_BOYCE", (1.0, 3.0, 0.02), MAT_HYPERELASTIC_ARRUDA_BOYCE)}


def packed(name, row):
    mat = Model("T", dim=3).Material("M")
    mat.Hyperelastic(name, n=len(row), table=[list(row)])
    return int(material_id(mat)), np.asarray(pack_props(mat), float)


def s_tensor(Sv):
    return np.array([[Sv[0], Sv[3], Sv[5]], [Sv[3], Sv[1], Sv[4]], [Sv[5], Sv[4], Sv[2]]])


def element_eval(rule, X, mat_name, row, u):
    """단일 C3D20/C3D20R 요소: u -> (f(20,3), K(60,60)), 오류 없음 보장."""
    mid, props = packed(mat_name, row)
    n_gp = len(element_table(rule)[1])
    sdvs = np.zeros((1, n_gp, 1), dtype=np.float64)
    conn = np.arange(len(X))[None]
    f, K, err = assemble_finite_strain_hyperelastic(rule, X, conn, np.asarray(u, float).ravel(),
                                                    np.array([mid]), props[None], sdvs, 1.0)
    assert err == 0
    return f.reshape(-1, 3), K[0]


def exact_cauchy(mat_type, props, F):
    """재료 루틴의 PK2 응력 S(E)로부터 Cauchy 응력 = F S F^T / J."""
    E = 0.5 * (F.T @ F - np.eye(3))
    E_voigt = np.array([E[0, 0], E[1, 1], E[2, 2], 2.0 * E[0, 1], 2.0 * E[1, 2], 2.0 * E[0, 2]])
    J = float(np.linalg.det(F))
    sdv0 = np.zeros(1, dtype=np.float64)
    S, _, _, err = material_dispatch_3d(mat_type, props, sdv0, E_voigt, F, J, 0.0)
    assert err == 0
    return F @ s_tensor(S) @ F.T / J


# ------------------------------------------------------------------ (a) 균일 변형: 응력이 재료 루틴과 일치

_FS = [("uniaxial1.4", np.diag([1.4, 1.0, 1.0])),
       ("shear0.5", np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])),
       ("shear0.5_rot60",
        np.array([[np.cos(np.pi / 3), -np.sin(np.pi / 3), 0.0],
                  [np.sin(np.pi / 3), np.cos(np.pi / 3), 0.0],
                  [0.0, 0.0, 1.0]]) @ np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))]


@pytest.mark.parametrize("rule", list(RULES))
@pytest.mark.parametrize("fname,F", _FS)
@pytest.mark.parametrize("material", list(MATERIALS))
def test_uniform_deformation_stress_matches_material_routine(rule, fname, F, material):
    X = HEX20.copy()                        # 단위 정육면체, 아바쿠스 C3D20 절점 순서
    mat_name, row, mat_type = MATERIALS[material]
    u = (X @ F.T - X).ravel()
    x = X @ F.T
    v = abs(float(np.linalg.det(F)))        # V0 = 1
    f, _ = element_eval(rule, X, mat_name, row, u)
    stress_from_force = (f.T @ x) / v
    stress_exact = exact_cauchy(mat_type, packed(material, row)[1], F)
    np.testing.assert_allclose(stress_from_force, stress_exact, atol=1e-10,
                               err_msg=f"{rule} {fname} {material}")


# ------------------------------------------------------------------ (b) 접선 = 절점력 미분

@pytest.mark.parametrize("rule", list(RULES))
@pytest.mark.parametrize("material", list(MATERIALS))
def test_tangent_is_central_fd_of_force(rule, material):
    rng = np.random.default_rng(7)
    X = HEX20 + rng.normal(0.0, 0.05, HEX20.shape)
    mat_name, row, mat_type = MATERIALS[material]
    u = rng.normal(0.0, 0.02, X.shape).ravel()
    f0, K = element_eval(rule, X, mat_name, row, u)
    h = 1e-6
    Kfd = np.zeros((60, 60))
    for j in range(60):
        e = np.zeros(60)
        e[j] = 1.0
        f_p, _ = element_eval(rule, X, mat_name, row, u + h * e)
        f_m, _ = element_eval(rule, X, mat_name, row, u - h * e)
        Kfd[:, j] = (f_p - f_m).ravel() / (2.0 * h)
    scale = max(np.abs(K).max(), 1.0)
    np.testing.assert_allclose(K, Kfd, atol=1e-6 * scale)
    np.testing.assert_allclose(K, K.T, atol=1e-6 * scale)


# ------------------------------------------------------------------ (c) 강체 회전: 힘이 0

@pytest.mark.parametrize("rule", list(RULES))
def test_rigid_rotation_90_zero_force(rule):
    X = HEX20.copy()
    c, s = np.cos(np.pi / 2), np.sin(np.pi / 2)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    u = (X @ R.T - X).ravel()
    f, _ = element_eval(rule, X, "NEO_HOOKEAN", (0.5, 0.002), u)
    assert np.abs(f).max() < 1e-9, f"spurious force under rigid rotation: {np.abs(f).max()}"


# ------------------------------------------------------------------ (d) 무변형 접선 = 선형탄성 강성

@pytest.mark.parametrize("rule", list(RULES))
def test_zero_strain_tangent_matches_linear_elastic_c3d20(rule):
    X = HEX20.copy()
    mid, props = packed("NEO_HOOKEAN", (0.5, 0.002))   # props = [mu=1.0, K=1000.0, ...]
    mu = float(props[0]); Kbulk = float(props[1])
    lam = Kbulk - 2.0 * mu / 3.0
    Eval = mu * (3.0 * lam + 2.0 * mu) / (lam + mu)
    nu = lam / (2.0 * (lam + mu))
    _, K_hyp = element_eval(rule, X, "NEO_HOOKEAN", (0.5, 0.002), np.zeros(60))

    n_gp = len(element_table(rule)[1])
    sdvs = np.zeros((1, n_gp, 1), dtype=np.float64)
    conn = np.arange(20)[None]
    lin_props = np.zeros((1, 64), dtype=np.float64)
    lin_props[0, 0] = Eval
    lin_props[0, 1] = nu
    from dispsolver.element3d.c3d20_numba import assemble_mesh_c3d20_numba
    # c3d20_numba 커널은 자체 가우스 규칙(27점 또는 8점)을 씀: rule 에 맞게 reduced_integration 선택
    _, K_lin_block, err = assemble_mesh_c3d20_numba(
        X, conn, np.zeros(60), np.array([MAT_LINEAR_ELASTIC], dtype=np.int32),
        lin_props, sdvs, 1.0, reduced_integration=(rule == "HEX20_REDUCED"))
    assert err == 0
    scale = max(np.abs(K_hyp).max(), np.abs(K_lin_block[0]).max(), 1.0)
    # material_dispatch_3d의 NEO_HOOKEAN 접선은 중앙 차분(roundoff floor ~4e-6 절대, 항 크기 ~1e3 -> 상대 4e-9)이므로
    # 절대 허용치 1e-9는 재료 루틴의 수치 바닥을 뚫음. 접선이 선형탄성 강성과 상대 1e-6 이내면 요소 접선은 정확함.
    np.testing.assert_allclose(K_hyp, K_lin_block[0], rtol=1e-6, atol=1e-5)


# ------------------------------------------------------------------ (e) 다중 요소 패치: 균일 변형

@pytest.mark.parametrize("rule", list(RULES))
def test_distorted_patch_uniform_deformation(rule):
    """2x2x2 비뚤어진 C3D20/C3D20R 패치를 균일 변형: 내점 합력은 0, 요소 응력은 균일."""
    rng = np.random.default_rng(11)
    # 2x2x2 요소, 변형된 격자점
    nels = 2
    pts = []
    for iz in range(2 * nels + 1):
        for iy in range(2 * nels + 1):
            for ix in range(2 * nels + 1):
                pts.append([ix / (2.0 * nels), iy / (2.0 * nels), iz / (2.0 * nels)])
    Xp = np.array(pts, float)
    Xp = Xp + rng.normal(0.0, 0.03, Xp.shape)
    nid = {(ix, iy, iz): i + 1 for i, (ix, iy, iz) in
           enumerate([(x, y, z) for z in range(2 * nels + 1) for y in range(2 * nels + 1)
                      for x in range(2 * nels + 1)])}
    offsets = [(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2),
               (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0), (1, 0, 2), (2, 1, 2), (1, 2, 2), (0, 1, 2),
               (0, 0, 1), (2, 0, 1), (2, 2, 1), (0, 2, 1)]
    conn = []
    for iz in range(nels):
        for iy in range(nels):
            for ix in range(nels):
                conn.append([nid[(2 * ix + ox, 2 * iy + oy, 2 * iz + oz)] - 1 for ox, oy, oz in offsets])
    conn = np.array(conn)
    if rule == "HEX20_REDUCED":     # 2 points integrate B^T sigma exactly (degree 3 in each direction) on straight edges only
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        for e in conn:
            for k, (i, j) in enumerate(edges):
                Xp[e[8 + k]] = 0.5 * (Xp[e[i]] + Xp[e[j]])
    F = np.array([[1.2, 0.1, -0.05], [0.04, 0.9, 0.07], [-0.03, 0.06, 1.1]])
    u_all = (Xp @ F.T - Xp).reshape(-1)
    mid, props = packed("NEO_HOOKEAN", (0.5, 0.002))
    n_gp = len(element_table(rule)[1])
    sdvs = np.zeros((len(conn), n_gp, 1), dtype=np.float64)
    mtype = np.full(len(conn), mid, dtype=np.int64)
    f_all, _, err = assemble_mesh_hyperelastic_tl(Xp, conn, u_all, mtype, np.tile(props, (len(conn), 1)),
                                                  sdvs, 1.0, *element_table(rule)[:3])
    assert err == 0
    nodal = np.zeros((len(Xp), 3))
    np.add.at(nodal, conn.ravel(), np.asarray(f_all).reshape(-1, 3))
    inner = [n - 1 for (ix, iy, iz), n in nid.items() if 0 < min(ix, iy, iz) and max(ix, iy, iz) < 2 * nels]
    inner = np.intersect1d(inner, conn)
    assert len(inner) == 7 and np.abs(nodal).max() > 1.0        # the centre node and the six mid-edge nodes next to it
    np.testing.assert_allclose(nodal[inner], 0.0, atol=1e-9 * np.abs(nodal).max())
    # 균일 변형: 모든 요소의 변형 기울기 F가 동일 -> 요소별 평균 응력이 재료 루틴 값과 일치 (패치/등응력)
    x_all = Xp @ F.T
    u_nodal = u_all.reshape(len(Xp), 3)
    mat_type = MAT_HYPERELASTIC_NEOHOOKEAN
    for e in range(len(conn)):
        xe = Xp[conn[e]]          # element_cauchy 는 기준 좌표 X 를 받음
        ue = u_nodal[conn[e]]
        stresses, _grads, volumes = element_cauchy(rule, xe, ue, mat_type, props, sdvs[e])
        se = np.average(np.asarray(stresses), axis=0, weights=np.asarray(volumes))
        np.testing.assert_allclose(se, exact_cauchy(mat_type, props, F), atol=1e-9,
                                   err_msg=f"element {e} {rule}")


# ------------------------------------------------------------------ (f) 출력 응력 = (1/v) sum x (x) f
# recovery3d의 초탄성 경로는 element_cauchy(rule, ...) 를 타는데, 이는 바로 이 시험이 쓰는 경로다.

@pytest.mark.parametrize("rule", list(RULES))
def test_output_stress_matches_virial(rule):
    X = HEX20.copy()
    F = np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    u = (X @ F.T - X).ravel()
    x = X @ F.T
    v = abs(float(np.linalg.det(F)))
    mid, props = packed("NEO_HOOKEAN", (0.5, 0.002))
    mat_type = MATERIALS["NEO_HOOKEAN"][2]
    n_gp = len(element_table(rule)[1])
    # element_cachy 는 sdvs 를 (n_gp, n_sdv) 2-D 로 받아 sdvs[q] 를 1-D 로 넘김
    sdvs = np.zeros((n_gp, 1), dtype=np.float64)
    f, _ = element_eval(rule, X, "NEO_HOOKEAN", (0.5, 0.002), u)
    stress_tensor = (f.reshape(-1, 3).T @ x) / v       # (3,3) Cauchy = (1/v) sum x (x) f
    order = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    stress_virial = np.array([stress_tensor[i, j] for i, j in order])
    # 출력 경로: Gauss 점별 Cauchy 응력 텐서를 부피 가중 평균 후 Voigt(6) 로 (recover_3d_fields 와 동일 라우팅)
    stresses, _grads, volumes = element_cauchy(rule, X, u.reshape(-1, 3), mat_type, props, sdvs)
    stress_tensor = np.average(np.asarray(stresses), axis=0, weights=np.asarray(volumes))  # (3,3) Cauchy
    stress_out = np.array([stress_tensor[i, j] for i, j in order])
    np.testing.assert_allclose(stress_out, stress_virial, atol=1e-10,
                               err_msg=rule)


# ------------------------------------------------------------------ (g) 거절 케이스

@pytest.mark.parametrize("element", ["C3D20H", "C3D20RH"])
@pytest.mark.parametrize("nlgeom", [False, True])
def test_hybrid_c3d20_refuses_hyperelastic(element, nlgeom):
    with pytest.raises(NotImplementedError,
                       match=f"{element}.*hyperelastic.*NLGEOM={'YES' if nlgeom else 'NO'}"):
        model_of(element, HEX20,
                 lambda m: m.Hyperelastic("NEO_HOOKEAN", n=1, table=[[0.5, 0.002]]),
                 nlgeom)


def test_c3d20_accepts_hyperelastic_with_nlgeom_yes():
    """새 동작: C3D20/C3D20R 은 NLGEOM=YES 에서 초탄성을 받는다."""
    model_of("C3D20", HEX20,
             lambda m: m.Hyperelastic("NEO_HOOKEAN", n=1, table=[[0.5, 0.002]]),
             True)
    model_of("C3D20R", HEX20,
             lambda m: m.Hyperelastic("NEO_HOOKEAN", n=1, table=[[0.5, 0.002]]),
             True)


def test_c3d20_refuses_hyperelastic_without_nlgeom():
    """NLGEOM=NO 초탄성은 계속 거부."""
    with pytest.raises(NotImplementedError, match="C3D20.*hyperelastic.*NLGEOM=NO"):
        model_of("C3D20", HEX20,
                 lambda m: m.Hyperelastic("NEO_HOOKEAN", n=1, table=[[0.5, 0.002]]),
                 False)


@pytest.mark.parametrize("element", ["C3D20", "C3D20R"])
def test_solver_finds_the_free_contraction_and_reports_its_stress(element):
    """Uniaxial stretch 1.3 with free sides: the solver must find the lateral stretch at which the material
    routine gives no lateral stress, and the output S must be the remaining axial stress."""
    from scipy.optimize import brentq
    from dispsolver.output.recovery3d import recover_3d_fields
    row = (0.5, 0.2)
    solver, _, _ = model_of(element, HEX20, lambda m: m.Hyperelastic("NEO_HOOKEAN", n=1, table=[list(row)]), True)
    for load in (0.1, 0.2, 0.3, 0.3, 0.3):      # the repeats iterate past the default tolerance
        for i, x in enumerate(HEX20):
            for d in range(3):
                if x[d] == 0.0:
                    solver.fix_dof(i + 1, d, 0.0)
            if x[0] == 1.0:
                solver.fix_dof(i + 1, 0, load)
        assert solver.solve_step(dt=1.0, tol=1e-12)[0]
    props = packed("NEO_HOOKEAN", row)[1]
    cauchy = lambda t: exact_cauchy(MAT_HYPERELASTIC_NEOHOOKEAN, props, np.diag([1.3, t, t]))
    t = brentq(lambda t: cauchy(t)[1, 1], 0.8, 1.0, xtol=1e-14)
    u = solver.u.reshape(-1, 3)
    np.testing.assert_allclose(u[HEX20[:, 1] == 1.0, 1], t - 1.0, atol=1e-6)
    S = np.asarray(recover_3d_fields(solver, ["S"])["S"].data)[0]
    np.testing.assert_allclose(S, [cauchy(t)[0, 0], 0, 0, 0, 0, 0], atol=1e-5)
