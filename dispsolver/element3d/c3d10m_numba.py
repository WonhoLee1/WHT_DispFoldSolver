"""
c3d10m_numba.py
===============
C3D10M modified 10-node quadratic tetrahedron, reimplemented after the
Abaqus patent formulation (US 6,044,210, Nagtegaal et al., HKS).

Formulation (patent numbers corrected for rigid-body reproduction, see the
task sheet / a2_a7_repro/c3d10m_patent_const.py):
- The tet is split at every corner into a hexahedron: 15 nodes = 4 corners,
  6 edge midpoints, 4 face centres (dependent), 1 body centre (node 11,
  independent, statically condensed inside the element).
  Face centres: x_face = A_tri*(corner sum) + B_tri*(midpoint sum),
  A_tri = -1/15, B_tri = 2/5 (same coefficients for displacements).
  Body centre reference: Gamma coefficients A_tet (corners), B_tet (mids),
  Gamma_11 = -1 in d = x11 - sum_{I=1..10} Gamma_I x_I.
- Each sub-hexahedron carries ONE uniform-strain (exact volume-average
  gradient) integration point: Fbar_se = (1/V_se) int F dV on the reference
  sub-hex, strain from Fbar, force/stiffness scattered with the effective
  shape-function gradients (face-centre contributions redistributed by the
  same A_tri/B_tri coefficients). No sub-hex hourglass control.
- The body-centre displacement (3 DOF) is condensed by a local Newton solve
  of f11 = 0 (including the hourglass force) at every assembly; the
  converged displacement is kept in SDV row 4 (when present) as the next
  assembly's initial guess. The returned 30x30 stiffness is the Schur
  complement at the condensed state.
- Hourglass lives only on the body centre (patent eqs. 9-13):
  F = [C0*d/l + (d/|d|)*C2*(cosh(C1*|d|/l) - 1)] * A_eff, C1 = 10,
  C2 = C0/C1, l = circumradius, A_eff = pi * inradius^2. C0 defaults to E
  (controls[2] > 0 overrides, legacy slot). No numeric default exists in the
  local Abaqus keyword index (*HOURGLASS STIFFNESS only defines nondefault
  values), hence the patent-text default "Young's modulus or above" -> E.
- Hyperelastic materials are refused (err=1) as on C3D20: the dispatch API
  returns PK2-type tangents while this kernel assembles in the small-strain
  Bbar-conjugate form; a PK1-consistent finite-strain force is out of scope.
"""
from __future__ import annotations

import numpy as np

try:
    import numba
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

from dispsolver.material3d.numba_materials import (
    is_hyperelastic_material,
    material_dispatch_3d,
)


if HAS_NUMBA:
    _EMPTY_1D_FLOAT = np.empty(0, dtype=np.float64)
    _EMPTY_2D_FLOAT = np.empty((0, 0), dtype=np.float64)

    _A_TRI = -1.0 / 15.0
    _B_TRI = 2.0 / 5.0
    _A_TET = 0.006803281
    _B_TET = 0.162131146
    # edge (0-based corner pair) -> midpoint index (0-based node 4+i)
    _EDGES = np.array([[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]], dtype=np.int64)
    # face (corner triple) -> face-centre index (0-based node 11+i)
    _FACES = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]], dtype=np.int64)
    # trilinear hex signs in patent node order
    _SG = np.array([
        [-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0],
    ], dtype=np.float64)
    _G2 = 1.0 / np.sqrt(3.0)
    _C1_HG = 10.0

    @njit(fastmath=True)
    def _det3(J):
        return (
            J[0, 0] * (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1]) -
            J[0, 1] * (J[1, 0] * J[2, 2] - J[1, 2] * J[2, 0]) +
            J[0, 2] * (J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0])
        )

    @njit(fastmath=True)
    def _inv3(J):
        """Ordinary inverse of the code-layout Jacobian J[a,b] = dX_b/dxi_a
        (same layout as c3d8_tl_numba.py): dN_dX = invJ @ dN_dxi."""
        detJ = _det3(J)
        invJ = np.zeros((3, 3), dtype=np.float64)
        if detJ == 0.0:
            return invJ, detJ
        invJ[0, 0] = (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1]) / detJ
        invJ[0, 1] = (J[0, 2] * J[2, 1] - J[0, 1] * J[2, 2]) / detJ
        invJ[0, 2] = (J[0, 1] * J[1, 2] - J[0, 2] * J[1, 1]) / detJ
        invJ[1, 0] = (J[1, 2] * J[2, 0] - J[1, 0] * J[2, 2]) / detJ
        invJ[1, 1] = (J[0, 0] * J[2, 2] - J[0, 2] * J[2, 0]) / detJ
        invJ[1, 2] = (J[0, 2] * J[1, 0] - J[0, 0] * J[1, 2]) / detJ
        invJ[2, 0] = (J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0]) / detJ
        invJ[2, 1] = (J[0, 1] * J[2, 0] - J[0, 0] * J[2, 1]) / detJ
        invJ[2, 2] = (J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]) / detJ
        return invJ, detJ

    @njit(fastmath=True)
    def _solve3(A, b):
        """Solve A x = b (3x3 adjugate); returns (x, ok)."""
        invA, detA = _inv3(A)
        if detA == 0.0:
            return np.zeros(3, dtype=np.float64), False
        x = np.zeros(3, dtype=np.float64)
        for i in range(3):
            x[i] = invA[i, 0] * b[0] + invA[i, 1] * b[1] + invA[i, 2] * b[2]
        return x, True

    @njit(fastmath=True)
    def _mid_id(a, b):
        lo = a if a < b else b
        hi = b if a < b else a
        for i in range(6):
            if _EDGES[i, 0] == lo and _EDGES[i, 1] == hi:
                return 4 + i
        return -1

    @njit(fastmath=True)
    def _face_id(a, b, c):
        xs = np.array([a, b, c], dtype=np.int64)
        # insertion sort of 3
        for i in range(1, 3):
            v = xs[i]
            j = i - 1
            while j >= 0 and xs[j] > v:
                xs[j + 1] = xs[j]
                j -= 1
            xs[j + 1] = v
        for i in range(4):
            if _FACES[i, 0] == xs[0] and _FACES[i, 1] == xs[1] and _FACES[i, 2] == xs[2]:
                return 11 + i
        return -1

    @njit(fastmath=True)
    def _hex_gradients(Xh):
        """Average reference gradients G_a = (1/V0) int grad N_a dV over a trilinear
        hex (2x2x2 Gauss, exact here). Returns (G (8,3), V0, ok)."""
        Gint = np.zeros((8, 3), dtype=np.float64)
        V0 = 0.0
        ok = True
        for q in range(8):
            xi = _G2 if (q & 1) else -_G2
            eta = _G2 if (q & 2) else -_G2
            zeta = _G2 if (q & 4) else -_G2
            dN_dxi = np.zeros((3, 8), dtype=np.float64)
            for a in range(8):
                tx = 1.0 + _SG[a, 0] * xi
                ty = 1.0 + _SG[a, 1] * eta
                tz = 1.0 + _SG[a, 2] * zeta
                dN_dxi[0, a] = 0.125 * _SG[a, 0] * ty * tz
                dN_dxi[1, a] = 0.125 * tx * _SG[a, 1] * tz
                dN_dxi[2, a] = 0.125 * tx * ty * _SG[a, 2]
            J = dN_dxi @ Xh
            invJ, detJ = _inv3(J)
            if detJ <= 0.0:
                ok = False
                continue
            dN_dX = invJ @ dN_dxi
            V0 += detJ
            for a in range(8):
                Gint[a, 0] += dN_dX[0, a] * detJ
                Gint[a, 1] += dN_dX[1, a] * detJ
                Gint[a, 2] += dN_dX[2, a] * detJ
        G = np.zeros((8, 3), dtype=np.float64)
        if V0 > 0.0:
            for a in range(8):
                for j in range(3):
                    G[a, j] = Gint[a, j] / V0
        return G, V0, ok

    @njit(fastmath=True)
    def _circumradius_inradius(X):
        """Circumradius l and inradius of the reference tet from corner coords (4,3)."""
        # circumcentre: 2 (c_j - c_0) . x = |c_j|^2 - |c_0|^2, j=1..3
        A = np.zeros((3, 3), dtype=np.float64)
        rhs = np.zeros(3, dtype=np.float64)
        c0sq = X[0, 0] ** 2 + X[0, 1] ** 2 + X[0, 2] ** 2
        for j in range(3):
            for k in range(3):
                A[j, k] = 2.0 * (X[j + 1, k] - X[0, k])
            rhs[j] = (X[j + 1, 0] ** 2 + X[j + 1, 1] ** 2 + X[j + 1, 2] ** 2) - c0sq
        centre, ok = _solve3(A, rhs)
        if not ok:
            return 1.0, 1.0
        dx = centre[0] - X[0, 0]
        dy = centre[1] - X[0, 1]
        dz = centre[2] - X[0, 2]
        l_circ = np.sqrt(dx * dx + dy * dy + dz * dz)
        # volume and surface area
        v1 = X[1] - X[0]
        v2 = X[2] - X[0]
        v3 = X[3] - X[0]
        vol = abs(v1[0] * (v2[1] * v3[2] - v2[2] * v3[1])
                  - v1[1] * (v2[0] * v3[2] - v2[2] * v3[0])
                  + v1[2] * (v2[0] * v3[1] - v2[1] * v3[0])) / 6.0
        surf = 0.0
        for a in range(4):
            o = np.array([i for i in range(4) if i != a], dtype=np.int64)
            e1 = X[o[1]] - X[o[0]]
            e2 = X[o[2]] - X[o[0]]
            surf += 0.5 * np.sqrt((e1[1] * e2[2] - e1[2] * e2[1]) ** 2
                                  + (e1[2] * e2[0] - e1[0] * e2[2]) ** 2
                                  + (e1[0] * e2[1] - e1[1] * e2[0]) ** 2)
        r_in = 3.0 * vol / surf if surf > 0.0 else 0.0
        return l_circ, r_in

    @njit(fastmath=True)
    def _hg_force_tangent(d, C0, l_circ, A_eff):
        """Hourglass force vector F(d) and tangent dF/dd (patent eqs. 9-13)."""
        C2 = C0 / _C1_HG
        s = np.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
        F = np.zeros(3, dtype=np.float64)
        Fp = np.zeros((3, 3), dtype=np.float64)
        if s <= 1e-14 * max(l_circ, 1e-300) or l_circ <= 0.0:
            a0 = A_eff * C0 / l_circ if l_circ > 0.0 else 0.0
            for i in range(3):
                Fp[i, i] = a0
            return F, Fp
        dhat = d / s
        z = _C1_HG * s / l_circ
        ch = np.cosh(z)
        sh = np.sinh(z)
        for i in range(3):
            F[i] = A_eff * (C0 * d[i] / l_circ + dhat[i] * C2 * (ch - 1.0))
        # d/d d [dhat * C2 (cosh z - 1)] = C2 [ (I - dhat dhat^T)(ch-1)/s + dhat dhat^T (C1/l) sh ]
        for i in range(3):
            for j in range(3):
                delta = 1.0 if i == j else 0.0
                Fp[i, j] = A_eff * (
                    (C0 / l_circ) * delta
                    + C2 * ((delta - dhat[i] * dhat[j]) * (ch - 1.0) / s
                            + dhat[i] * dhat[j] * (_C1_HG / l_circ) * sh)
                )
        return F, Fp

    @njit(fastmath=True)
    def _assemble33(X15, x15, hex_nodes, G_all, V0_all, mat_type, props, sdv_in,
                    dt, stress_init, C0, l_circ, A_eff, Gamma):
        """Assemble 33x33 (10 nodes + body centre) for given currents.
        Returns K33, f33, err, sdv_out (4, W)."""
        K33 = np.zeros((33, 33), dtype=np.float64)
        f33 = np.zeros(33, dtype=np.float64)
        W = sdv_in.shape[1]
        sdv_out = np.zeros((4, W), dtype=np.float64)
        err = 0
        I_3x3 = np.eye(3, dtype=np.float64)

        for se in range(4):
            # Fbar_se = sum_a x_a (x) G_a  (current positions, reference gradients)
            Fbar = np.zeros((3, 3), dtype=np.float64)
            B33 = np.zeros((6, 33), dtype=np.float64)
            for hn in range(8):
                ga = hex_nodes[se, hn]
                g0 = G_all[se, hn, 0]
                g1 = G_all[se, hn, 1]
                g2 = G_all[se, hn, 2]
                for i in range(3):
                    Fbar[i, 0] += x15[ga, i] * g0
                    Fbar[i, 1] += x15[ga, i] * g1
                    Fbar[i, 2] += x15[ga, i] * g2
                # B rows for this hex node, scattered to (effective) DOFs
                # target blocks: list built inline per node kind
                if ga < 10:
                    base = 3 * ga
                    B33[0, base + 0] += g0
                    B33[1, base + 1] += g1
                    B33[2, base + 2] += g2
                    B33[3, base + 0] += g1
                    B33[3, base + 1] += g0
                    B33[4, base + 1] += g2
                    B33[4, base + 2] += g1
                    B33[5, base + 0] += g2
                    B33[5, base + 2] += g0
                elif ga == 10:
                    base = 30
                    B33[0, base + 0] += g0
                    B33[1, base + 1] += g1
                    B33[2, base + 2] += g2
                    B33[3, base + 0] += g1
                    B33[3, base + 1] += g0
                    B33[4, base + 1] += g2
                    B33[4, base + 2] += g1
                    B33[5, base + 0] += g2
                    B33[5, base + 2] += g0
                else:
                    # face-centre node: redistribute A_TRI -> corners, B_TRI -> mids
                    fi = ga - 11
                    for ci in range(3):
                        cnode = _FACES[fi, ci]
                        base = 3 * cnode
                        B33[0, base + 0] += _A_TRI * g0
                        B33[1, base + 1] += _A_TRI * g1
                        B33[2, base + 2] += _A_TRI * g2
                        B33[3, base + 0] += _A_TRI * g1
                        B33[3, base + 1] += _A_TRI * g0
                        B33[4, base + 1] += _A_TRI * g2
                        B33[4, base + 2] += _A_TRI * g1
                        B33[5, base + 0] += _A_TRI * g2
                        B33[5, base + 2] += _A_TRI * g0
                    for ei in range(3):
                        ea = _FACES[fi, ei]
                        eb = _FACES[fi, (ei + 1) % 3]
                        mnode = _mid_id(ea, eb)
                        base = 3 * mnode
                        B33[0, base + 0] += _B_TRI * g0
                        B33[1, base + 1] += _B_TRI * g1
                        B33[2, base + 2] += _B_TRI * g2
                        B33[3, base + 0] += _B_TRI * g1
                        B33[3, base + 1] += _B_TRI * g0
                        B33[4, base + 1] += _B_TRI * g2
                        B33[4, base + 2] += _B_TRI * g1
                        B33[5, base + 0] += _B_TRI * g2
                        B33[5, base + 2] += _B_TRI * g0

            eps = np.zeros(6, dtype=np.float64)
            eps[0] = Fbar[0, 0] - 1.0
            eps[1] = Fbar[1, 1] - 1.0
            eps[2] = Fbar[2, 2] - 1.0
            eps[3] = Fbar[0, 1] + Fbar[1, 0]
            eps[4] = Fbar[1, 2] + Fbar[2, 1]
            eps[5] = Fbar[0, 2] + Fbar[2, 0]
            detF = _det3(Fbar)

            sdv_gp = sdv_in[se] if W > 0 else np.zeros(0, dtype=np.float64)
            stress, C_tan, sdv_new, mat_err = material_dispatch_3d(
                mat_type, props, sdv_gp, eps, Fbar, detF, dt)
            if mat_err != 0:
                err = mat_err
            for i in range(min(W, sdv_new.shape[0])):
                sdv_out[se, i] = sdv_new[i]

            if stress_init.shape[0] > se:
                for i in range(6):
                    stress[i] += stress_init[se, i]

            V0 = V0_all[se]
            for i in range(33):
                f33[i] += (B33[0, i] * stress[0] + B33[1, i] * stress[1] + B33[2, i] * stress[2]
                           + B33[3, i] * stress[3] + B33[4, i] * stress[4] + B33[5, i] * stress[5]) * V0
            CB = C_tan @ B33
            for i in range(33):
                for j in range(33):
                    K33[i, j] += (B33[0, i] * CB[0, j] + B33[1, i] * CB[1, j] + B33[2, i] * CB[2, j]
                                  + B33[3, i] * CB[3, j] + B33[4, i] * CB[4, j] + B33[5, i] * CB[5, j]) * V0

        # hourglass on the body centre only; Gamma has 11 entries with
        # Gamma[10] = -1, so P_I = -Gamma_I * F is unified for I = 0..10
        # (P_11 = +F) and dP_I/du_J = -Gamma_I * Fp * (-Gamma_J) likewise.
        d = np.zeros(3, dtype=np.float64)
        for i in range(3):
            d[i] = x15[10, i]
            for I in range(10):
                d[i] -= Gamma[I] * x15[I, i]
        Fh, Fp = _hg_force_tangent(d, C0, l_circ, A_eff)
        for I in range(11):
            for i in range(3):
                f33[3 * I + i] += -Gamma[I] * Fh[i]
            for J in range(11):
                coef = Gamma[I] * Gamma[J]
                for i in range(3):
                    for j in range(3):
                        K33[3 * I + i, 3 * J + j] += coef * Fp[i, j]

        return K33, f33, err, sdv_out

    @njit(fastmath=True)
    def compute_c3d10m_element_numba(
        coords: np.ndarray,
        u_elem: np.ndarray,
        mat_type: int = 0,
        props: np.ndarray = _EMPTY_1D_FLOAT,
        sdvs: np.ndarray = _EMPTY_2D_FLOAT,
        dt: float = 1.0,
        controls: np.ndarray = _EMPTY_1D_FLOAT,
        stress_init: np.ndarray = _EMPTY_2D_FLOAT,
    ):
        """Patent-formulation C3D10M: 4 uniform-strain sub-hexes + condensed
        body centre + body-centre hourglass. Returns (K30, f30, err)."""
        K_out = np.zeros((30, 30), dtype=np.float64)
        f_out = np.zeros(30, dtype=np.float64)
        if is_hyperelastic_material(mat_type):
            return K_out, f_out, 1

        # ---- 15-node reference geometry
        X15 = np.zeros((15, 3), dtype=np.float64)
        for i in range(10):
            for j in range(3):
                X15[i, j] = coords[i, j]
        for fi in range(4):
            for j in range(3):
                s = 0.0
                for ci in range(3):
                    s += _A_TRI * X15[_FACES[fi, ci], j]
                for ei in range(3):
                    ea = _FACES[fi, ei]
                    eb = _FACES[fi, (ei + 1) % 3]
                    s += _B_TRI * X15[_mid_id(ea, eb), j]
                X15[11 + fi, j] = s
        Gamma = np.zeros(11, dtype=np.float64)
        for i in range(4):
            Gamma[i] = _A_TET
        for i in range(4, 10):
            Gamma[i] = _B_TET
        Gamma[10] = -1.0
        for j in range(3):
            s = 0.0
            for I in range(10):
                s += Gamma[I] * X15[I, j]
            X15[10, j] = s

        # ---- sub-hex topology + reference gradients/volumes
        hex_nodes = np.zeros((4, 8), dtype=np.int64)
        G_all = np.zeros((4, 8, 3), dtype=np.float64)
        V0_all = np.zeros(4, dtype=np.float64)
        for a in range(4):
            others = np.zeros(3, dtype=np.int64)
            m = 0
            for v in range(4):
                if v != a:
                    others[m] = v
                    m += 1
            b, c, dd = others[0], others[1], others[2]
            e1 = X15[b] - X15[a]
            e2 = X15[c] - X15[a]
            e3 = X15[dd] - X15[a]
            det_a = (e1[0] * (e2[1] * e3[2] - e2[2] * e3[1])
                     - e1[1] * (e2[0] * e3[2] - e2[2] * e3[0])
                     + e1[2] * (e2[0] * e3[1] - e2[1] * e3[0]))
            if det_a < 0.0:
                tmp = c
                c = dd
                dd = tmp
            hex_nodes[a, 0] = a
            hex_nodes[a, 1] = _mid_id(a, b)
            hex_nodes[a, 2] = _face_id(a, b, c)
            hex_nodes[a, 3] = _mid_id(a, c)
            hex_nodes[a, 4] = _mid_id(a, dd)
            hex_nodes[a, 5] = _face_id(a, b, dd)
            hex_nodes[a, 6] = 10
            hex_nodes[a, 7] = _face_id(a, c, dd)
            Xh = np.zeros((8, 3), dtype=np.float64)
            for hn in range(8):
                for j in range(3):
                    Xh[hn, j] = X15[hex_nodes[a, hn], j]
            G, V0, ok = _hex_gradients(Xh)
            if not ok or V0 <= 0.0:
                return K_out, f_out, 1
            G_all[a] = G
            V0_all[a] = V0

        # ---- hourglass constants
        CORN = np.zeros((4, 3), dtype=np.float64)
        for i in range(4):
            for j in range(3):
                CORN[i, j] = coords[i, j]
        l_circ, r_in = _circumradius_inradius(CORN)
        A_eff = np.pi * r_in * r_in
        C0 = float(props[0]) if props.shape[0] > 0 and props[0] > 0.0 else 1000.0
        if controls.shape[0] > 2 and controls[2] > 0.0:
            C0 = float(controls[2])

        # ---- SDV working copy (rows 0..3 = sub-hex GPs; row 4 = u11 storage)
        n_gp_rows = sdvs.shape[0]
        W = sdvs.shape[1] if sdvs.ndim == 2 else 0
        sdv_in = np.zeros((4, W), dtype=np.float64)
        for se in range(4):
            if se < n_gp_rows:
                for i in range(W):
                    sdv_in[se, i] = sdvs[se, i]
        u11 = np.zeros(3, dtype=np.float64)
        if n_gp_rows > 4 and W >= 3:
            for i in range(3):
                u11[i] = sdvs[4, i]

        # ---- local Newton on the body centre
        x15 = np.zeros((15, 3), dtype=np.float64)
        K33 = np.zeros((33, 33), dtype=np.float64)
        f33 = np.zeros(33, dtype=np.float64)
        sdv_out = sdv_in.copy()
        err = 0
        converged = False
        for _it in range(30):
            for I in range(10):
                for j in range(3):
                    x15[I, j] = X15[I, j] + u_elem[3 * I + j]
            for fi in range(4):
                for j in range(3):
                    s = 0.0
                    for ci in range(3):
                        s += _A_TRI * x15[_FACES[fi, ci], j]
                    for ei in range(3):
                        ea = _FACES[fi, ei]
                        eb = _FACES[fi, (ei + 1) % 3]
                        s += _B_TRI * x15[_mid_id(ea, eb), j]
                    x15[11 + fi, j] = s
            for j in range(3):
                x15[10, j] = X15[10, j] + u11[j]

            K33, f33, err, sdv_out = _assemble33(
                X15, x15, hex_nodes, G_all, V0_all, mat_type, props, sdv_in,
                dt, stress_init, C0, l_circ, A_eff, Gamma)
            if err != 0:
                return K_out, f_out, err
            r = np.array([f33[30], f33[31], f33[32]], dtype=np.float64)
            scale = 1.0
            for i in range(33):
                if abs(f33[i]) > scale:
                    scale = abs(f33[i])
            if max(abs(r[0]), abs(r[1]), abs(r[2])) <= 1e-11 * scale:
                converged = True
                break
            Kcc = np.zeros((3, 3), dtype=np.float64)
            for i in range(3):
                for j in range(3):
                    Kcc[i, j] = K33[30 + i, 30 + j]
            du, ok_solve = _solve3(Kcc, -r)
            if not ok_solve:
                return K_out, f_out, 1
            for i in range(3):
                u11[i] += du[i]
        if not converged:
            return K_out, f_out, 1

        # ---- commit SDVs + body-centre displacement
        for se in range(4):
            if se < n_gp_rows:
                for i in range(W):
                    sdvs[se, i] = sdv_out[se, i]
        if n_gp_rows > 4 and W >= 3:
            for i in range(3):
                sdvs[4, i] = u11[i]

        # ---- static condensation
        Kcc = np.zeros((3, 3), dtype=np.float64)
        Kfc = np.zeros((30, 3), dtype=np.float64)
        Kcf = np.zeros((3, 30), dtype=np.float64)
        Kff = np.zeros((30, 30), dtype=np.float64)
        for i in range(30):
            for j in range(30):
                Kff[i, j] = K33[i, j]
            for j in range(3):
                Kfc[i, j] = K33[i, 30 + j]
                Kcf[j, i] = K33[30 + j, i]
        for i in range(3):
            for j in range(3):
                Kcc[i, j] = K33[30 + i, 30 + j]
        inv_cc, det_cc = _inv3(Kcc)
        if det_cc == 0.0:
            return K_out, f_out, 1
        fc = np.array([f33[30], f33[31], f33[32]], dtype=np.float64)
        lam = np.zeros(3, dtype=np.float64)
        for i in range(3):
            lam[i] = inv_cc[i, 0] * fc[0] + inv_cc[i, 1] * fc[1] + inv_cc[i, 2] * fc[2]
        for i in range(30):
            f_out[i] = f33[i] - (Kfc[i, 0] * lam[0] + Kfc[i, 1] * lam[1] + Kfc[i, 2] * lam[2])
            for j in range(30):
                s = 0.0
                for a in range(3):
                    for b in range(3):
                        s += Kfc[i, a] * inv_cc[a, b] * Kcf[b, j]
                K_out[i, j] = Kff[i, j] - s
        return K_out, f_out, 0


    @njit(fastmath=True)
    def compute_c3d10m_face_forces(face_node_coords: np.ndarray, pressure: float) -> np.ndarray:
        """Consistent nodal forces for uniform pressure on a 6-node C3D10M face:
        corners 1/12, mid-edge nodes 1/4 of the total (patent redistribution)."""
        v1 = face_node_coords[1] - face_node_coords[0]
        v2 = face_node_coords[2] - face_node_coords[0]
        cross = np.array([
            v1[1] * v2[2] - v1[2] * v2[1],
            v1[2] * v2[0] - v1[0] * v2[2],
            v1[0] * v2[1] - v1[1] * v2[0]
        ], dtype=np.float64)
        area = 0.5 * float(np.linalg.norm(cross))
        total_force = pressure * area
        f_nodal = np.zeros(6, dtype=np.float64)
        f_corner = (1.0 / 12.0) * total_force
        f_mid = (1.0 / 4.0) * total_force
        f_nodal[0] = f_corner
        f_nodal[1] = f_corner
        f_nodal[2] = f_corner
        f_nodal[3] = f_mid
        f_nodal[4] = f_mid
        f_nodal[5] = f_mid
        return f_nodal


    @njit(parallel=True, fastmath=True, nogil=True)
    def assemble_mesh_c3d10m_numba(
        node_coords: np.ndarray,
        elem_conn: np.ndarray,
        u_global: np.ndarray,
        elem_mat_types: np.ndarray,
        elem_props: np.ndarray,
        elem_sdvs: np.ndarray,
        dt: float = 1.0,
        elem_controls: np.ndarray = _EMPTY_2D_FLOAT,
        elem_stress_init: np.ndarray = _EMPTY_2D_FLOAT
    ):
        """Parallel OpenMP mesh assembly kernel for C3D10M (patent formulation)."""
        n_elems = elem_conn.shape[0]
        f_elems = np.zeros((n_elems, 30), dtype=np.float64)
        K_elems = np.zeros((n_elems, 30, 30), dtype=np.float64)
        has_error = False

        use_controls = (elem_controls.shape[0] == n_elems)
        has_stress_init = (elem_stress_init.shape[0] == n_elems)

        for e in prange(n_elems):
            nodes_e = elem_conn[e]
            coords_e = np.zeros((10, 3), dtype=np.float64)
            u_e = np.zeros(30, dtype=np.float64)

            for i in range(10):
                nid = nodes_e[i]
                coords_e[i, 0] = node_coords[nid, 0]
                coords_e[i, 1] = node_coords[nid, 1]
                coords_e[i, 2] = node_coords[nid, 2]

                u_e[3*i + 0] = u_global[3*nid + 0]
                u_e[3*i + 1] = u_global[3*nid + 1]
                u_e[3*i + 2] = u_global[3*nid + 2]

            mtype = elem_mat_types[e]
            props_e = elem_props[e]
            sdvs_e = elem_sdvs[e]
            ctrl_e = elem_controls[e] if use_controls else _EMPTY_1D_FLOAT
            sinit_e = elem_stress_init[e] if has_stress_init else _EMPTY_2D_FLOAT

            Ke, fe, err = compute_c3d10m_element_numba(
                coords_e, u_e, mtype, props_e, sdvs_e, dt, ctrl_e, sinit_e
            )
            if err != 0:
                has_error = True

            K_elems[e] = Ke
            f_elems[e] = fe

        return f_elems, K_elems, has_error
