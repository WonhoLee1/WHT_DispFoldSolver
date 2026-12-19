"""
c3d10m_numba.py
===============
C3D10M modified 10-node quadratic tetrahedron after the Abaqus formulation
(US 6,044,210, Nagtegaal et al., HKS; confirmed against Abaqus 2024 LE element
matrices and finite-strain results, see the task sheet
.omc/handoffs/opencode_b_c3d10m_task.md, additions 3 and 4).

- The tet is split at every corner into a hexahedron: 15 nodes = 4 corners,
  6 edge midpoints, 4 face centres (dependent), 1 body centre (node 11,
  independent, statically condensed inside the element).
  Face centres: x_face = A_tri*(corner sum) + B_tri*(midpoint sum),
  A_tri = -1/15, B_tri = 2/5 (same coefficients for displacements).
  Body-centre reference: Gamma coefficients A_tet (corners), B_tet (mids),
  Gamma_11 = -1.
- Each sub-hexahedron carries ONE uniform-strain (exact volume-average
  gradient) integration point; force/stiffness are scattered with the
  effective shape-function gradients (face-centre contributions redistributed
  by A_tri/B_tri).
- Hourglass (confirmed, NOT the single body-centre spring of the patent text):
  each sub-hexahedron has stiffness only on its fourth hourglass vector
  xi*eta*zeta, S = J0^T diag(d) J0, gamma = (h4 - (h4.X) G)/8,
  d_k = (w/9)[p_k^2 D_kk - p_k^2 (D p)_k^2/(p.D.p)] with w = 8 det J0,
  p_k = 1/|row k of J0|^2, D_ij = lambda + 2 mu delta_ij (undeformed moduli).
  Reproduces the Abaqus 2024 STIF1 matrices (33x33) to rounding.

Two kinematics:
- compute_c3d10m_element_numba (kernel 4): small strain, linear in the
  displacement for a linear material (co-rotated by the solver under NLGEOM).
  Hyperelastic materials are refused here (err=1).
- compute_c3d10m_hyperelastic_element_numba (kernel 25): finite-strain
  hyperelasticity, per sub-hexahedron
      F = mean deformation gradient, J = v/V (current/reference volume),
      Fbar = F (J/det F)^(1/3), sigma = sigma(Fbar),
      integration weight V det F (Abaqus IVOL),
      virtual strain: deviatoric part with grad N = F^-T G0, volumetric part
      with the current volume-average gradient,
      hourglass U = 1/2 sum_k d_k E_k^2, E_k = j_k . (gamma . x), j_k = dx/dxi_k
      at the cell centre (current), d_k from the undeformed geometry and moduli.
  The tangent is the exact derivative of that force (unsymmetric, as for F-bar).
  Known difference to Abaqus 2024 (task sheet, addition 4; not resolved). One element,
  neo-Hooke, Abaqus nodal displacements, body centre from the element's own f11 = 0:
    corners prescribed, midsides free in Abaqus: stress 2.3e-3 of the largest stress,
      nodal force 1.3 % of the largest reaction;
    all 10 nodes prescribed: stress 2.9e-4, nodal force 1.0e-4.
  Solving the free midsides with this element moves them up to 0.052 away from the
  Abaqus midsides (largest displacement 1.2).

The body-centre displacement is found by a local Newton solve of f11 = 0 at
every assembly. SDV row 4 (when present) keeps its offset from
sum(Gamma_I u_I) as the next initial guess; rows 0..3 are the sub-hexahedra.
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
    get_default_sdv_count,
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
    # xi*eta*zeta hourglass vector of the trilinear hexahedron (patent node order)
    _H4 = np.array([-1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    # reference position of the body centre: x11 = sum_I GAMMA_I x_I (sum of GAMMA = 1)
    _GAMMA = np.array([_A_TET] * 4 + [_B_TET] * 6, dtype=np.float64)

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
    def _natural_gradients(xi, eta, zeta):
        """dN/dxi (3,8) of the trilinear hexahedron at (xi, eta, zeta)."""
        dN = np.zeros((3, 8), dtype=np.float64)
        for a in range(8):
            tx = 1.0 + _SG[a, 0] * xi
            ty = 1.0 + _SG[a, 1] * eta
            tz = 1.0 + _SG[a, 2] * zeta
            dN[0, a] = 0.125 * _SG[a, 0] * ty * tz
            dN[1, a] = 0.125 * tx * _SG[a, 1] * tz
            dN[2, a] = 0.125 * tx * ty * _SG[a, 2]
        return dN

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
            dN_dxi = _natural_gradients(xi, eta, zeta)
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
    def _hex_volume_derivatives(xh):
        """Volume v of the trilinear hexahedron at positions xh (8,3), dv/dx (8,3)
        and d2v/dx dx (24,24), by 2x2x2 Gauss (exact: the integrands are
        polynomials of degree <= 2 in each direction). Returns (v, dv, H)."""
        v = 0.0
        dv = np.zeros((8, 3), dtype=np.float64)
        H = np.zeros((24, 24), dtype=np.float64)
        cof = np.zeros((3, 3), dtype=np.float64)
        for q in range(8):
            xi = _G2 if (q & 1) else -_G2
            eta = _G2 if (q & 2) else -_G2
            zeta = _G2 if (q & 4) else -_G2
            dN = _natural_gradients(xi, eta, zeta)
            J = dN @ xh                       # J[a,i] = dx_i/dxi_a
            for a in range(3):
                b = (a + 1) % 3
                c = (a + 2) % 3
                for i in range(3):
                    j = (i + 1) % 3
                    k = (i + 2) % 3
                    cof[a, i] = J[b, j] * J[c, k] - J[b, k] * J[c, j]   # d det J / d J[a,i]
            v += J[0, 0] * cof[0, 0] + J[0, 1] * cof[0, 1] + J[0, 2] * cof[0, 2]
            for n in range(8):
                for i in range(3):
                    dv[n, i] += cof[0, i] * dN[0, n] + cof[1, i] * dN[1, n] + cof[2, i] * dN[2, n]
            # d2 det J / dJ[a,i] dJ[b,j] = eps_abc eps_ijk J[c,k]; the pair
            # (i, i+1) is added directly, (i+1, i) as its transpose
            for n in range(8):
                for m in range(8):
                    c0 = dN[1, n] * dN[2, m] - dN[2, n] * dN[1, m]
                    c1 = dN[2, n] * dN[0, m] - dN[0, n] * dN[2, m]
                    c2 = dN[0, n] * dN[1, m] - dN[1, n] * dN[0, m]
                    for i in range(3):
                        j = (i + 1) % 3
                        k = (i + 2) % 3
                        g = c0 * J[0, k] + c1 * J[1, k] + c2 * J[2, k]
                        H[3 * n + i, 3 * m + j] += g
                        H[3 * m + j, 3 * n + i] += g
        return v, dv, H

    @njit(fastmath=True)
    def _cell_topology(a, X15):
        """Hex node list of the sub-hexahedron at corner a (patent node order
        1, 5, 12, 7, 8, 13, 11, 15), oriented to a positive Jacobian."""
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
        nodes = np.zeros(8, dtype=np.int64)
        nodes[0] = a
        nodes[1] = _mid_id(a, b)
        nodes[2] = _face_id(a, b, c)
        nodes[3] = _mid_id(a, c)
        nodes[4] = _mid_id(a, dd)
        nodes[5] = _face_id(a, b, dd)
        nodes[6] = 10
        nodes[7] = _face_id(a, c, dd)
        return nodes

    @njit(fastmath=True)
    def _effective_weights(ga):
        """Weights of hex node ga (0..14 in X15 numbering) on the 11 independent
        nodes (10 element nodes + body centre): face centres are dependent,
        x_face = A_tri*(3 corners) + B_tri*(3 mid-edge nodes)."""
        w = np.zeros(11, dtype=np.float64)
        if ga < 11:
            w[ga] = 1.0
        else:
            fi = ga - 11
            for ci in range(3):
                w[_FACES[fi, ci]] += _A_TRI
            for ei in range(3):
                ea = _FACES[fi, ei]
                eb = _FACES[fi, (ei + 1) % 3]
                w[_mid_id(ea, eb)] += _B_TRI
        return w

    @njit(fastmath=True)
    def _hourglass_moduli(Jc, lam, mu):
        """d_k of the xi*eta*zeta hourglass stiffness S = J0^T diag(d) J0 of one
        sub-hexahedron (Abaqus 2024 element matrices, v6.py/dbox):
        d_k = (w/9) [p_k^2 D_kk - p_k^2 (D p)_k^2 / (p.D.p)], w = 8 det J0,
        p_k = 1/|row k of J0|^2, D_ij = lambda + 2 mu delta_ij."""
        p = np.zeros(3, dtype=np.float64)
        for k in range(3):
            p[k] = 1.0 / (Jc[k, 0] ** 2 + Jc[k, 1] ** 2 + Jc[k, 2] ** 2)
        Dp = np.zeros(3, dtype=np.float64)
        for i in range(3):
            for j in range(3):
                Dij = lam + (2.0 * mu if i == j else 0.0)
                Dp[i] += Dij * p[j]
        pDp = p[0] * Dp[0] + p[1] * Dp[1] + p[2] * Dp[2]
        w = 8.0 * _det3(Jc)
        d = np.zeros(3, dtype=np.float64)
        for k in range(3):
            d[k] = (w / 9.0) * (p[k] * p[k] * (lam + 2.0 * mu)
                                - (p[k] * Dp[k]) ** 2 / pDp)
        return d

    @njit(fastmath=True)
    def _prepare(coords, mat_type, props, dt):
        """Reference geometry of the 15-node assembly.
        Returns (X11 (11,3), Geff (4,11,3), V0 (4,), gam (4,11), Jc (4,3,3),
        dk (4,3), P (4,8,11), err). Geff are the uniform-strain gradients
        scattered onto the 11 independent nodes; gam the xi*eta*zeta hourglass
        vector (h4 - (h4.X) G)/8 on the same nodes; dk the hourglass moduli from
        the undeformed material; P the sub-hexahedron node positions as a
        combination of the 11 independent nodes."""
        X11 = np.zeros((11, 3), dtype=np.float64)
        Geff = np.zeros((4, 11, 3), dtype=np.float64)
        V0 = np.zeros(4, dtype=np.float64)
        gam = np.zeros((4, 11), dtype=np.float64)
        Jc = np.zeros((4, 3, 3), dtype=np.float64)
        dk = np.zeros((4, 3), dtype=np.float64)
        P = np.zeros((4, 8, 11), dtype=np.float64)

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
        for j in range(3):
            s = 0.0
            for I in range(10):
                s += _GAMMA[I] * X15[I, j]
            X15[10, j] = s
        for i in range(11):
            for j in range(3):
                X11[i, j] = X15[i, j]

        # undeformed isotropic moduli lambda, mu of the material tangent at zero
        # strain (average of the normal-coupling and shear terms: exact for an
        # isotropic material)
        W = get_default_sdv_count(mat_type)
        sdv0 = np.zeros(max(W, 1), dtype=np.float64)
        _s0, C0, _sd, merr = material_dispatch_3d(
            mat_type, props, sdv0, np.zeros(6, dtype=np.float64),
            np.eye(3, dtype=np.float64), 1.0, dt)
        lam = (C0[0, 1] + C0[0, 2] + C0[1, 2]) / 3.0
        mu = (C0[3, 3] + C0[4, 4] + C0[5, 5]) / 3.0
        if merr != 0 or mu <= 0.0:
            return X11, Geff, V0, gam, Jc, dk, P, 1

        for a in range(4):
            nodes = _cell_topology(a, X15)
            Xh = np.zeros((8, 3), dtype=np.float64)
            for hn in range(8):
                for j in range(3):
                    Xh[hn, j] = X15[nodes[hn], j]
            G, vol, ok = _hex_gradients(Xh)
            if (not ok) or vol <= 0.0:
                return X11, Geff, V0, gam, Jc, dk, P, 1
            V0[a] = vol
            # centre Jacobian rows dx/dxi_k
            for k in range(3):
                for j in range(3):
                    s = 0.0
                    for hn in range(8):
                        s += _SG[hn, k] * Xh[hn, j]
                    Jc[a, k, j] = s / 8.0
            hX = np.zeros(3, dtype=np.float64)
            for hn in range(8):
                h4 = _H4[hn]
                for j in range(3):
                    hX[j] += h4 * Xh[hn, j]
            for hn in range(8):
                gh = _H4[hn]
                for j in range(3):
                    gh -= hX[j] * G[hn, j]
                gh *= 0.125
                w11 = _effective_weights(nodes[hn])
                for n in range(11):
                    P[a, hn, n] = w11[n]
                    if w11[n] != 0.0:
                        gam[a, n] += w11[n] * gh
                        for j in range(3):
                            Geff[a, n, j] += w11[n] * G[hn, j]
            dk[a] = _hourglass_moduli(Jc[a], lam, mu)
        return X11, Geff, V0, gam, Jc, dk, P, 0

    @njit(fastmath=True)
    def _assemble33(X11, x11, Geff, V0, gam, Jc, dk, mat_type, props, sdv_in,
                    dt, stress_init):
        """33x33 tangent and 33 force of the 10 nodes + body centre at the
        current positions x11 (11,3). Uniform-strain stress per sub-hexahedron
        plus the xi*eta*zeta hourglass (small-strain, linear in displacement).
        Returns K33, f33, err, sdv_out (4, W)."""
        K33 = np.zeros((33, 33), dtype=np.float64)
        f33 = np.zeros(33, dtype=np.float64)
        W = sdv_in.shape[1]
        sdv_out = np.zeros((4, W), dtype=np.float64)
        err = 0
        I3 = np.eye(3, dtype=np.float64)

        for se in range(4):
            H = np.zeros((3, 3), dtype=np.float64)      # mean displacement gradient
            B33 = np.zeros((6, 33), dtype=np.float64)
            for n in range(11):
                g0 = Geff[se, n, 0]
                g1 = Geff[se, n, 1]
                g2 = Geff[se, n, 2]
                for i in range(3):
                    H[i, 0] += (x11[n, i] - X11[n, i]) * g0
                    H[i, 1] += (x11[n, i] - X11[n, i]) * g1
                    H[i, 2] += (x11[n, i] - X11[n, i]) * g2
                base = 3 * n
                B33[0, base + 0] += g0
                B33[1, base + 1] += g1
                B33[2, base + 2] += g2
                B33[3, base + 0] += g1
                B33[3, base + 1] += g0
                B33[4, base + 1] += g2
                B33[4, base + 2] += g1
                B33[5, base + 0] += g2
                B33[5, base + 2] += g0

            eps = np.zeros(6, dtype=np.float64)
            eps[0] = H[0, 0]
            eps[1] = H[1, 1]
            eps[2] = H[2, 2]
            eps[3] = H[0, 1] + H[1, 0]
            eps[4] = H[1, 2] + H[2, 1]
            eps[5] = H[0, 2] + H[2, 0]

            sdv_gp = sdv_in[se] if W > 0 else np.zeros(0, dtype=np.float64)
            # same convention as the other small-strain kernels: no rotation in F,
            # volume ratio 1 + tr(eps)
            stress, C_tan, sdv_new, mat_err = material_dispatch_3d(
                mat_type, props, sdv_gp, eps, I3, 1.0 + eps[0] + eps[1] + eps[2], dt)
            if mat_err != 0:
                err = mat_err
            for i in range(min(W, sdv_new.shape[0])):
                sdv_out[se, i] = sdv_new[i]

            if stress_init.shape[0] > se:
                for i in range(6):
                    stress[i] += stress_init[se, i]

            vol = V0[se]
            for i in range(33):
                f33[i] += (B33[0, i] * stress[0] + B33[1, i] * stress[1] + B33[2, i] * stress[2]
                           + B33[3, i] * stress[3] + B33[4, i] * stress[4] + B33[5, i] * stress[5]) * vol
            CB = C_tan @ B33
            for i in range(33):
                for j in range(33):
                    K33[i, j] += (B33[0, i] * CB[0, j] + B33[1, i] * CB[1, j] + B33[2, i] * CB[2, j]
                                  + B33[3, i] * CB[3, j] + B33[4, i] * CB[4, j] + B33[5, i] * CB[5, j]) * vol

            # xi*eta*zeta hourglass: y = sum gam_n u_n, E_k = j_k . y,
            # U = 1/2 sum_k d_k E_k^2  (gamma.X = 0 so x or u give the same y)
            y = np.zeros(3, dtype=np.float64)
            for n in range(11):
                for i in range(3):
                    y[i] += gam[se, n] * (x11[n, i] - X11[n, i])
            Ek = np.zeros(3, dtype=np.float64)
            for k in range(3):
                Ek[k] = Jc[se, k, 0] * y[0] + Jc[se, k, 1] * y[1] + Jc[se, k, 2] * y[2]
            for n in range(11):
                for i in range(3):
                    s = 0.0
                    for k in range(3):
                        s += dk[se, k] * Ek[k] * Jc[se, k, i]
                    f33[3 * n + i] += gam[se, n] * s
                for m in range(11):
                    gg = gam[se, n] * gam[se, m]
                    for i in range(3):
                        for j in range(3):
                            s = 0.0
                            for k in range(3):
                                s += dk[se, k] * Jc[se, k, i] * Jc[se, k, j]
                            K33[3 * n + i, 3 * m + j] += gg * s

        return K33, f33, err, sdv_out

    @njit(fastmath=True)
    def _assemble33_finite(x11, Geff, V0, gam, dk, P, mat_type, props, sdv_in, dt):
        """Finite-strain hyperelastic force (33) and its exact derivative (33x33)
        at the current positions x11 (11,3), see the module docstring.
        Returns (K33, f33, err, sdv_out, sigma (4,3,3), ivol (4,))."""
        K33 = np.zeros((33, 33), dtype=np.float64)
        f33 = np.zeros(33, dtype=np.float64)
        W = sdv_in.shape[1]
        sdv_out = np.zeros((4, W), dtype=np.float64)
        sigma = np.zeros((4, 3, 3), dtype=np.float64)
        ivol = np.zeros(4, dtype=np.float64)

        for se in range(4):
            xh = np.zeros((8, 3), dtype=np.float64)
            for a in range(8):
                for n in range(11):
                    for i in range(3):
                        xh[a, i] += P[se, a, n] * x11[n, i]
            vol, dv8, H8 = _hex_volume_derivatives(xh)
            if not vol > 0.0:
                return K33, f33, 1, sdv_out, sigma, ivol
            gc = np.zeros((11, 3), dtype=np.float64)       # current mean gradient
            for n in range(11):
                for a in range(8):
                    for i in range(3):
                        gc[n, i] += P[se, a, n] * dv8[a, i] / vol
            F = np.zeros((3, 3), dtype=np.float64)
            for n in range(11):
                for i in range(3):
                    for j in range(3):
                        F[i, j] += x11[n, i] * Geff[se, n, j]
            Finv, detF = _inv3(F)
            if not detF > 0.0:
                return K33, f33, 1, sdv_out, sigma, ivol
            gF = np.zeros((11, 3), dtype=np.float64)       # F^-T G0
            for n in range(11):
                for i in range(3):
                    for j in range(3):
                        gF[n, i] += Geff[se, n, j] * Finv[j, i]
            J = vol / V0[se]
            alpha = (J / detF) ** (1.0 / 3.0)
            Fb = alpha * F
            C = Fb.T @ Fb
            E = np.zeros(6, dtype=np.float64)
            E[0] = 0.5 * (C[0, 0] - 1.0)
            E[1] = 0.5 * (C[1, 1] - 1.0)
            E[2] = 0.5 * (C[2, 2] - 1.0)
            E[3] = C[0, 1]
            E[4] = C[1, 2]
            E[5] = C[2, 0]
            sdv_gp = sdv_in[se] if W > 0 else np.zeros(0, dtype=np.float64)
            Sv, D, sdv_new, mat_err = material_dispatch_3d(
                mat_type, props, sdv_gp, E, Fb, J, dt)
            if mat_err != 0:
                return K33, f33, mat_err, sdv_out, sigma, ivol
            for i in range(min(W, sdv_new.shape[0])):
                sdv_out[se, i] = sdv_new[i]

            S = np.array([[Sv[0], Sv[3], Sv[5]], [Sv[3], Sv[1], Sv[4]], [Sv[5], Sv[4], Sv[2]]])
            SFt = S @ Fb.T
            tau = Fb @ SFt
            p = (tau[0, 0] + tau[1, 1] + tau[2, 2]) / 3.0
            s_dev = tau.copy()
            for i in range(3):
                s_dev[i, i] -= p
            w = V0[se] * detF / J                          # tau * w = sigma * V det F
            ivol[se] = V0[se] * detF
            sigma[se] = tau / J
            t = np.zeros((11, 3), dtype=np.float64)        # f_n / w
            for n in range(11):
                for i in range(3):
                    t[n, i] = (s_dev[i, 0] * gF[n, 0] + s_dev[i, 1] * gF[n, 1]
                               + s_dev[i, 2] * gF[n, 2] + p * gc[n, i])
                    f33[3 * n + i] += w * t[n, i]

            # second derivative of the current volume on the 11 independent nodes
            HT = np.zeros((24, 33), dtype=np.float64)
            for r in range(24):
                for m in range(11):
                    for b in range(8):
                        if P[se, b, m] != 0.0:
                            for j in range(3):
                                HT[r, 3 * m + j] += H8[r, 3 * b + j] * P[se, b, m]
            H11 = np.zeros((33, 33), dtype=np.float64)
            for n in range(11):
                for a in range(8):
                    if P[se, a, n] != 0.0:
                        for i in range(3):
                            for c in range(33):
                                H11[3 * n + i, c] += P[se, a, n] * HT[3 * a + i, c]

            for m in range(11):
                for c in range(3):
                    col = 3 * m + c
                    dln = (gc[m, c] - gF[m, c]) / 3.0
                    dFb = Fb * dln
                    for j in range(3):
                        dFb[c, j] += alpha * Geff[se, m, j]
                    dC = Fb.T @ dFb
                    dE = np.zeros(6, dtype=np.float64)
                    dE[0] = dC[0, 0]
                    dE[1] = dC[1, 1]
                    dE[2] = dC[2, 2]
                    dE[3] = dC[0, 1] + dC[1, 0]
                    dE[4] = dC[1, 2] + dC[2, 1]
                    dE[5] = dC[2, 0] + dC[0, 2]
                    dSv = D @ dE
                    dS = np.array([[dSv[0], dSv[3], dSv[5]], [dSv[3], dSv[1], dSv[4]], [dSv[5], dSv[4], dSv[2]]])
                    A = dFb @ SFt
                    dtau = A + A.T + Fb @ (dS @ Fb.T)
                    dp = (dtau[0, 0] + dtau[1, 1] + dtau[2, 2]) / 3.0
                    for i in range(3):
                        dtau[i, i] -= dp
                    dlnw = gF[m, c] - gc[m, c]
                    for n in range(11):
                        for i in range(3):
                            val = dlnw * t[n, i] + dp * gc[n, i]
                            val += p * (H11[3 * n + i, col] / vol - gc[n, i] * gc[m, c])
                            for j in range(3):
                                val += dtau[i, j] * gF[n, j] - s_dev[i, j] * gF[m, j] * gF[n, c]
                            K33[3 * n + i, col] += w * val

            # hourglass at the current configuration: y = gamma . x, E_k = j_k . y
            y = np.zeros(3, dtype=np.float64)
            for n in range(11):
                for i in range(3):
                    y[i] += gam[se, n] * x11[n, i]
            dNc = np.zeros((3, 11), dtype=np.float64)      # centre derivatives on the 11 nodes
            for k in range(3):
                for a in range(8):
                    for n in range(11):
                        dNc[k, n] += 0.125 * _SG[a, k] * P[se, a, n]
            jc = dNc @ x11                                 # jc[k, i] = dx_i/dxi_k
            for k in range(3):
                Ek = jc[k, 0] * y[0] + jc[k, 1] * y[1] + jc[k, 2] * y[2]
                b33 = np.zeros(33, dtype=np.float64)
                for n in range(11):
                    for i in range(3):
                        b33[3 * n + i] = dNc[k, n] * y[i] + gam[se, n] * jc[k, i]
                d = dk[se, k]
                for r in range(33):
                    f33[r] += d * Ek * b33[r]
                    for c in range(33):
                        K33[r, c] += d * b33[r] * b33[c]
                for n in range(11):
                    for m in range(11):
                        g = d * Ek * (dNc[k, n] * gam[se, m] + gam[se, n] * dNc[k, m])
                        for i in range(3):
                            K33[3 * n + i, 3 * m + i] += g

        return K33, f33, 0, sdv_out, sigma, ivol

    @njit(fastmath=True)
    def _condense(K33, f33):
        """Static condensation of the body centre (DOF 30..32). The force keeps
        the linear correction -K_fc K_cc^-1 f_c. Returns (K30, f30, ok)."""
        K_out = np.zeros((30, 30), dtype=np.float64)
        f_out = np.zeros(30, dtype=np.float64)
        Kcc = np.zeros((3, 3), dtype=np.float64)
        for i in range(3):
            for j in range(3):
                Kcc[i, j] = K33[30 + i, 30 + j]
        inv_cc, det_cc = _inv3(Kcc)
        if det_cc == 0.0:
            return K_out, f_out, False
        T = np.zeros((30, 3), dtype=np.float64)            # K_fc K_cc^-1
        for i in range(30):
            for b in range(3):
                for a in range(3):
                    T[i, b] += K33[i, 30 + a] * inv_cc[a, b]
        for i in range(30):
            f_out[i] = f33[i] - (T[i, 0] * f33[30] + T[i, 1] * f33[31] + T[i, 2] * f33[32])
            for j in range(30):
                K_out[i, j] = K33[i, j] - (T[i, 0] * K33[30, j] + T[i, 1] * K33[31, j] + T[i, 2] * K33[32, j])
        return K_out, f_out, True

    @njit(fastmath=True)
    def _element_state(coords, u_elem, sdvs):
        """SDV working copy of the four sub-hexahedra, the initial guess of the
        body-centre displacement, the reference element size and max |u|."""
        n_rows = sdvs.shape[0]
        W = sdvs.shape[1] if sdvs.ndim == 2 else 0
        sdv_in = np.zeros((4, W), dtype=np.float64)
        for se in range(4):
            if se < n_rows:
                for i in range(W):
                    sdv_in[se, i] = sdvs[se, i]
        u11 = np.zeros(3, dtype=np.float64)
        for I in range(10):
            for j in range(3):
                u11[j] += _GAMMA[I] * u_elem[3 * I + j]
        if n_rows > 4 and W >= 3:
            for j in range(3):
                u11[j] += sdvs[4, j]
        size = 1e-300
        for I in range(1, 10):
            for j in range(3):
                size = max(size, abs(coords[I, j] - coords[0, j]))
        umax = 0.0
        for i in range(30):
            umax = max(umax, abs(u_elem[i]))
        return sdv_in, u11, size, umax

    @njit(fastmath=True)
    def _commit_state(sdvs, sdv_out, u_elem, u11):
        n_rows = sdvs.shape[0]
        W = sdvs.shape[1] if sdvs.ndim == 2 else 0
        for se in range(4):
            if se < n_rows:
                for i in range(W):
                    sdvs[se, i] = sdv_out[se, i]
        if n_rows > 4 and W >= 3:
            for j in range(3):
                s = u11[j]
                for I in range(10):
                    s -= _GAMMA[I] * u_elem[3 * I + j]
                sdvs[4, j] = s

    @njit(fastmath=True)
    def c3d10m_reference_matrix_33(coords, mat_type, props):
        """Undeformed 33x33 stiffness (nodes 1-10 then the body centre) used to
        compare with the Abaqus *MATRIX GENERATE element matrix. Returns (K33, err)."""
        X11, Geff, V0, gam, Jc, dk, _P, err = _prepare(coords, mat_type, props, 1.0)
        if err != 0:
            return np.zeros((33, 33), dtype=np.float64), err
        W = get_default_sdv_count(mat_type)
        sdv_in = np.zeros((4, max(W, 0)), dtype=np.float64)
        K33, _f, err2, _s = _assemble33(X11, X11, Geff, V0, gam, Jc, dk, mat_type, props,
                                        sdv_in, 1.0, _EMPTY_2D_FLOAT)
        return K33, err2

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
        """Abaqus C3D10M, small strain: 4 uniform-strain sub-hexahedra with an
        xi*eta*zeta hourglass each, body centre statically condensed.
        Returns (K30, f30, err)."""
        K_out = np.zeros((30, 30), dtype=np.float64)
        f_out = np.zeros(30, dtype=np.float64)
        if is_hyperelastic_material(mat_type):
            return K_out, f_out, 1

        X11, Geff, V0, gam, Jc, dk, _P, perr = _prepare(coords, mat_type, props, dt)
        if perr != 0:
            return K_out, f_out, 1
        sdv_in, u11, size, umax = _element_state(coords, u_elem, sdvs)
        tol_du = 1e-13 * size + 1e-14 * umax

        # ---- local Newton on the body centre (f11 = 0)
        x11 = np.zeros((11, 3), dtype=np.float64)
        K33 = np.zeros((33, 33), dtype=np.float64)
        f33 = np.zeros(33, dtype=np.float64)
        sdv_out = sdv_in.copy()
        err = 0
        converged = False
        for _it in range(30):
            for I in range(10):
                for j in range(3):
                    x11[I, j] = X11[I, j] + u_elem[3 * I + j]
            for j in range(3):
                x11[10, j] = X11[10, j] + u11[j]

            K33, f33, err, sdv_out = _assemble33(
                X11, x11, Geff, V0, gam, Jc, dk, mat_type, props, sdv_in,
                dt, stress_init)
            if err != 0:
                return K_out, f_out, err
            r = np.array([f33[30], f33[31], f33[32]], dtype=np.float64)
            scale = 0.0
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
            dmax = max(abs(du[0]), abs(du[1]), abs(du[2]))
            for i in range(3):
                u11[i] += du[i]
            # force noise of size eps*|K|*L can sit above the force tolerance;
            # a correction below rounding of the element size ends the iteration too
            if dmax <= tol_du:
                converged = True
                break
        if not converged:
            return K_out, f_out, 1

        K_c, f_c, ok = _condense(K33, f33)
        if not ok:
            return K_out, f_out, 1
        _commit_state(sdvs, sdv_out, u_elem, u11)
        return K_c, f_c, 0

    @njit(fastmath=True)
    def _solve_finite(coords, u_elem, mat_type, props, sdvs, dt):
        """Local Newton on the body centre of the finite-strain element with a
        step limit and step halving out of inverted trial states.
        Returns (K33, f33, err, sdv_out, sigma, ivol, u11)."""
        K33 = np.zeros((33, 33), dtype=np.float64)
        f33 = np.zeros(33, dtype=np.float64)
        sigma = np.zeros((4, 3, 3), dtype=np.float64)
        ivol = np.zeros(4, dtype=np.float64)
        X11, Geff, V0, gam, _Jc, dk, P, perr = _prepare(coords, mat_type, props, dt)
        sdv_in, u11, size, umax = _element_state(coords, u_elem, sdvs)
        sdv_out = sdv_in.copy()
        if perr != 0:
            return K33, f33, 1, sdv_out, sigma, ivol, u11
        tol_du = 1e-11 * size + 1e-14 * umax

        x11 = np.zeros((11, 3), dtype=np.float64)
        for I in range(10):
            for j in range(3):
                x11[I, j] = X11[I, j] + u_elem[3 * I + j]
        for j in range(3):
            x11[10, j] = X11[10, j] + u11[j]
        x_prev = x11[10].copy()
        have_prev = False
        restarted = False
        for _it in range(50):
            K33, f33, err, sdv_out, sigma, ivol = _assemble33_finite(
                x11, Geff, V0, gam, dk, P, mat_type, props, sdv_in, dt)
            if err != 0:
                if have_prev:                       # halve the last step
                    for j in range(3):
                        x11[10, j] = 0.5 * (x11[10, j] + x_prev[j])
                    continue
                if restarted:
                    break
                restarted = True                    # drop the stored offset
                for j in range(3):
                    s = 0.0
                    for I in range(10):
                        s += _GAMMA[I] * x11[I, j]
                    x11[10, j] = s
                continue
            Kcc = np.zeros((3, 3), dtype=np.float64)
            r = np.array([f33[30], f33[31], f33[32]], dtype=np.float64)
            for i in range(3):
                for j in range(3):
                    Kcc[i, j] = K33[30 + i, 30 + j]
            du, ok_solve = _solve3(Kcc, -r)
            if not ok_solve:
                break
            dmax = max(abs(du[0]), abs(du[1]), abs(du[2]))
            if dmax <= tol_du:
                for j in range(3):
                    u11[j] = x11[10, j] - X11[10, j] + du[j]
                return K33, f33, 0, sdv_out, sigma, ivol, u11
            limit = 0.2 * size
            fac = 1.0 if dmax <= limit else limit / dmax
            for j in range(3):
                x_prev[j] = x11[10, j]
                x11[10, j] += fac * du[j]
            have_prev = True
        return K33, f33, 1, sdv_out, sigma, ivol, u11

    @njit(fastmath=True)
    def compute_c3d10m_hyperelastic_element_numba(
        coords: np.ndarray,
        u_elem: np.ndarray,
        mat_type: int,
        props: np.ndarray,
        sdvs: np.ndarray = _EMPTY_2D_FLOAT,
        dt: float = 1.0,
    ):
        """Abaqus C3D10M, finite-strain hyperelasticity (NLGEOM=YES).
        Returns (K30, f30, err); K30 is the unsymmetric exact tangent."""
        K_out = np.zeros((30, 30), dtype=np.float64)
        f_out = np.zeros(30, dtype=np.float64)
        K33, f33, err, sdv_out, _sig, _iv, u11 = _solve_finite(coords, u_elem, mat_type, props, sdvs, dt)
        if err != 0:
            return K_out, f_out, err
        K_c, f_c, ok = _condense(K33, f33)
        if not ok:
            return K_out, f_out, 1
        _commit_state(sdvs, sdv_out, u_elem, u11)
        return K_c, f_c, 0

    @njit(fastmath=True)
    def c3d10m_hyperelastic_point_state(coords, u_elem, mat_type, props, sdvs, dt):
        """Cauchy stress (4,3,3) and current integration volume V det F (4,) of the
        four sub-hexahedra (Abaqus integration points 1..4) and the body-centre
        displacement; sdvs is not changed. Returns (sigma, ivol, u11, err)."""
        _K, _f, err, _s, sigma, ivol, u11 = _solve_finite(coords, u_elem, mat_type, props, sdvs, dt)
        return sigma, ivol, u11, err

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
        """Parallel OpenMP mesh assembly kernel for C3D10M (small strain)."""
        n_elems = elem_conn.shape[0]
        f_elems = np.zeros((n_elems, 30), dtype=np.float64)
        K_elems = np.zeros((n_elems, 30, 30), dtype=np.float64)
        errors = np.zeros(n_elems, dtype=np.int64)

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
            errors[e] = err

            K_elems[e] = Ke
            f_elems[e] = fe

        return f_elems, K_elems, bool(np.any(errors != 0))

    @njit(parallel=True, fastmath=True, nogil=True)
    def assemble_mesh_c3d10m_hyperelastic_numba(
        node_coords: np.ndarray,
        elem_conn: np.ndarray,
        u_global: np.ndarray,
        elem_mat_types: np.ndarray,
        elem_props: np.ndarray,
        elem_sdvs: np.ndarray,
        dt: float = 1.0,
    ):
        """Parallel mesh assembly of the finite-strain hyperelastic C3D10M."""
        n_elems = elem_conn.shape[0]
        f_elems = np.zeros((n_elems, 30), dtype=np.float64)
        K_elems = np.zeros((n_elems, 30, 30), dtype=np.float64)
        errors = np.zeros(n_elems, dtype=np.int64)

        for e in prange(n_elems):
            coords_e = np.zeros((10, 3), dtype=np.float64)
            u_e = np.zeros(30, dtype=np.float64)
            for i in range(10):
                nid = elem_conn[e, i]
                for j in range(3):
                    coords_e[i, j] = node_coords[nid, j]
                    u_e[3 * i + j] = u_global[3 * nid + j]
            sdvs_e = elem_sdvs[e]
            Ke, fe, err = compute_c3d10m_hyperelastic_element_numba(
                coords_e, u_e, elem_mat_types[e], elem_props[e], sdvs_e, dt)
            errors[e] = err
            K_elems[e] = Ke
            f_elems[e] = fe

        return f_elems, K_elems, bool(np.any(errors != 0))
