"""
cpe4h_numba.py
==============
Numba JIT accelerated 4-node Mixed u-P Hybrid Quadrilateral (CPE4H).
Herrmann (1965) / Simo-Taylor-Pister (1985) mixed variational formulation.
Completely cures volumetric locking for nearly incompressible solids (nu -> 0.5).
Equivalents: Abaqus CPE4H / Ansys Mixed u-P SOLID182.
"""

import math
import numpy as np
from numba import njit, prange

from dispsolver.material3d.numba_materials import (
    material_dispatch_3d,
    _eig3x3_jacobi_numba,
    is_hyperelastic_material,
    MAT_HYPER_VISCOELASTIC,
    MAT_HYPERELASTIC_ARRUDA_BOYCE,
    MAT_HYPERELASTIC_MOONEY_RIVLIN,
)

@njit(fastmath=True)
def _hencky_to_green_gl_numba(eps_voigt: np.ndarray):
    """Convert local small/Hencky strain eps_voigt into genuine Green-Lagrange strain E_voigt
    and deformation gradient F_loc to ensure det(C) > 0 and prevent material explosion under large compression/shear.
    """
    eps_mat = np.zeros((3, 3), dtype=np.float64)
    eps_mat[0, 0] = eps_voigt[0]
    eps_mat[1, 1] = eps_voigt[1]
    eps_mat[2, 2] = eps_voigt[2]
    eps_mat[0, 1] = eps_mat[1, 0] = 0.5 * eps_voigt[3]
    eps_mat[1, 2] = eps_mat[2, 1] = 0.5 * eps_voigt[4]
    eps_mat[2, 0] = eps_mat[0, 2] = 0.5 * eps_voigt[5]

    vals, V = _eig3x3_jacobi_numba(eps_mat)

    exp_vals = np.zeros(3, dtype=np.float64)
    detF = 1.0
    for i in range(3):
        exp_v = np.exp(vals[i])
        exp_vals[i] = exp_v
        detF *= exp_v

    F_loc = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                F_loc[i, j] += V[i, k] * exp_vals[k] * V[j, k]

    C_loc = F_loc.T @ F_loc
    E_gl = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            E_gl[i, j] = 0.5 * (C_loc[i, j] - (1.0 if i == j else 0.0))

    E_voigt = np.zeros(6, dtype=np.float64)
    E_voigt[0] = E_gl[0, 0]
    E_voigt[1] = E_gl[1, 1]
    E_voigt[2] = E_gl[2, 2]
    E_voigt[3] = 2.0 * E_gl[0, 1]
    E_voigt[4] = 2.0 * E_gl[1, 2]
    E_voigt[5] = 2.0 * E_gl[2, 0]

    return E_voigt, F_loc, detF

_GP1D = 1.0 / np.sqrt(3.0)
_GPS = np.array([
    [-_GP1D, -_GP1D],
    [ _GP1D, -_GP1D],
    [ _GP1D,  _GP1D],
    [-_GP1D,  _GP1D],
], dtype=np.float64)
_WTS = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)


@njit(fastmath=True)
def _shape_derivs_cpe4h(xi: float, eta: float) -> np.ndarray:
    dN = np.zeros((2, 4), dtype=np.float64)
    dN[0, 0] = -0.25 * (1.0 - eta)
    dN[0, 1] =  0.25 * (1.0 - eta)
    dN[0, 2] =  0.25 * (1.0 + eta)
    dN[0, 3] = -0.25 * (1.0 + eta)

    dN[1, 0] = -0.25 * (1.0 - xi)
    dN[1, 1] = -0.25 * (1.0 + xi)
    dN[1, 2] =  0.25 * (1.0 + xi)
    dN[1, 3] =  0.25 * (1.0 - xi)
    return dN


@njit(fastmath=False)
def _is_finite_scalar(x: float) -> bool:
    """Finite guard kept outside fastmath so NaN/Inf are never stripped."""
    return np.isfinite(x)


@njit(fastmath=True)
def _compute_cpe4h_tl_q1p0_numba(
    coords: np.ndarray,
    u_elem: np.ndarray,
    mat_type: int,
    props: np.ndarray,
    sdvs: np.ndarray,
    dt: float,
):
    """Exact 2D Total Lagrangian Q1P0 (Simo-Taylor-Pister 1985 / Holzapfel Eq. 6.166)
    for finite-strain hyperelastic materials: frame-invariant, variational (K == K.T == d f / d u),
    free of CR rotation/shear approximations.
    """
    has_error = 0
    dNdX = np.zeros((4, 2, 4), dtype=np.float64)
    dV = np.zeros(4, dtype=np.float64)
    tot_vol = 0.0

    for q in range(4):
        dN = _shape_derivs_cpe4h(_GPS[q, 0], _GPS[q, 1])
        J0 = dN @ coords
        det0 = J0[0, 0] * J0[1, 1] - J0[0, 1] * J0[1, 0]
        if not (det0 > 1e-14) or not _is_finite_scalar(det0):
            return np.zeros(8, dtype=np.float64), np.zeros((8, 8), dtype=np.float64), 1
        invJ00 = J0[1, 1] / det0
        invJ01 = -J0[0, 1] / det0
        invJ10 = -J0[1, 0] / det0
        invJ11 = J0[0, 0] / det0
        for a in range(4):
            dNdX[q, 0, a] = invJ00 * dN[0, a] + invJ01 * dN[1, a]
            dNdX[q, 1, a] = invJ10 * dN[0, a] + invJ11 * dN[1, a]
        dV[q] = det0 * _WTS[q]
        tot_vol += dV[q]

    I3 = np.eye(3, dtype=np.float64)
    sdv0 = np.zeros(sdvs.shape[1] if sdvs is not None and sdvs.ndim == 2 else 8, dtype=np.float64)
    _S0, C0, _sd0, e0 = material_dispatch_3d(
        mat_type, props, sdv0, np.zeros(6, dtype=np.float64), I3, 1.0, dt
    )
    if e0 != 0:
        return np.zeros(8, dtype=np.float64), np.zeros((8, 8), dtype=np.float64), 1
    K_bulk = (C0[0, 0] + C0[1, 1] + C0[2, 2] + 2.0 * (C0[0, 1] + C0[0, 2] + C0[1, 2])) / 9.0

    F_all = np.zeros((4, 3, 3), dtype=np.float64)
    J_all = np.zeros(4, dtype=np.float64)
    g_vol = np.zeros(8, dtype=np.float64)
    J_bar = 0.0

    for q in range(4):
        F00 = 1.0; F01 = 0.0; F10 = 0.0; F11 = 1.0
        for a in range(4):
            ux = u_elem[2 * a + 0]
            uy = u_elem[2 * a + 1]
            nx = dNdX[q, 0, a]
            ny = dNdX[q, 1, a]
            F00 += ux * nx; F01 += ux * ny
            F10 += uy * nx; F11 += uy * ny
        Jq = F00 * F11 - F01 * F10
        if not (Jq > 1e-12) or not _is_finite_scalar(Jq):
            return np.zeros(8, dtype=np.float64), np.zeros((8, 8), dtype=np.float64), 1
        F_all[q, 0, 0] = F00; F_all[q, 0, 1] = F01
        F_all[q, 1, 0] = F10; F_all[q, 1, 1] = F11
        F_all[q, 2, 2] = 1.0
        J_all[q] = Jq
        J_bar += Jq * dV[q]
        for a in range(4):
            nx = dNdX[q, 0, a]
            ny = dNdX[q, 1, a]
            g_vol[2 * a + 0] += (F11 * nx - F10 * ny) * dV[q]
            g_vol[2 * a + 1] += (-F01 * nx + F00 * ny) * dV[q]

    J_bar /= tot_vol
    if not (J_bar > 1e-12) or not _is_finite_scalar(J_bar):
        return np.zeros(8, dtype=np.float64), np.zeros((8, 8), dtype=np.float64), 1

    fe = np.zeros(8, dtype=np.float64)
    Ke = np.zeros((8, 8), dtype=np.float64)

    for q in range(4):
        F00 = F_all[q, 0, 0]; F01 = F_all[q, 0, 1]
        F10 = F_all[q, 1, 0]; F11 = F_all[q, 1, 1]
        Jq = J_all[q]

        C00 = F00 * F00 + F10 * F10
        C01 = F00 * F01 + F10 * F11
        C11 = F01 * F01 + F11 * F11
        detC2 = C00 * C11 - C01 * C01
        if not (detC2 > 1e-24) or not _is_finite_scalar(detC2):
            return np.zeros(8, dtype=np.float64), np.zeros((8, 8), dtype=np.float64), 1

        Cinv00 = C11 / detC2
        Cinv11 = C00 / detC2
        Cinv01 = -C01 / detC2
        Cinv22 = 1.0

        Jm23 = Jq ** (-2.0 / 3.0)
        Jm13 = Jq ** (-1.0 / 3.0)
        F_bar = np.zeros((3, 3), dtype=np.float64)
        F_bar[0, 0] = Jm13 * F00; F_bar[0, 1] = Jm13 * F01
        F_bar[1, 0] = Jm13 * F10; F_bar[1, 1] = Jm13 * F11
        F_bar[2, 2] = Jm13

        Cb00 = Jm23 * C00
        Cb11 = Jm23 * C11
        Cb22 = Jm23
        Cb01 = Jm23 * C01

        E_bar_v = np.zeros(6, dtype=np.float64)
        E_bar_v[0] = 0.5 * (Cb00 - 1.0)
        E_bar_v[1] = 0.5 * (Cb11 - 1.0)
        E_bar_v[2] = 0.5 * (Cb22 - 1.0)
        E_bar_v[3] = Cb01

        if sdvs is not None and len(sdvs) > q:
            sdv_pt = sdvs[q].copy()
        else:
            sdv_pt = np.zeros(8, dtype=np.float64)

        S_bar_v, C_bar6, sdv_new, mat_err = material_dispatch_3d(
            mat_type, props, sdv_pt, E_bar_v, F_bar, 1.0, dt
        )
        if mat_err != 0:
            has_error = 1
        if sdvs is not None and len(sdvs) > q:
            for s_i in range(min(len(sdv_new), len(sdvs[q]))):
                sdvs[q, s_i] = sdv_new[s_i]

        Sb00 = S_bar_v[0]; Sb11 = S_bar_v[1]; Sb22 = S_bar_v[2]; Sb01 = S_bar_v[3]
        tr_SC = Sb00 * Cb00 + Sb11 * Cb11 + Sb22 * Cb22 + 2.0 * Sb01 * Cb01

        Siso00 = Jm23 * Sb00 - (tr_SC / 3.0) * Cinv00
        Siso11 = Jm23 * Sb11 - (tr_SC / 3.0) * Cinv11
        Siso22 = Jm23 * Sb22 - (tr_SC / 3.0) * Cinv22
        Siso01 = Jm23 * Sb01 - (tr_SC / 3.0) * Cinv01

        P00 = F00 * Siso00 + F01 * Siso01
        P01 = F00 * Siso01 + F01 * Siso11
        P10 = F10 * Siso00 + F11 * Siso01
        P11 = F10 * Siso01 + F11 * Siso11
        for a in range(4):
            nx = dNdX[q, 0, a]
            ny = dNdX[q, 1, a]
            fe[2 * a + 0] += (P00 * nx + P01 * ny) * dV[q]
            fe[2 * a + 1] += (P10 * nx + P11 * ny) * dV[q]

        C_bar4 = np.zeros((4, 4), dtype=np.float64)
        for r in range(4):
            for c in range(4):
                C_bar4[r, c] = C_bar6[r, c]

        # Strip un-pushed scalar vol_boost from MAT_HYPER_VISCOELASTIC so the isochoric
        # fourth-order projection operates purely on deviatoric + logarithmic terms.
        if mat_type == MAT_HYPER_VISCOELASTIC:
            n_t = int(props[4])
            if n_t < 1:
                n_t = 1
            elif n_t > 6:
                n_t = 6
            bm = int(props[0])
            if bm == MAT_HYPERELASTIC_ARRUDA_BOYCE or bm == MAT_HYPERELASTIC_MOONEY_RIVLIN:
                vol_k = props[3]
            else:
                vol_k = props[2]
            dt_safe = dt if dt > 1e-12 else 1e-12
            sg = 0.0
            gf = 0.0
            for m in range(n_t):
                gm = props[5 + 2 * m]
                tm = props[6 + 2 * m]
                if tm < 1e-12:
                    tm = 1e-12
                sg += gm
                xi = dt_safe / tm
                gm_f = 1.0 if xi < 1e-12 else (1.0 - math.exp(-xi)) / xi
                gf += gm * gm_f
            fv = (1.0 - sg) + gf
            vb = (1.0 - fv) * vol_k
            for r in range(3):
                for c in range(3):
                    C_bar4[r, c] -= vb

        for r in range(4):
            for c in range(r + 1, 4):
                avg_c = 0.5 * (C_bar4[r, c] + C_bar4[c, r])
                C_bar4[r, c] = avg_c
                C_bar4[c, r] = avg_c

        c_strain = np.array([C00, C11, 1.0, 2.0 * C01], dtype=np.float64)
        cinv_s = np.array([Cinv00, Cinv11, Cinv22, Cinv01], dtype=np.float64)
        s_iso_v = np.array([Siso00, Siso11, Siso22, Siso01], dtype=np.float64)

        P_left = np.eye(4, dtype=np.float64)
        for r in range(4):
            for c in range(4):
                P_left[r, c] -= (cinv_s[r] * c_strain[c]) / 3.0

        M_odot = np.zeros((4, 4), dtype=np.float64)
        M_odot[0, 0] = 2.0 * Cinv00 * Cinv00
        M_odot[1, 1] = 2.0 * Cinv11 * Cinv11
        M_odot[2, 2] = 2.0 * Cinv22 * Cinv22
        M_odot[0, 1] = M_odot[1, 0] = 2.0 * Cinv01 * Cinv01
        M_odot[0, 3] = M_odot[3, 0] = 2.0 * Cinv00 * Cinv01
        M_odot[1, 3] = M_odot[3, 1] = 2.0 * Cinv11 * Cinv01
        M_odot[3, 3] = Cinv00 * Cinv11 + Cinv01 * Cinv01

        PC = P_left @ C_bar4
        C_iso4 = np.zeros((4, 4), dtype=np.float64)
        Jm43 = Jm23 * Jm23
        for r in range(4):
            for c in range(4):
                acc = 0.0
                for k in range(4):
                    acc += PC[r, k] * P_left[c, k]
                C_iso4[r, c] = (
                    Jm43 * acc
                    + (2.0 / 3.0) * tr_SC * (0.5 * M_odot[r, c] - (cinv_s[r] * cinv_s[c]) / 3.0)
                    - (2.0 / 3.0) * (cinv_s[r] * s_iso_v[c] + s_iso_v[r] * cinv_s[c])
                )

        BNL = np.zeros((4, 8), dtype=np.float64)
        for a in range(4):
            nx = dNdX[q, 0, a]
            ny = dNdX[q, 1, a]
            BNL[0, 2 * a + 0] = F00 * nx; BNL[0, 2 * a + 1] = F10 * nx
            BNL[1, 2 * a + 0] = F01 * ny; BNL[1, 2 * a + 1] = F11 * ny
            BNL[3, 2 * a + 0] = F00 * ny + F01 * nx
            BNL[3, 2 * a + 1] = F10 * ny + F11 * nx

        CB = C_iso4 @ BNL
        for i in range(8):
            for j in range(8):
                Ke[i, j] += (
                    BNL[0, i] * CB[0, j]
                    + BNL[1, i] * CB[1, j]
                    + BNL[2, i] * CB[2, j]
                    + BNL[3, i] * CB[3, j]
                ) * dV[q]

        for a in range(4):
            nax = dNdX[q, 0, a]; nay = dNdX[q, 1, a]
            for b in range(4):
                nbx = dNdX[q, 0, b]; nby = dNdX[q, 1, b]
                kg = (
                    nax * (Siso00 * nbx + Siso01 * nby)
                    + nay * (Siso01 * nbx + Siso11 * nby)
                ) * dV[q]
                Ke[2 * a + 0, 2 * b + 0] += kg
                Ke[2 * a + 1, 2 * b + 1] += kg

    lnJb = math.log(J_bar)
    p_bar = K_bulk * lnJb / J_bar
    Upp = K_bulk * (1.0 - lnJb) / (J_bar * J_bar)
    scale_v = Upp / tot_vol
    for i in range(8):
        fe[i] += p_bar * g_vol[i]
        for j in range(8):
            Ke[i, j] += scale_v * g_vol[i] * g_vol[j]

    for q in range(4):
        for a in range(4):
            nax = dNdX[q, 0, a]; nay = dNdX[q, 1, a]
            for b in range(4):
                nbx = dNdX[q, 0, b]; nby = dNdX[q, 1, b]
                val = p_bar * (nax * nby - nay * nbx) * dV[q]
                Ke[2 * a + 0, 2 * b + 1] += val
                Ke[2 * b + 1, 2 * a + 0] += val

    return fe, Ke, has_error


@njit(fastmath=True)
def compute_cpe4h_element_numba(
    coords: np.ndarray,      # (4, 2)
    u_elem: np.ndarray,      # (8,)
    mat_type: int,
    props: np.ndarray,       # material properties (layout depends on mat_type)
    sdvs: np.ndarray,        # (4, n_sdv), updated in place
    dt: float,
    elem_controls: np.ndarray = None
):
    """
    8x8 tangent Ke and 8-element fe of one CPE4H element: constant pressure (Q1P0), any material.

    The strain every Gauss point hands to the material is  eps* = eps + (D/3) (1, 1, 1, 0)  with
    D = eps_vol_avg - eps_vol(point): the local DEVIATORIC strain of the plane-strain state (so eps_zz picks up
    the out-of-plane part, -eps_vol/3) plus the element-AVERAGE volumetric strain. For a linear elastic material
    this is exactly the classical Q1P0 element (deviatoric energy at the Gauss points, K eps_vol_avg^2 V / 2 for
    the volume); for any other material the stress and tangent come from the same 3D material dispatch as every
    other element, so plasticity, hyperelasticity and their state variables work.

    eps* = B* u with B* = B + (Bvol_avg - Bvol)/3 on the xx, yy rows and (Bvol_avg - Bvol)/3 on the zz row, so
    f = int B*^T sigma* dV and K = int B*^T C* B* dV are the exact derivative pair.
    """
    if is_hyperelastic_material(mat_type):
        return _compute_cpe4h_tl_q1p0_numba(coords, u_elem, mat_type, props, sdvs, dt)

    has_error = 0
    B = np.zeros((4, 3, 8), dtype=np.float64)      # standard rows xx, yy, xy per Gauss point
    dV = np.zeros(4, dtype=np.float64)
    bvol_avg = np.zeros(8, dtype=np.float64)
    tot_vol = 0.0

    for q in range(4):
        dN_dxi = _shape_derivs_cpe4h(_GPS[q, 0], _GPS[q, 1])
        J = dN_dxi @ coords
        detJ = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
        if detJ <= 1e-14:
            has_error = 1
            detJ = 1e-14

        invJ00 = J[1, 1] / detJ
        invJ01 = -J[0, 1] / detJ
        invJ10 = -J[1, 0] / detJ
        invJ11 = J[0, 0] / detJ
        for a in range(4):
            dx = invJ00 * dN_dxi[0, a] + invJ01 * dN_dxi[1, a]
            dy = invJ10 * dN_dxi[0, a] + invJ11 * dN_dxi[1, a]
            B[q, 0, 2 * a + 0] = dx
            B[q, 1, 2 * a + 1] = dy
            B[q, 2, 2 * a + 0] = dy
            B[q, 2, 2 * a + 1] = dx
            bvol_avg[2 * a + 0] += dx * detJ * _WTS[q]
            bvol_avg[2 * a + 1] += dy * detJ * _WTS[q]
        dV[q] = detJ * _WTS[q]
        tot_vol += dV[q]

    for m in range(8):
        bvol_avg[m] /= tot_vol

    fe = np.zeros(8, dtype=np.float64)
    Ke = np.zeros((8, 8), dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)
    Bs = np.zeros((4, 8), dtype=np.float64)        # rows xx, yy, zz, xy of eps*
    hyper = is_hyperelastic_material(mat_type)

    # Hyperelastic laws: the Gauss points carry the DEVIATORIC stress and the element carries the pressure
    # K_bulk * eps_vol_avg. K_bulk is the material's own reference bulk modulus (1^T C 1 / 9 at zero strain),
    # not a props slot: Neo-Hookean accepts [C10, D1], [E, nu] and [mu, K], J2 has nu in slot 1. It is a
    # constant, so f and K stay an exact derivative pair.
    K_bulk = 0.0
    if hyper:
        sdv0 = np.zeros(sdvs.shape[1] if sdvs is not None and sdvs.ndim == 2 else 8, dtype=np.float64)
        _S0, C0, _sd0, _e0 = material_dispatch_3d(mat_type, props, sdv0, np.zeros(6, dtype=np.float64), I3, 1.0, dt)
        K_bulk = (C0[0, 0] + C0[1, 1] + C0[2, 2] + 2.0 * (C0[0, 1] + C0[0, 2] + C0[1, 2])) / 9.0
    for q in range(4):
        for m in range(8):
            d = (bvol_avg[m] - B[q, 0, m] - B[q, 1, m]) / 3.0
            Bs[0, m] = B[q, 0, m] + d
            Bs[1, m] = B[q, 1, m] + d
            Bs[2, m] = d
            Bs[3, m] = B[q, 2, m]
        eps = Bs @ u_elem
        E_voigt = np.zeros(6, dtype=np.float64)
        E_voigt[0] = eps[0]
        E_voigt[1] = eps[1]
        E_voigt[2] = eps[2]
        E_voigt[3] = eps[3]
        if hyper:
            E_gl_voigt, F_loc, detF = _hencky_to_green_gl_numba(E_voigt)
        else:
            # small-strain laws (linear elastic, J2 family) take the strain as it is
            E_gl_voigt = E_voigt
            F_loc = I3
            detF = 1.0
        sdv_pt = sdvs[q] if sdvs is not None and len(sdvs) > q else np.zeros(8, dtype=np.float64)
        S, C6, sdv_new, mat_err = material_dispatch_3d(mat_type, props, sdv_pt, E_gl_voigt, F_loc, detF, dt)
        if mat_err != 0:
            has_error = 1
        if sdvs is not None and len(sdvs) > q:
            for s_i in range(min(len(sdv_new), len(sdvs[q]))):
                sdvs[q, s_i] = sdv_new[s_i]

        if hyper:
            tr_S = (S[0] + S[1] + S[2]) / 3.0
            S_use0 = S[0] - tr_S
            S_use1 = S[1] - tr_S
            S_use2 = S[2] - tr_S
            S_use3 = S[3]

            # dS_dev/d eps = P_dev C6 dE/d eps : the material tangent is dS/dE, and the strain it sees is
            # E(eps), so the chain factor dE/d eps (central difference of the conversion, 4 columns) is part
            # of the tangent. Without it K is off by O(eps) (3-7% at 5% strain) and Newton loses its rate.
            dEde = np.zeros((6, 4), dtype=np.float64)
            for c in range(4):
                h_c = 1.0e-7
                e_p = E_voigt.copy()
                e_m = E_voigt.copy()
                e_p[c] += h_c
                e_m[c] -= h_c
                E_p, _F1, _d1 = _hencky_to_green_gl_numba(e_p)
                E_m, _F2, _d2 = _hencky_to_green_gl_numba(e_m)
                for r in range(6):
                    dEde[r, c] = (E_p[r] - E_m[r]) / (2.0 * h_c)
            C4 = np.zeros((4, 4), dtype=np.float64)
            for r in range(4):
                for c in range(4):
                    acc = 0.0
                    for k in range(6):
                        acc += C6[r, k] * dEde[k, c]
                    C4[r, c] = acc
            P_dev = np.eye(4, dtype=np.float64)
            for r in range(3):
                for c in range(3):
                    P_dev[r, c] -= 1.0 / 3.0
            C4 = P_dev @ C4
        else:
            S_use0 = S[0]
            S_use1 = S[1]
            S_use2 = S[2]
            S_use3 = S[3]
            C4 = np.zeros((4, 4), dtype=np.float64)
            for r in range(4):
                for c in range(4):
                    C4[r, c] = C6[r, c]

        for i in range(8):
            fe[i] += (Bs[0, i] * S_use0 + Bs[1, i] * S_use1 + Bs[2, i] * S_use2 + Bs[3, i] * S_use3) * dV[q]

        CB = C4 @ Bs
        for i in range(8):
            for j in range(8):
                Ke[i, j] += (Bs[0, i] * CB[0, j] + Bs[1, i] * CB[1, j] + Bs[2, i] * CB[2, j] + Bs[3, i] * CB[3, j]) * dV[q]

    if hyper:
        eps_vol_mean = 0.0
        for m in range(8):
            eps_vol_mean += bvol_avg[m] * u_elem[m]
        p_mean = K_bulk * eps_vol_mean
        for i in range(8):
            fe[i] += bvol_avg[i] * p_mean * tot_vol
            for j in range(8):
                Ke[i, j] += bvol_avg[i] * bvol_avg[j] * (K_bulk * tot_vol)

    return fe, Ke, has_error


@njit(parallel=True, fastmath=True)
def assemble_mesh_cpe4h_numba(
    node_coords_all: np.ndarray,
    elem_conn: np.ndarray,
    u_global: np.ndarray,
    elem_mat_types: np.ndarray,
    elem_props: np.ndarray,
    elem_sdvs: np.ndarray,
    dt: float,
    elem_controls: np.ndarray = None,
    elem_stress_init: np.ndarray = None
):
    n_elems = elem_conn.shape[0]
    f_elems = np.zeros((n_elems, 8), dtype=np.float64)
    k_elems = np.zeros((n_elems, 8, 8), dtype=np.float64)
    errors = np.zeros(n_elems, dtype=np.int32)

    for e in prange(n_elems):
        conn_e = elem_conn[e]
        coords_e = np.zeros((4, 2), dtype=np.float64)
        u_e = np.zeros(8, dtype=np.float64)
        for i in range(4):
            nid = conn_e[i]
            coords_e[i, 0] = node_coords_all[nid, 0]
            coords_e[i, 1] = node_coords_all[nid, 1]
            u_e[2 * i + 0] = u_global[2 * nid + 0]
            u_e[2 * i + 1] = u_global[2 * nid + 1]

        m_type = elem_mat_types[e]
        props_e = elem_props[e]
        sdvs_e = elem_sdvs[e]
        ctrl_e = elem_controls[e] if elem_controls is not None else None

        fe, Ke, err = compute_cpe4h_element_numba(coords_e, u_e, m_type, props_e, sdvs_e, dt, ctrl_e)
        f_elems[e] = fe
        k_elems[e] = Ke
        errors[e] = err

    has_error = int(np.sum(errors) > 0)
    return f_elems, k_elems, has_error
