"""
numba_materials.py
==================
Data-Oriented Material Dispatcher for 3D Non-Linear Numba Assembly.
Provides a unified interface decoupling kinematics from constitutive laws.
"""

import numpy as np
from numba import njit

# Material Type Constants
MAT_LINEAR_ELASTIC = 0
MAT_HYPERELASTIC_NEOHOOKEAN = 1
MAT_NEO_HOOKEAN = MAT_HYPERELASTIC_NEOHOOKEAN
MAT_J2_PLASTICITY = 2
MAT_VISCOELASTIC_PRONY = 3
MAT_HYPERELASTIC_ARRUDA_BOYCE = 4
MAT_ARRUDA_BOYCE = MAT_HYPERELASTIC_ARRUDA_BOYCE
MAT_HYPERELASTIC_YEOH = 5
MAT_YEOH = MAT_HYPERELASTIC_YEOH
MAT_HYPER_VISCOELASTIC = 6
MAT_J2_PLASTICITY_NONLINEAR = 7
MAT_HYPERELASTIC_MOONEY_RIVLIN = 8
MAT_MOONEY_RIVLIN = MAT_HYPERELASTIC_MOONEY_RIVLIN
MAT_HYPERELASTIC_OGDEN = 9
MAT_OGDEN = MAT_HYPERELASTIC_OGDEN
MAT_HYPERELASTIC_POLYNOMIAL = 10
MAT_POLYNOMIAL = MAT_HYPERELASTIC_POLYNOMIAL
MAT_HYPERELASTIC_MARLOW = 11
MAT_MARLOW = MAT_HYPERELASTIC_MARLOW
MAT_J2_PLASTICITY_TABULAR = 12
MAT_RADIOSS_LAW36 = MAT_J2_PLASTICITY_TABULAR
MAT_J2_DUCTILE_DAMAGE = 13
MAT_DRUCKER_PRAGER = 14
MAT_CONCRETE_DP = 15
MAT_ORTHOTROPIC_CYLINDRICAL = 17
MAT_COHESIVE = 18
MAT_CUSTOM_ELASTIC = 99

# Section-controls code for "HOURGLASS= not given": the Keywords Guide default (STIFFNESS, but ENHANCED for
# hyperelastic materials) is resolved per material inside the reduced-integration kernels.
HG_UNSET = 3.0

@njit(fastmath=True, cache=True)
def get_default_sdv_count(mat_type: int) -> int:
    """Return the number of state-dependent variables (SDVs) needed per integration point."""
    if mat_type == MAT_LINEAR_ELASTIC:
        return 0
    elif mat_type == MAT_HYPERELASTIC_NEOHOOKEAN:
        return 0
    elif mat_type == MAT_HYPERELASTIC_ARRUDA_BOYCE:
        return 0
    elif mat_type == MAT_HYPERELASTIC_YEOH:
        return 0
    elif mat_type == MAT_HYPERELASTIC_MOONEY_RIVLIN:
        return 0
    elif mat_type == MAT_HYPERELASTIC_OGDEN:
        return 0
    elif mat_type == MAT_HYPERELASTIC_POLYNOMIAL:
        return 0
    elif mat_type == MAT_HYPERELASTIC_MARLOW:
        return 0
    elif mat_type == MAT_J2_PLASTICITY:
        return 13  # plastic_strain_tensor (6), eq_plastic_strain (1), backstress (6)
    elif mat_type == MAT_J2_PLASTICITY_NONLINEAR:
        return 7  # eq_plastic_strain (1), plastic_strain_tensor (6)
    elif mat_type == MAT_J2_PLASTICITY_TABULAR:
        return 8  # plastic_strain_tensor (6), eq_plastic_strain (1), is_failed flag (1)
    elif mat_type == MAT_J2_DUCTILE_DAMAGE:
        return 10  # ep tensor (6), eq_p (1), omega_D (1), u_bar (1), D (1)
    elif mat_type == MAT_DRUCKER_PRAGER:
        return 7  # ep tensor (6), eq_p (1)
    elif mat_type == MAT_CONCRETE_DP:
        return 10  # ep (6), ec_in (1), et_in (1), dt (1), dc (1)
    elif mat_type == MAT_VISCOELASTIC_PRONY:
        return 12  # viscous history tensor h_1 (6) + prev elastic deviatoric stress (6)
    elif mat_type == MAT_HYPER_VISCOELASTIC:
        # Up to 6 Prony terms: 6 * 6 = 36 overstress components + 6 previous elastic deviatoric stress = 42
        return 42
    elif mat_type == MAT_ORTHOTROPIC_CYLINDRICAL:
        return 0
    elif mat_type == MAT_COHESIVE:
        return 9
    elif mat_type == MAT_CUSTOM_ELASTIC:
        return 0
    return 0


@njit(fastmath=True, cache=True)
def _inv_and_det_c(C: np.ndarray):
    """Compute determinant, inverse, and trace of 3x3 symmetric tensor C."""
    c00 = C[0, 0]; c01 = C[0, 1]; c02 = C[0, 2]
    c10 = C[1, 0]; c11 = C[1, 1]; c12 = C[1, 2]
    c20 = C[2, 0]; c21 = C[2, 1]; c22 = C[2, 2]

    cof00 = c11 * c22 - c12 * c21
    cof01 = -(c10 * c22 - c12 * c20)
    cof02 = c10 * c21 - c11 * c20
    detC = c00 * cof00 + c01 * cof01 + c02 * cof02
    if detC < 1e-12:
        detC = 1e-12
    J = np.sqrt(detC)

    inv_detC = 1.0 / detC
    Cinv = np.empty((3, 3), dtype=np.float64)
    Cinv[0, 0] = cof00 * inv_detC
    Cinv[0, 1] = -(c01 * c22 - c02 * c21) * inv_detC
    Cinv[0, 2] = (c01 * c12 - c02 * c11) * inv_detC
    Cinv[1, 0] = cof01 * inv_detC
    Cinv[1, 1] = (c00 * c22 - c02 * c20) * inv_detC
    Cinv[1, 2] = -(c00 * c12 - c02 * c10) * inv_detC
    Cinv[2, 0] = cof02 * inv_detC
    Cinv[2, 1] = -(c00 * c21 - c01 * c20) * inv_detC
    Cinv[2, 2] = (c00 * c11 - c01 * c10) * inv_detC

    trC = c00 + c11 + c22
    return J, detC, Cinv, trC


@njit(fastmath=True, cache=True)
def _eigh_sym3(a00: float, a11: float, a22: float,
               a01: float, a02: float, a12: float):
    """Eigenvalues + orthonormal eigenvectors of a symmetric 3x3 matrix.

    Cyclic Jacobi (~machine precision). Used for frame-exact principal
    values (concrete tension weight): the old closed form only diagonalised
    the in-plane 2x2 block and ignored the out-of-plane shears, which made
    the weight rotation-dependent. Eigenvectors feed the consistent tangent
    (tension-weight sensitivity via d li = v_i^T dA v_i).
    """
    a = np.zeros((3, 3), dtype=np.float64)
    a[0, 0] = a00
    a[1, 1] = a11
    a[2, 2] = a22
    a[0, 1] = a[1, 0] = a01
    a[0, 2] = a[2, 0] = a02
    a[1, 2] = a[2, 1] = a12
    v = np.zeros((3, 3), dtype=np.float64)
    v[0, 0] = 1.0
    v[1, 1] = 1.0
    v[2, 2] = 1.0
    for _ in range(12):
        for pq_pair in ((0, 1), (0, 2), (1, 2)):
            p = pq_pair[0]
            q = pq_pair[1]
            apq = a[p, q]
            if apq == 0.0:
                continue
            app = a[p, p]
            aqq = a[q, q]
            theta = 0.5 * (aqq - app) / apq
            t = 1.0 / (abs(theta) + np.sqrt(theta * theta + 1.0))
            if theta < 0.0:
                t = -t
            c = 1.0 / np.sqrt(t * t + 1.0)
            s = t * c
            for r in range(3):
                if r != p and r != q:
                    arp = a[r, p]
                    arq = a[r, q]
                    a[r, p] = c * arp - s * arq
                    a[p, r] = a[r, p]
                    a[r, q] = s * arp + c * arq
                    a[q, r] = a[r, q]
            a[p, p] = c * c * app - 2.0 * c * s * apq + s * s * aqq
            a[q, q] = s * s * app + 2.0 * c * s * apq + c * c * aqq
            a[p, q] = 0.0
            a[q, p] = 0.0
            for r in range(3):
                vrp = v[r, p]
                vrq = v[r, q]
                v[r, p] = c * vrp - s * vrq
                v[r, q] = s * vrp + c * vrq
    return a[0, 0], a[1, 1], a[2, 2], v


@njit(fastmath=True, cache=True)
def _neohookean_pk2_voigt(E_voigt: np.ndarray, mu: float, K: float) -> np.ndarray:
    """PK2 stress for genuine compressible Neo-Hookean:
        W(C) = (mu/2)*(J^(-2/3)*tr(C) - 3) + (K/2)*(J-1)^2
    """
    C = np.empty((3, 3), dtype=np.float64)
    C[0, 0] = 1.0 + 2.0 * E_voigt[0]
    C[1, 1] = 1.0 + 2.0 * E_voigt[1]
    C[2, 2] = 1.0 + 2.0 * E_voigt[2]
    C[0, 1] = C[1, 0] = E_voigt[3]
    C[1, 2] = C[2, 1] = E_voigt[4]
    C[2, 0] = C[0, 2] = E_voigt[5]

    J, detC, Cinv, trC = _inv_and_det_c(C)

    Jm23 = J ** (-2.0 / 3.0)
    vol_scale = K * J * (J - 1.0)

    S = np.empty((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            ident = 1.0 if i == j else 0.0
            S[i, j] = mu * Jm23 * (ident - (trC / 3.0) * Cinv[i, j]) + vol_scale * Cinv[i, j]

    S_voigt = np.empty(6, dtype=np.float64)
    S_voigt[0] = S[0, 0]
    S_voigt[1] = S[1, 1]
    S_voigt[2] = S[2, 2]
    S_voigt[3] = S[0, 1]
    S_voigt[4] = S[1, 2]
    S_voigt[5] = S[2, 0]
    return S_voigt


@njit(fastmath=True, cache=True)
def _arruda_boyce_pk2_voigt(E_voigt: np.ndarray, mu: float, lambda_m: float, K: float) -> np.ndarray:
    """PK2 stress for genuine compressible Arruda-Boyce (8-chain) model:
        W_dev = mu * sum_{k=1}^5 [ C_k / lambda_m^{2(k-1)} * (I_bar_1^k - 3^k) ]
        W_vol = (K/2) * ((J^2-1)/2 - ln J)      [Abaqus AB, K = 2/D1]

    Stress: S = 2 dW/dC (the factor 2 was missing -> deviatoric stress
    exactly half, A18):
        S = 2 mu J^{-2/3} phi (I - (I1/3)*Cinv) + (K/2)*(J^2-1)*Cinv
        where phi = sum_{k=1}^5 [ k * C_k / lambda_m^{2(k-1)} * I_bar_1^{k-1} ]

    Reference:
        Arruda, E.M. & Boyce, M.C. (1993). J. Mech. Phys. Solids, 41(2), 389-412.
    """
    C = np.empty((3, 3), dtype=np.float64)
    C[0, 0] = 1.0 + 2.0 * E_voigt[0]
    C[1, 1] = 1.0 + 2.0 * E_voigt[1]
    C[2, 2] = 1.0 + 2.0 * E_voigt[2]
    C[0, 1] = C[1, 0] = E_voigt[3]
    C[1, 2] = C[2, 1] = E_voigt[4]
    C[2, 0] = C[0, 2] = E_voigt[5]

    J, detC, Cinv, trC = _inv_and_det_c(C)

    Jm23 = J ** (-2.0 / 3.0)
    I1_bar = Jm23 * trC

    # Arruda-Boyce coefficients C_1..C_5
    c1 = 0.5
    c2 = 1.0 / 20.0
    c3 = 11.0 / 1050.0
    c4 = 19.0 / 7000.0
    c5 = 519.0 / 673750.0

    lm2 = lambda_m * lambda_m
    lm4 = lm2 * lm2
    lm6 = lm4 * lm2
    lm8 = lm6 * lm2

    # phi = dW_dev / dI1_bar / mu
    # k=1: 1 * c1
    # k=2: 2 * c2 / lm2 * I1_bar
    # k=3: 3 * c3 / lm4 * I1_bar^2
    # k=4: 4 * c4 / lm6 * I1_bar^3
    # k=5: 5 * c5 / lm8 * I1_bar^4
    phi = (
        c1
        + (2.0 * c2 / lm2) * I1_bar
        + (3.0 * c3 / lm4) * (I1_bar * I1_bar)
        + (4.0 * c4 / lm6) * (I1_bar * I1_bar * I1_bar)
        + (5.0 * c5 / lm8) * (I1_bar * I1_bar * I1_bar * I1_bar)
    )

    # S_vol = (K/2)*(J^2-1)*Cinv  [Abaqus U_vol = (1/D)((J^2-1)/2 - lnJ), K = 2/D1]
    vol_scale = 0.5 * K * (J * J - 1.0)

    S = np.empty((3, 3), dtype=np.float64)
    dev_factor = 2.0 * mu * Jm23 * phi
    for i in range(3):
        for j in range(3):
            ident = 1.0 if i == j else 0.0
            S[i, j] = dev_factor * (ident - (trC / 3.0) * Cinv[i, j]) + vol_scale * Cinv[i, j]

    S_voigt = np.empty(6, dtype=np.float64)
    S_voigt[0] = S[0, 0]
    S_voigt[1] = S[1, 1]
    S_voigt[2] = S[2, 2]
    S_voigt[3] = S[0, 1]
    S_voigt[4] = S[1, 2]
    S_voigt[5] = S[2, 0]
    return S_voigt


@njit(fastmath=True, cache=True)
def _yeoh_pk2_voigt(
    E_voigt: np.ndarray,
    c10: float, c20: float, c30: float,
    d1: float, d2: float, d3: float
) -> np.ndarray:
    """PK2 stress for genuine Yeoh 3-term polynomial model:
        W_dev = c10*(I_bar_1 - 3) + c20*(I_bar_1 - 3)^2 + c30*(I_bar_1 - 3)^3
        W_vol = (1/d1)*(J-1)^2 + (1/d2)*(J-1)^4 + (1/d3)*(J-1)^6

    Stress:
        S = 2*dW/dC = 2 * (dW_dev/dI_bar_1) * (dI_bar_1/dC) + (dW_vol/dJ) * (dJ/dC)
        dW_vol/dJ = 2*(J-1)/d1 + 4*(J-1)^3/d2 + 6*(J-1)^5/d3
        dJ/dC = 0.5 * J * Cinv
        => S_vol = J * (dW_vol/dJ) * Cinv

    Reference:
        Yeoh, O.H. (1990). Rubber Chemistry and Technology, 63(5), 792-805.
    """
    C = np.empty((3, 3), dtype=np.float64)
    C[0, 0] = 1.0 + 2.0 * E_voigt[0]
    C[1, 1] = 1.0 + 2.0 * E_voigt[1]
    C[2, 2] = 1.0 + 2.0 * E_voigt[2]
    C[0, 1] = C[1, 0] = E_voigt[3]
    C[1, 2] = C[2, 1] = E_voigt[4]
    C[2, 0] = C[0, 2] = E_voigt[5]

    J, detC, Cinv, trC = _inv_and_det_c(C)

    Jm23 = J ** (-2.0 / 3.0)
    I1_bar = Jm23 * trC
    Ibar_m3 = I1_bar - 3.0

    # dW_dev / dI_bar_1
    psi_dev = c10 + 2.0 * c20 * Ibar_m3 + 3.0 * c30 * (Ibar_m3 * Ibar_m3)

    # Volumetric derivative dW_vol / dJ
    Jm1 = J - 1.0
    dW_vol_dJ = 0.0
    if abs(d1) > 1e-15:
        dW_vol_dJ += (2.0 * Jm1) / d1
    if abs(d2) > 1e-15:
        dW_vol_dJ += (4.0 * (Jm1 ** 3)) / d2
    if abs(d3) > 1e-15:
        dW_vol_dJ += (6.0 * (Jm1 ** 5)) / d3

    vol_scale = J * dW_vol_dJ
    dev_factor = 2.0 * psi_dev * Jm23

    S = np.empty((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            ident = 1.0 if i == j else 0.0
            S[i, j] = dev_factor * (ident - (trC / 3.0) * Cinv[i, j]) + vol_scale * Cinv[i, j]

    S_voigt = np.empty(6, dtype=np.float64)
    S_voigt[0] = S[0, 0]
    S_voigt[1] = S[1, 1]
    S_voigt[2] = S[2, 2]
    S_voigt[3] = S[0, 1]
    S_voigt[4] = S[1, 2]
    S_voigt[5] = S[2, 0]
    return S_voigt


@njit(fastmath=True, cache=True)
def _mooney_rivlin_pk2_voigt(
    E_voigt: np.ndarray,
    c10: float, c01: float, d1: float
) -> np.ndarray:
    """PK2 stress for genuine 2-parameter Mooney-Rivlin model:
        W = c10*(I_bar_1 - 3) + c01*(I_bar_2 - 3) + (1/d1)*(J - 1)^2

    Invariants:
        I1 = tr(C), I2 = 0.5 * [(tr C)^2 - tr(C^2)]
        I_bar_1 = J^(-2/3) * I1, I_bar_2 = J^(-4/3) * I2

    Derivatives w.r.t C:
        dI_bar_1/dC = J^(-2/3) * (I - (I1/3)*Cinv)
        dI_bar_2/dC = J^(-4/3) * (I1*I - C - (2*I2/3)*Cinv)
        S_vol = (2/d1) * (J - 1) * J * Cinv
    """
    C = np.empty((3, 3), dtype=np.float64)
    C[0, 0] = 1.0 + 2.0 * E_voigt[0]
    C[1, 1] = 1.0 + 2.0 * E_voigt[1]
    C[2, 2] = 1.0 + 2.0 * E_voigt[2]
    C[0, 1] = C[1, 0] = E_voigt[3]
    C[1, 2] = C[2, 1] = E_voigt[4]
    C[2, 0] = C[0, 2] = E_voigt[5]

    J, detC, Cinv, trC = _inv_and_det_c(C)

    # tr(C^2)
    trC2 = (
        C[0, 0]**2 + C[1, 1]**2 + C[2, 2]**2
        + 2.0 * (C[0, 1]**2 + C[1, 2]**2 + C[2, 0]**2)
    )
    I2 = 0.5 * (trC * trC - trC2)

    Jm23 = J ** (-2.0 / 3.0)
    Jm43 = Jm23 * Jm23
    I1_bar = Jm23 * trC
    I2_bar = Jm43 * I2

    # Volumetric pressure
    Jm1 = J - 1.0
    vol_scale = (2.0 / max(d1, 1e-12)) * Jm1 * J if abs(d1) > 1e-15 else 0.0

    S = np.empty((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            ident = 1.0 if i == j else 0.0
            term1 = 2.0 * c10 * Jm23 * (ident - (trC / 3.0) * Cinv[i, j])
            term2 = 2.0 * c01 * Jm43 * (trC * ident - C[i, j] - (2.0 * I2 / 3.0) * Cinv[i, j])
            S[i, j] = term1 + term2 + vol_scale * Cinv[i, j]

    S_voigt = np.empty(6, dtype=np.float64)
    S_voigt[0] = S[0, 0]
    S_voigt[1] = S[1, 1]
    S_voigt[2] = S[2, 2]
    S_voigt[3] = S[0, 1]
    S_voigt[4] = S[1, 2]
    S_voigt[5] = S[2, 0]
    return S_voigt


@njit(fastmath=True, cache=True)
def _polynomial_pk2_voigt(
    E_voigt: np.ndarray,
    c10: float, c01: float, c20: float, c11: float, c02: float,
    d1: float, d2: float
) -> np.ndarray:
    """PK2 stress for general N=2 Polynomial hyperelastic model:
        W_dev = c10*(I_bar_1 - 3) + c01*(I_bar_2 - 3)
              + c20*(I_bar_1 - 3)^2 + c11*(I_bar_1 - 3)*(I_bar_2 - 3) + c02*(I_bar_2 - 3)^2
        W_vol = (1/d1)*(J - 1)^2 + (1/d2)*(J - 1)^4
    """
    C = np.empty((3, 3), dtype=np.float64)
    C[0, 0] = 1.0 + 2.0 * E_voigt[0]
    C[1, 1] = 1.0 + 2.0 * E_voigt[1]
    C[2, 2] = 1.0 + 2.0 * E_voigt[2]
    C[0, 1] = C[1, 0] = E_voigt[3]
    C[1, 2] = C[2, 1] = E_voigt[4]
    C[2, 0] = C[0, 2] = E_voigt[5]

    J, detC, Cinv, trC = _inv_and_det_c(C)

    trC2 = (
        C[0, 0]**2 + C[1, 1]**2 + C[2, 2]**2
        + 2.0 * (C[0, 1]**2 + C[1, 2]**2 + C[2, 0]**2)
    )
    I2 = 0.5 * (trC * trC - trC2)

    Jm23 = J ** (-2.0 / 3.0)
    Jm43 = Jm23 * Jm23
    I1_bar = Jm23 * trC
    I2_bar = Jm43 * I2

    m1 = I1_bar - 3.0
    m2 = I2_bar - 3.0

    # Partial derivatives dW/dI1_bar, dW/dI2_bar
    dW_dI1 = c10 + 2.0 * c20 * m1 + c11 * m2
    dW_dI2 = c01 + c11 * m1 + 2.0 * c02 * m2

    # Volumetric derivative
    Jm1 = J - 1.0
    dW_vol_dJ = 0.0
    if abs(d1) > 1e-15:
        dW_vol_dJ += (2.0 * Jm1) / d1
    if abs(d2) > 1e-15:
        dW_vol_dJ += (4.0 * (Jm1 ** 3)) / d2
    vol_scale = J * dW_vol_dJ

    S = np.empty((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            ident = 1.0 if i == j else 0.0
            term1 = 2.0 * dW_dI1 * Jm23 * (ident - (trC / 3.0) * Cinv[i, j])
            term2 = 2.0 * dW_dI2 * Jm43 * (trC * ident - C[i, j] - (2.0 * I2 / 3.0) * Cinv[i, j])
            S[i, j] = term1 + term2 + vol_scale * Cinv[i, j]

    S_voigt = np.empty(6, dtype=np.float64)
    S_voigt[0] = S[0, 0]
    S_voigt[1] = S[1, 1]
    S_voigt[2] = S[2, 2]
    S_voigt[3] = S[0, 1]
    S_voigt[4] = S[1, 2]
    S_voigt[5] = S[2, 0]
    return S_voigt


@njit(fastmath=True, cache=True)
def _eig3x3_jacobi_numba(A: np.ndarray):
    """Fully-unrolled Cyclic Jacobi eigensolver for 3x3 symmetric matrix.
    Achieves machine precision (1e-15) in 5 sweeps without trigonometric singularities.
    """
    V = np.eye(3, dtype=np.float64)
    D = A.copy()
    for _ in range(5):
        for p in range(3):
            for q in range(p + 1, 3):
                app = D[p, p]
                aqq = D[q, q]
                apq = D[p, q]
                if abs(apq) > 1e-15:
                    tau = (aqq - app) / (2.0 * apq)
                    t = np.sign(tau) / (abs(tau) + np.sqrt(1.0 + tau * tau)) if abs(tau) > 1e-15 else 1.0
                    c = 1.0 / np.sqrt(1.0 + t * t)
                    s = t * c
                    D[p, p] = app - t * apq
                    D[q, q] = aqq + t * apq
                    D[p, q] = 0.0
                    D[q, p] = 0.0
                    r = 3 - p - q
                    dpr = D[p, r]
                    dqr = D[q, r]
                    D[p, r] = c * dpr - s * dqr
                    D[r, p] = D[p, r]
                    D[q, r] = s * dpr + c * dqr
                    D[r, q] = D[q, r]
                    for k in range(3):
                        vkp = V[k, p]
                        vkq = V[k, q]
                        V[k, p] = c * vkp - s * vkq
                        V[k, q] = s * vkp + c * vkq
    return np.array([D[0, 0], D[1, 1], D[2, 2]], dtype=np.float64), V


@njit(fastmath=True, cache=True)
def _ogden_pk2_voigt(
    E_voigt: np.ndarray,
    n_terms: int,
    mus: np.ndarray,
    alphas: np.ndarray,
    d1: float
) -> np.ndarray:
    """PK2 stress for Ogden hyperelastic model (N=1..6):
        W_dev = sum_{p=1}^N (2*mu_p / alpha_p^2) * (lambda_bar_1^alpha_p + lambda_bar_2^alpha_p + lambda_bar_3^alpha_p - 3)
        W_vol = (1/d1) * (J - 1)^2

    Principal stretches lambda_a computed via robust 3x3 Cyclic Jacobi eigensolver.
    """
    C = np.empty((3, 3), dtype=np.float64)
    C[0, 0] = 1.0 + 2.0 * E_voigt[0]
    C[1, 1] = 1.0 + 2.0 * E_voigt[1]
    C[2, 2] = 1.0 + 2.0 * E_voigt[2]
    C[0, 1] = C[1, 0] = E_voigt[3]
    C[1, 2] = C[2, 1] = E_voigt[4]
    C[2, 0] = C[0, 2] = E_voigt[5]

    w_C, V = _eig3x3_jacobi_numba(C)
    lam = np.empty(3, dtype=np.float64)
    for a in range(3):
        lam[a] = np.sqrt(max(w_C[a], 1e-14))

    J = lam[0] * lam[1] * lam[2]
    Jm13 = J ** (-1.0 / 3.0)
    lam_bar = lam * Jm13

    # Deviatoric derivatives: dW_dev / dlam_a
    # sum_p (2*mu_p / alpha_p) * lam_bar_a^alpha_p - (1/3) * sum_b [ (2*mu_p / alpha_p) * lam_bar_b^alpha_p ]
    term_b_sum = 0.0
    for p in range(n_terms):
        mu_p = mus[p]
        alpha_p = alphas[p]
        fac = 2.0 * mu_p / alpha_p
        for b in range(3):
            term_b_sum += fac * (lam_bar[b] ** alpha_p)

    dW_dlam = np.empty(3, dtype=np.float64)
    for a in range(3):
        term_a = 0.0
        for p in range(n_terms):
            mu_p = mus[p]
            alpha_p = alphas[p]
            fac = 2.0 * mu_p / alpha_p
            term_a += fac * (lam_bar[a] ** alpha_p)
        dW_dlam[a] = (term_a - (1.0 / 3.0) * term_b_sum) / max(lam[a], 1e-14)

    # Volumetric derivative: dW_vol / dlam_a = (2/d1) * (J - 1) * (J / lam_a)
    vol_scale = (2.0 / max(d1, 1e-12)) * (J - 1.0) * J if abs(d1) > 1e-15 else 0.0
    for a in range(3):
        dW_dlam[a] += vol_scale / max(lam[a], 1e-14)

    # Principal 2nd Piola-Kirchhoff stress S_a = (1 / lam_a) * dW / dlam_a
    S_princ = np.empty(3, dtype=np.float64)
    for a in range(3):
        S_princ[a] = dW_dlam[a] / max(lam[a], 1e-14)

    # Reconstruct 2nd P-K stress tensor S = sum_a S_princ[a] * (N_a (x) N_a)
    S = np.zeros((3, 3), dtype=np.float64)
    for a in range(3):
        for i in range(3):
            for j in range(3):
                S[i, j] += S_princ[a] * V[i, a] * V[j, a]

    S_voigt = np.empty(6, dtype=np.float64)
    S_voigt[0] = S[0, 0]
    S_voigt[1] = S[1, 1]
    S_voigt[2] = S[2, 2]
    S_voigt[3] = S[0, 1]
    S_voigt[4] = S[1, 2]
    S_voigt[5] = S[2, 0]
    return S_voigt


@njit(fastmath=True, cache=True)
def _interp_tabular_hardening(eqps: float, n_pts: int, table_sy: np.ndarray, table_ep: np.ndarray,
                              lin_extrap: bool = False):
    """Piecewise linear interpolation with O(log N) binary search for tabular hardening.
    Returns current yield stress sigma_y and local hardening modulus H = d(sigma_y)/d(eqps).
    Beyond the last table point the yield stress is held constant (Abaqus EXTRAPOLATION=CONSTANT,
    the default), or continues along the last segment's slope when `lin_extrap`
    (*PLASTIC, EXTRAPOLATION=LINEAR).
    """
    if n_pts <= 1:
        return table_sy[0], 0.0
    if eqps <= table_ep[0]:
        H0 = (table_sy[1] - table_sy[0]) / max(table_ep[1] - table_ep[0], 1e-12)
        return table_sy[0], H0
    if eqps >= table_ep[n_pts - 1]:
        if lin_extrap:
            H_end = (table_sy[n_pts - 1] - table_sy[n_pts - 2]) / max(table_ep[n_pts - 1] - table_ep[n_pts - 2], 1e-12)
            return table_sy[n_pts - 1] + H_end * (eqps - table_ep[n_pts - 1]), H_end
        return table_sy[n_pts - 1], 0.0

    low = 0
    high = n_pts - 1
    while high - low > 1:
        mid = (low + high) // 2
        if table_ep[mid] <= eqps:
            low = mid
        else:
            high = mid
    dep = max(table_ep[high] - table_ep[low], 1e-12)
    H = (table_sy[high] - table_sy[low]) / dep
    sy = table_sy[low] + H * (eqps - table_ep[low])
    return sy, H


@njit(fastmath=False, cache=True)
def _is_valid_material_input(detF: float, E_voigt: np.ndarray) -> bool:
    """Reject inverted or non-finite kinematic inputs before fastmath divisions."""
    if not (detF > 0.0) or not np.isfinite(detF):
        return False
    for i in range(6):
        if not np.isfinite(E_voigt[i]):
            return False
    return True


@njit(fastmath=True, cache=True)
def _hyper_vol_split(S_base_v: np.ndarray, E_v: np.ndarray):
    """Model-independent volumetric/deviatoric split of a PK2 stress:

        S_vol = ((S_base : C)/3) * Cinv,   S_dev = S_base - S_vol,

    the projection whose trace part carries exactly the work against a
    pure volume change (for a hydrostatic S_base it reproduces S_base, so
    S_dev = 0 and nothing deviatoric relaxes). Replaces the per-model
    vol_k*lnJ*Cinv guess that leaked hydrostatic stress into the
    deviatoric slot of MAT_HYPER_VISCOELASTIC.
    """
    C = np.empty((3, 3), dtype=np.float64)
    C[0, 0] = 1.0 + 2.0 * E_v[0]
    C[1, 1] = 1.0 + 2.0 * E_v[1]
    C[2, 2] = 1.0 + 2.0 * E_v[2]
    C[0, 1] = C[1, 0] = E_v[3]
    C[1, 2] = C[2, 1] = E_v[4]
    C[2, 0] = C[0, 2] = E_v[5]
    _J, _detC, Cinv, _trC = _inv_and_det_c(C)
    # S_base : C = tr(S C), Voigt stress holds tensor components
    sc = (S_base_v[0] * C[0, 0] + S_base_v[1] * C[1, 1] + S_base_v[2] * C[2, 2]
          + 2.0 * (S_base_v[3] * C[0, 1] + S_base_v[4] * C[1, 2]
                   + S_base_v[5] * C[2, 0]))
    k = sc / 3.0
    S_vol_v = np.empty(6, dtype=np.float64)
    S_vol_v[0] = k * Cinv[0, 0]
    S_vol_v[1] = k * Cinv[1, 1]
    S_vol_v[2] = k * Cinv[2, 2]
    S_vol_v[3] = k * Cinv[0, 1]
    S_vol_v[4] = k * Cinv[1, 2]
    S_vol_v[5] = k * Cinv[2, 0]
    S_dev_v = np.empty(6, dtype=np.float64)
    for i in range(6):
        S_dev_v[i] = S_base_v[i] - S_vol_v[i]
    return S_vol_v, S_dev_v


@njit(fastmath=True, cache=True)
def _cdp_w3(l0: float, l1: float, l2: float) -> float:
    """Tension weight w = sum(pos)/sum(|.|) of three principal values."""
    a_s = abs(l0) + abs(l1) + abs(l2)
    if a_s <= 1e-300:
        return 0.5
    p_s = 0.0
    if l0 > 0.0:
        p_s += l0
    if l1 > 0.0:
        p_s += l1
    if l2 > 0.0:
        p_s += l2
    return p_s / a_s


@njit(fastmath=True, cache=True)
def _cdp_seg(props, b0: int, n: int, x: float):
    """(table value at x, slope to the right of x, distance to the next row).

    Tables are CONSTANT beyond their last row (slope 0, distance inf) --
    Abaqus Keywords Guide. This replaces the old end-slope extrapolation.
    """
    for i in range(n - 1):
        a0 = props[b0 + 2 * i]
        v0 = props[b0 + 2 * i + 1]
        a1 = props[b0 + 2 * (i + 1)]
        v1 = props[b0 + 2 * (i + 1) + 1]
        if x < a1:
            s = (v1 - v0) / max(a1 - a0, 1e-300)
            return v0 + s * (x - a0), s, a1 - x
    return props[b0 + 2 * (n - 1) + 1], 0.0, np.inf


@njit(fastmath=True, cache=True)
def _cdp_march(top: float, A: float, props, bC: int, nc: int, bT: int, nt: int,
               kc: float, kt: float, r: float, dl0: float):
    """Smallest dl > dl0 with top - A*dl - (1-r)*sc(kc+(1-r)*dl)
    - r*st(kt+r*dl) = 0, marching over the table rows.

    For a given weight r the consistency condition is PIECEWISE LINEAR in
    dl, so it is solved exactly by marching; no iteration, at most
    nc + nt segments. Returns (dl, ok).
    """
    dl = dl0
    for _ in range(nc + nt + 2):
        sc, Hc, lc = _cdp_seg(props, bC, nc, kc + (1.0 - r) * dl)
        st_v, Ht, lt = _cdp_seg(props, bT, nt, kt + r * dl)
        g = top - A * dl - (1.0 - r) * sc - r * st_v
        slope = A + (1.0 - r) * (1.0 - r) * Hc + r * r * Ht
        step = lc / (1.0 - r) if r < 1.0 else np.inf
        s2 = lt / r if r > 0.0 else np.inf
        if s2 < step:
            step = s2
        if g <= 0.0:
            return dl, True
        if slope > 0.0 and g / slope <= step:
            return dl + g / slope, True
        if not np.isfinite(step):
            # only if A = 0 and the table end is never reached
            return 0.0, False
        dl += step * (1.0 + 1e-15) + 1e-300
    return 0.0, False


@njit(fastmath=True, cache=True)
def _cdp_solve(q_trial: float, hydro_tr: float, tanb: float, tanpsi: float,
               mu: float, K: float, l_dev, r_start: float,
               ec_old: float, et_old: float,
               props, b1: int, nc: int, b2: int, nt: int):
    """Backward Euler with the hardening tables AND the tension weight at
    the end of the increment (prototype: a2_a7_repro/cdp_march.py).

    Outer: bracketed secant on R(r) = w(sig_end(r)) - r, started at the
    trial weight. Inner: for a given r the consistency condition is
    piecewise linear in dl -- solved exactly by _cdp_march. Tables are
    CONSTANT beyond their last row.

    Apex: the stress is h*I with h > 0, so r = 1 is always the consistent
    solution: h_tr - K tp dl = st(kt + dl)/tb, the same march without the
    3G term, STARTED from dl = q/(3G) -- the flow the cone return has
    already spent when it reaches the tip (history continuity; skipping
    it would cut the kt history: tension n=1 would give kt = 0).

    Returns (d_lam, rw, hydro_new, status, err): status 0 = cone return,
    1 = apex return; err = 1 -> the caller reports error_flag (no weight /
    no apex).
    """
    A = 3.0 * mu + K * tanb * tanpsi
    # ---- outer bracketed secant on r ----
    a_b = 0.0
    b_b = 1.0
    r = r_start
    for _it in range(80):
        dl, ok = _cdp_march(q_trial + hydro_tr * tanb, A, props, b1, nc, b2, nt,
                            ec_old, et_old, r, 0.0)
        if not ok:
            break
        if 3.0 * mu * dl >= q_trial:
            break  # cone return reaches the tip: apex
        e0 = l_dev[0] * (1.0 - 3.0 * mu * dl / max(q_trial, 1e-12)) \
            + hydro_tr - K * tanpsi * dl
        e1 = l_dev[1] * (1.0 - 3.0 * mu * dl / max(q_trial, 1e-12)) \
            + hydro_tr - K * tanpsi * dl
        e2 = l_dev[2] * (1.0 - 3.0 * mu * dl / max(q_trial, 1e-12)) \
            + hydro_tr - K * tanpsi * dl
        y = _cdp_w3(e0, e1, e2) - r
        if abs(y) < 1e-13:
            hydro_new = hydro_tr - K * tanpsi * dl
            return dl, r, hydro_new, 0, 0
        if y > 0.0:
            a_b = r
        else:
            b_b = r
        d = 1e-7 if r < 0.5 else -1e-7
        dl2, ok2 = _cdp_march(q_trial + hydro_tr * tanb, A, props, b1, nc, b2,
                              nt, ec_old, et_old, r + d, 0.0)
        if ok2 and 3.0 * mu * dl2 < q_trial:
            e0 = l_dev[0] * (1.0 - 3.0 * mu * dl2 / max(q_trial, 1e-12)) \
                + hydro_tr - K * tanpsi * dl2
            e1 = l_dev[1] * (1.0 - 3.0 * mu * dl2 / max(q_trial, 1e-12)) \
                + hydro_tr - K * tanpsi * dl2
            e2 = l_dev[2] * (1.0 - 3.0 * mu * dl2 / max(q_trial, 1e-12)) \
                + hydro_tr - K * tanpsi * dl2
            y2 = _cdp_w3(e0, e1, e2) - (r + d)
        else:
            y2 = y  # invalid probe: fall back to bisection
        if y2 != y:
            rn = r - y * d / (y2 - y)
        else:
            rn = 0.5 * (a_b + b_b)
        r = rn if a_b < rn < b_b else 0.5 * (a_b + b_b)
    # ---- apex: r = 1 is always the consistent solution ----
    d0 = q_trial / (3.0 * mu)
    st0 = _cdp_seg(props, b2, nt, et_old + d0)[0]
    if hydro_tr * tanb - K * tanb * tanpsi * d0 - st0 < -1e-9 * (q_trial + abs(hydro_tr)):
        return 0.0, 0.0, 0.0, 0, 1  # no apex
    dl, ok = _cdp_march(hydro_tr * tanb, K * tanb * tanpsi, props, b1, nc,
                        b2, nt, ec_old, et_old, 1.0, d0)
    if not ok:
        return 0.0, 0.0, 0.0, 0, 1  # no apex
    hydro_new = hydro_tr - K * tanpsi * dl
    return dl, 1.0, hydro_new, 1, 0



@njit(fastmath=True, cache=True)
def _cdp_response(E_voigt: np.ndarray, sdv_prev: np.ndarray,
               props: np.ndarray, dt: float):
    """Concrete-DP stress + SDV update (no tangent): elastic decode,
    end-r return (fixed point on the tension weight), apex handling,
    damage tables, SDV assembly. The dispatcher wraps this with a
    self-contained central-difference tangent (same principle as the
    hyperelastic entries above: exact by construction against the
    coded stress law; the return itself is the analytic closed-form
    solve, so the FD differentiates the solver not a surrogate)."""
    S_voigt = np.zeros(6, dtype=np.float64)
    sdv_new = sdv_prev.copy()
    error_flag = 0
    # Concrete damaged plasticity on a DP backbone (Lee-Fenves spirit):
    #   f = q + h*tanb - ((1-r)*sigc(ec) + r*sigt(et)), r = tension weight
    # props: [E,nu,beta,psi, nc,(ec,sig)xnc, nt,(et,sig)xnt,
    #         ndt,(et,dt)xndt, ndc,(ec,dc)xndc], each count <= 6.
    # SDV: [0:6] ep, [6] ec_in, [7] et_in, [8] dt, [9] dc.
    # Lubliner Lode surface and cyclic stiffness recovery are flagged
    # extensions, not implemented here.
    E = props[0]
    nu = props[1]
    tanb = np.tan(props[2] * np.pi / 180.0)
    tanpsi = np.tan(props[3] * np.pi / 180.0)
    mu = E / (2.0 * (1.0 + nu))
    K = E / (3.0 * (1.0 - 2.0 * nu))

    ep_old = np.zeros(6, dtype=np.float64)
    ec_old = 0.0
    et_old = 0.0
    if len(sdv_prev) >= 10:
        for i in range(6):
            ep_old[i] = sdv_prev[i]
        ec_old = sdv_prev[6]
        et_old = sdv_prev[7]

    e_trial = E_voigt - ep_old
    trace_e = e_trial[0] + e_trial[1] + e_trial[2]
    e_dev = np.zeros(6, dtype=np.float64)
    e_dev[0] = e_trial[0] - trace_e / 3.0
    e_dev[1] = e_trial[1] - trace_e / 3.0
    e_dev[2] = e_trial[2] - trace_e / 3.0
    e_dev[3] = e_trial[3]
    e_dev[4] = e_trial[4]
    e_dev[5] = e_trial[5]

    s_trial = np.zeros(6, dtype=np.float64)
    s_trial[0] = 2.0 * mu * e_dev[0]
    s_trial[1] = 2.0 * mu * e_dev[1]
    s_trial[2] = 2.0 * mu * e_dev[2]
    s_trial[3] = mu * e_dev[3]
    s_trial[4] = mu * e_dev[4]
    s_trial[5] = mu * e_dev[5]

    norm_s = np.sqrt(
        s_trial[0]**2 + s_trial[1]**2 + s_trial[2]**2 +
        2.0 * (s_trial[3]**2 + s_trial[4]**2 + s_trial[5]**2)
    )
    q_trial = np.sqrt(1.5) * norm_s
    hydro_tr = K * trace_e

    # Table offsets.
    nc = int(props[4])
    b1 = 5
    nt = int(props[b1 + 2 * nc])
    b2 = b1 + 2 * nc + 1
    ndt = int(props[b2 + 2 * nt])
    b3 = b2 + 2 * nt + 1
    ndc = int(props[b3 + 2 * ndt])
    b4 = b3 + 2 * ndt + 1
    if nc < 1 or nc > 6 or nt < 1 or nt > 6 or ndt < 1 or ndt > 6 or ndc < 1 or ndc > 6:
        error_flag = 1
        return S_voigt, sdv_new, error_flag
    if b4 + 2 * ndc > 64:
        error_flag = 1
        return S_voigt, sdv_new, error_flag

    # Piecewise-linear table lookup with end slopes (clamped values).
    # Compression hardening (ec,sig).
    i = 0
    while i < nc - 1 and ec_old > props[b1 + 2 * (i + 1)]:
        i += 1
    if nc == 1:
        sigc = props[b1 + 1]
        Hc = 0.0
    elif i >= nc - 1:
        e0 = props[b1 + 2 * (nc - 2)]
        e1 = props[b1 + 2 * (nc - 1)]
        s0 = props[b1 + 2 * (nc - 2) + 1]
        s1 = props[b1 + 2 * (nc - 1) + 1]
        Hc = (s1 - s0) / max(e1 - e0, 1e-300)
        sigc = s1 + Hc * (ec_old - e1)
    else:
        e0 = props[b1 + 2 * i]
        e1 = props[b1 + 2 * (i + 1)]
        s0 = props[b1 + 2 * i + 1]
        s1 = props[b1 + 2 * (i + 1) + 1]
        Hc = (s1 - s0) / max(e1 - e0, 1e-300)
        sigc = s0 + Hc * (ec_old - e0)
    # Tension softening (et,sig).
    j = 0
    while j < nt - 1 and et_old > props[b2 + 2 * (j + 1)]:
        j += 1
    if nt == 1:
        sigt = props[b2 + 1]
        Ht = 0.0
    elif j >= nt - 1:
        e0 = props[b2 + 2 * (nt - 2)]
        e1 = props[b2 + 2 * (nt - 1)]
        s0 = props[b2 + 2 * (nt - 2) + 1]
        s1 = props[b2 + 2 * (nt - 1) + 1]
        Ht = (s1 - s0) / max(e1 - e0, 1e-300)
        sigt = s1 + Ht * (et_old - e1)
    else:
        e0 = props[b2 + 2 * j]
        e1 = props[b2 + 2 * (j + 1)]
        s0 = props[b2 + 2 * j + 1]
        s1 = props[b2 + 2 * (j + 1) + 1]
        Ht = (s1 - s0) / max(e1 - e0, 1e-300)
        sigt = s0 + Ht * (et_old - e0)

    # Tension weight from trial principal stresses (FULL 3x3 eigensolve,
    # frame-exact). r is NOT frozen at the trial value: it is solved so
    # that w(sigma_end) == r (backward Euler on the weight, same
    # construction Abaqus CDP uses for every plastic variable). Flow
    # keeps the trial principal axes, so l_dev_i (1 - 3G dl/q) + h
    # - K tanpsi dl are the end principal stresses and R(r) = w(sig(r))
    # - r is a scalar equation on [0, 1].
    lam1 = s_trial[0] + hydro_tr
    lam2 = s_trial[1] + hydro_tr
    lam3 = s_trial[2] + hydro_tr
    lp1, lp2, lp3, _evec = _eigh_sym3(lam1, lam2, lam3,
                                      s_trial[3], s_trial[5], s_trial[4])
    # l_dev = trial DEVIATORIC principal values (eigenvalues of s_trial
    # itself, trace 0): the return scales the deviatoric part only, so
    # sig_end principals = l_dev_i*scale + hydro_end. Scaling the FULL
    # principals instead would re-scale the hydrostatic part and break
    # the end-r consistency for any state with h != 0.
    l_dev = np.zeros(3, dtype=np.float64)
    lp1d, lp2d, lp3d, _evec_d = _eigh_sym3(
        s_trial[0], s_trial[1], s_trial[2],
        s_trial[3], s_trial[5], s_trial[4])
    l_dev[0] = lp1d
    l_dev[1] = lp2d
    l_dev[2] = lp3d
    pos_sum = 0.0
    if lp1 > 0.0:
        pos_sum += lp1
    if lp2 > 0.0:
        pos_sum += lp2
    if lp3 > 0.0:
        pos_sum += lp3
    abs_sum = abs(lp1) + abs(lp2) + abs(lp3)
    if abs_sum > 1e-300:
        rw = pos_sum / abs_sum
    else:
        rw = 0.5

    C_el = np.zeros((6, 6), dtype=np.float64)
    for r_i in range(3):
        for c_i in range(3):
            C_el[r_i, c_i] = K - (2.0 / 3.0) * mu
        C_el[r_i, r_i] += 2.0 * mu
    C_el[3, 3] = mu
    C_el[4, 4] = mu
    C_el[5, 5] = mu

    # Elastic check with the tables AT THE START strains and the trial
    # weight (prototype cdp_march.update: the residual uses seg, which is
    # CONSTANT beyond the last row).
    sc0 = _cdp_seg(props, b1, nc, ec_old)[0]
    st0 = _cdp_seg(props, b2, nt, et_old)[0]
    if q_trial + hydro_tr * tanb - (1.0 - rw) * sc0 - rw * st0 \
            <= 1e-12 * (q_trial + abs(hydro_tr) + 1.0):
        dt_old = 0.0
        dc_old = 0.0
        if len(sdv_prev) >= 10:
            dt_old = sdv_prev[8]
            dc_old = sdv_prev[9]
        D_old = 1.0 - (1.0 - dt_old) * (1.0 - dc_old)
        S_voigt = (1.0 - D_old) * s_trial.copy()
        S_voigt[0] += (1.0 - D_old) * hydro_tr
        S_voigt[1] += (1.0 - D_old) * hydro_tr
        S_voigt[2] += (1.0 - D_old) * hydro_tr
        C_mat = (1.0 - D_old) * C_el.copy()
        return S_voigt, sdv_new, error_flag

    # ---- backward Euler: hardening tables AND weight at the increment end.
    # For a given r the consistency condition is piecewise linear in dl --
    # solved EXACTLY by marching over the table rows (_cdp_march, no
    # iteration); the outer r is the bracketed secant. Tables are CONSTANT
    # beyond their last row (Abaqus Keywords Guide), which also removes the
    # old end-slope extrapolation.
    d_lam, rw, hydro_new, status, err_s = _cdp_solve(
        q_trial, hydro_tr, tanb, tanpsi, mu, K,
        l_dev, rw, ec_old, et_old, props, b1, nc, b2, nt)
    if err_s != 0:
        error_flag = 1
        return S_voigt, sdv_new, error_flag
    if status == 1:
        # Apex return (cone tip): the stress is hydro_new*I, the WHOLE
        # trial deviatoric strain becomes plastic (the cone return has
        # already spent q/(3G) of flow when it reaches the tip), and
        # kt += dl with kc unchanged (r = 1).
        s_new = np.zeros(6, dtype=np.float64)
        d_ec = 0.0
        d_et = d_lam
    else:
        ratio = (q_trial - 3.0 * mu * d_lam) / max(q_trial, 1e-12)
        s_new = s_trial * ratio
        n_vec = s_trial / max(norm_s, 1e-12)
        d_ec = (1.0 - rw) * d_lam
        d_et = rw * d_lam
    ec_new = ec_old + d_ec
    et_new = et_old + d_et
    # Damage tables at the NEW inelastic strains (backward Euler).
    jj = 0
    while jj < ndt - 1 and et_new > props[b3 + 2 * (jj + 1)]:
        jj += 1
    if ndt == 1:
        dt_new = props[b3 + 1]
    elif jj >= ndt - 1:
        e0 = props[b3 + 2 * (ndt - 2)]
        e1 = props[b3 + 2 * (ndt - 1)]
        s0 = props[b3 + 2 * (ndt - 2) + 1]
        s1 = props[b3 + 2 * (ndt - 1) + 1]
        dTt = (s1 - s0) / max(e1 - e0, 1e-300)
        dt_new = s1 + dTt * (et_new - e1)
    else:
        e0 = props[b3 + 2 * jj]
        e1 = props[b3 + 2 * (jj + 1)]
        s0 = props[b3 + 2 * jj + 1]
        s1 = props[b3 + 2 * (jj + 1) + 1]
        dTt = (s1 - s0) / max(e1 - e0, 1e-300)
        dt_new = s0 + dTt * (et_new - e0)
    kk = 0
    while kk < ndc - 1 and ec_new > props[b4 + 2 * (kk + 1)]:
        kk += 1
    if ndc == 1:
        dc_new = props[b4 + 1]
    elif kk >= ndc - 1:
        e0 = props[b4 + 2 * (ndc - 2)]
        e1 = props[b4 + 2 * (ndc - 1)]
        s0 = props[b4 + 2 * (ndc - 2) + 1]
        s1 = props[b4 + 2 * (ndc - 1) + 1]
        dTc = (s1 - s0) / max(e1 - e0, 1e-300)
        dc_new = s1 + dTc * (ec_new - e1)
    else:
        e0 = props[b4 + 2 * kk]
        e1 = props[b4 + 2 * (kk + 1)]
        s0 = props[b4 + 2 * kk + 1]
        s1 = props[b4 + 2 * (kk + 1) + 1]
        dTc = (s1 - s0) / max(e1 - e0, 1e-300)
        dc_new = s0 + dTc * (ec_new - e0)
    if dt_new < 0.0:
        dt_new = 0.0
    elif dt_new > 0.999:
        dt_new = 0.999
    if dc_new < 0.0:
        dc_new = 0.0
    elif dc_new > 0.999:
        dc_new = 0.999
    D_new = 1.0 - (1.0 - dt_new) * (1.0 - dc_new)
    S_voigt = (1.0 - D_new) * s_new.copy()
    S_voigt[0] += (1.0 - D_new) * hydro_new
    S_voigt[1] += (1.0 - D_new) * hydro_new
    S_voigt[2] += (1.0 - D_new) * hydro_new
    if len(sdv_new) >= 10:
        if status == 1:
            # Apex: deviatoric plastic strain kills the whole trial
            # deviator; volumetric part follows exactly from hydro_new.
            for i in range(6):
                sdv_new[i] = ep_old[i] + e_dev[i]
            tr_tot = E_voigt[0] + E_voigt[1] + E_voigt[2]
            tr_ep_new = tr_tot - hydro_new / max(K, 1e-300)
            tr_ep_old = tr_tot - trace_e
            for i in range(3):
                sdv_new[i] += (tr_ep_new - tr_ep_old) / 3.0
        else:
            flow_fac = d_lam * np.sqrt(1.5)
            for i in range(3):
                sdv_new[i] = ep_old[i] + flow_fac * n_vec[i]
            for i in range(3, 6):
                sdv_new[i] = ep_old[i] + 2.0 * flow_fac * n_vec[i]
            sdv_new[0] += d_lam * tanpsi / 3.0
            sdv_new[1] += d_lam * tanpsi / 3.0
            sdv_new[2] += d_lam * tanpsi / 3.0
        sdv_new[6] = ec_new
        sdv_new[7] = et_new
        sdv_new[8] = dt_new
        sdv_new[9] = dc_new
    return S_voigt, sdv_new, error_flag


@njit(fastmath=True, cache=True)
def material_dispatch_3d(
    mat_type: int,
    props: np.ndarray,
    sdv_prev: np.ndarray,
    E_voigt: np.ndarray,
    F: np.ndarray,
    detF: float,
    dt: float
):
    """
    Unified Material Routine (UMAT style).
    Takes kinematic inputs (Strain/Deformation Gradient) and returns
    2nd Piola-Kirchhoff Stress (S_voigt) and Tangent Modulus (C_mat).
    
    Args:
        mat_type (int): Material model identifier.
        props (np.ndarray): Flattened array of material properties [E, nu, yield, ...].
        sdv_prev (np.ndarray): State dependent variables from previous converged step.
        E_voigt (np.ndarray): Green-Lagrange strain tensor (6,).
        F (np.ndarray): Deformation gradient (3x3).
        detF (float): Determinant of F (J).
        dt (float): Time increment.
        
    Returns:
        S_voigt (np.ndarray): 2nd Piola-Kirchhoff stress in Voigt notation (6,).
        C_mat (np.ndarray): Material tangent stiffness matrix (6x6).
        sdv_new (np.ndarray): Updated state dependent variables.
        error_flag (int): 0 for success, 1 for failure (e.g. invalid deformation).
    """
    S_voigt = np.zeros(6, dtype=np.float64)
    C_mat = np.zeros((6, 6), dtype=np.float64)
    sdv_new = sdv_prev.copy()
    error_flag = 0

    if not _is_valid_material_input(detF, E_voigt):
        error_flag = 1  # Element Inverted or Non-Finite Kinematics
        return S_voigt, C_mat, sdv_new, error_flag

    if mat_type == MAT_LINEAR_ELASTIC:
        # props: [E, nu]
        E = props[0]
        nu = props[1]
        lam = (E * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))
        mu = E / (2.0 * (1.0 + nu))
        
        C_mat[0, 0] = lam + 2*mu; C_mat[0, 1] = lam;        C_mat[0, 2] = lam
        C_mat[1, 0] = lam;        C_mat[1, 1] = lam + 2*mu; C_mat[1, 2] = lam
        C_mat[2, 0] = lam;        C_mat[2, 1] = lam;        C_mat[2, 2] = lam + 2*mu
        C_mat[3, 3] = mu
        C_mat[4, 4] = mu
        C_mat[5, 5] = mu
        
        S_voigt = C_mat @ E_voigt

    elif mat_type == MAT_HYPERELASTIC_NEOHOOKEAN:
        # props: [mu, K] -- ONE layout (H3). The old value-shape guessing
        # ([C10,D1] / [E,nu] / [mu,K] by thresholds) decoded valid canonical
        # inputs wrongly (e.g. mu=2, K=0.4) and is removed; every caller
        # packs [mu, K] via resolve_material/_cdp catalog or explicitly.
        mu = props[0]
        K = max(props[1], 1e-8)

        # Genuine finite-strain compressible Neo-Hookean (see
        # _neohookean_pk2_voigt's docstring for the W(C)/S(C) formula and
        # citation) -- this REPLACES the previous placeholder, which
        # computed `S = C_mat @ E_voigt` with a CONSTANT small-strain C_mat,
        # bit-identical to MAT_CUSTOM_ELASTIC/MAT_LINEAR_ELASTIC at the same
        # (E,nu): no J-dependent volumetric term, no deviatoric-invariant
        # stored-energy function -- verified fake this session
        # (dev_log/3d_capability_buildout... T3 / .omc/plans/
        # 3d_capability_buildout_20260913.md).
        S_voigt = _neohookean_pk2_voigt(E_voigt, mu, K)

        # Consistent tangent via a self-contained central finite
        # difference of _neohookean_pk2_voigt itself, perturbing E_voigt
        # only (C = 2E+I is reconstructed from E_voigt inside the helper,
        # not from the separately-passed F -- see that function's
        # docstring for why this keeps the tangent exact-by-construction
        # against the coded stress law, the same principle this project's
        # C3D8_FBAR fix already established, dev_log/
        # solve_step_false_convergence_20260913.md). Per-column adaptive
        # step (Dennis & Schnabel 1983 Sec 5.4, AGENTS.md's B4 convention)
        # -- NOT a fixed absolute step, which was a latent mesh-refinement
        # bug the last time this project used one.
        sqrt_eps = 1.4901161193847656e-08
        for j in range(6):
            h = sqrt_eps * max(abs(E_voigt[j]), 1.0)
            E_p = E_voigt.copy()
            E_p[j] += h
            E_m = E_voigt.copy()
            E_m[j] -= h
            S_p = _neohookean_pk2_voigt(E_p, mu, K)
            S_m = _neohookean_pk2_voigt(E_m, mu, K)
            for i in range(6):
                C_mat[i, j] = (S_p[i] - S_m[i]) / (2.0 * h)

    elif mat_type == MAT_HYPERELASTIC_ARRUDA_BOYCE:
        # props: [mu, lambda_m, K] -- ONE layout (H3); the old p2 <= 0.05
        # D-guess is removed.
        mu = props[0]
        lambda_m = props[1] if props[1] > 0.0 else 3.0
        K = max(props[2], 1e-8)

        S_voigt = _arruda_boyce_pk2_voigt(E_voigt, mu, lambda_m, K)

        # Consistent tangent via adaptive-step central finite difference
        sqrt_eps = 1.4901161193847656e-08
        for j in range(6):
            h = sqrt_eps * max(abs(E_voigt[j]), 1.0)
            E_p = E_voigt.copy()
            E_p[j] += h
            E_m = E_voigt.copy()
            E_m[j] -= h
            S_p = _arruda_boyce_pk2_voigt(E_p, mu, lambda_m, K)
            S_m = _arruda_boyce_pk2_voigt(E_m, mu, lambda_m, K)
            for i in range(6):
                C_mat[i, j] = (S_p[i] - S_m[i]) / (2.0 * h)

    elif mat_type == MAT_HYPERELASTIC_YEOH:
        # props: [c10, c20, c30, d1, d2, d3]
        c10 = props[0]
        c20 = props[1]
        c30 = props[2]
        d1 = props[3]
        d2 = props[4] if len(props) > 4 else 0.0
        d3 = props[5] if len(props) > 5 else 0.0

        S_voigt = _yeoh_pk2_voigt(E_voigt, c10, c20, c30, d1, d2, d3)

        # Consistent tangent via adaptive-step central finite difference
        sqrt_eps = 1.4901161193847656e-08
        for j in range(6):
            h = sqrt_eps * max(abs(E_voigt[j]), 1.0)
            E_p = E_voigt.copy()
            E_p[j] += h
            E_m = E_voigt.copy()
            E_m[j] -= h
            S_p = _yeoh_pk2_voigt(E_p, c10, c20, c30, d1, d2, d3)
            S_m = _yeoh_pk2_voigt(E_m, c10, c20, c30, d1, d2, d3)
            for i in range(6):
                C_mat[i, j] = (S_p[i] - S_m[i]) / (2.0 * h)

    elif mat_type == MAT_J2_PLASTICITY:
        # props: [E, nu, sigma_y0, H_iso, C_kin, h_code]
        E = props[0]
        nu = props[1]
        sigma_y0 = props[2]
        H_iso = props[3]
        C_kin = props[4] if len(props) > 4 else 0.0
        h_code = props[5] if len(props) > 5 else 0.0
        H_eff = H_iso + C_kin

        mu = E / (2.0 * (1.0 + nu))
        K = E / (3.0 * (1.0 - 2.0 * nu))
        lam = K - (2.0 / 3.0) * mu

        # Elastic tangent matrix
        C_mat[0, 0] = lam + 2*mu; C_mat[0, 1] = lam;        C_mat[0, 2] = lam
        C_mat[1, 0] = lam;        C_mat[1, 1] = lam + 2*mu; C_mat[1, 2] = lam
        C_mat[2, 0] = lam;        C_mat[2, 1] = lam;        C_mat[2, 2] = lam + 2*mu
        C_mat[3, 3] = mu
        C_mat[4, 4] = mu
        C_mat[5, 5] = mu

        ep_old = np.zeros(6, dtype=np.float64)
        eq_p_old = 0.0
        alpha_old = np.zeros(6, dtype=np.float64)
        if len(sdv_prev) >= 7:
            for i in range(6):
                ep_old[i] = sdv_prev[i]
            eq_p_old = sdv_prev[6]
        if len(sdv_prev) >= 13 and h_code > 0.5:
            for i in range(6):
                alpha_old[i] = sdv_prev[7 + i]

        e_trial = E_voigt - ep_old
        trace_e = e_trial[0] + e_trial[1] + e_trial[2]
        e_dev = np.zeros(6, dtype=np.float64)
        e_dev[0] = e_trial[0] - trace_e / 3.0
        e_dev[1] = e_trial[1] - trace_e / 3.0
        e_dev[2] = e_trial[2] - trace_e / 3.0
        e_dev[3] = e_trial[3]
        e_dev[4] = e_trial[4]
        e_dev[5] = e_trial[5]

        s_trial = np.zeros(6, dtype=np.float64)
        s_trial[0] = 2.0 * mu * e_dev[0]
        s_trial[1] = 2.0 * mu * e_dev[1]
        s_trial[2] = 2.0 * mu * e_dev[2]
        s_trial[3] = mu * e_dev[3]
        s_trial[4] = mu * e_dev[4]
        s_trial[5] = mu * e_dev[5]

        xi_trial = np.zeros(6, dtype=np.float64)
        if h_code > 0.5:
            for i in range(6):
                xi_trial[i] = s_trial[i] - alpha_old[i]
        else:
            for i in range(6):
                xi_trial[i] = s_trial[i]

        norm_xi = np.sqrt(
            xi_trial[0]**2 + xi_trial[1]**2 + xi_trial[2]**2 +
            2.0 * (xi_trial[3]**2 + xi_trial[4]**2 + xi_trial[5]**2)
        )
        q_trial = np.sqrt(1.5) * norm_xi
        sigma_y_cur = sigma_y0 + H_iso * eq_p_old
        f_trial = q_trial - sigma_y_cur

        hydro_p = K * trace_e
        if f_trial <= 0.0:
            S_voigt = s_trial.copy()
            S_voigt[0] += hydro_p
            S_voigt[1] += hydro_p
            S_voigt[2] += hydro_p
            if len(sdv_new) >= 7:
                for i in range(min(len(sdv_prev), len(sdv_new))):
                    sdv_new[i] = sdv_prev[i]
        else:
            d_gamma = f_trial / (3.0 * mu + H_eff)
            eq_p_new = eq_p_old + d_gamma
            scale_s = (3.0 * mu * d_gamma) / max(q_trial, 1e-12)
            s_new = s_trial - scale_s * xi_trial

            S_voigt = s_new.copy()
            S_voigt[0] += hydro_p
            S_voigt[1] += hydro_p
            S_voigt[2] += hydro_p

            if len(sdv_new) >= 7:
                n_flow = xi_trial / max(norm_xi, 1e-12)
                flow_fac = d_gamma * np.sqrt(1.5)
                for i in range(3):
                    sdv_new[i] = ep_old[i] + flow_fac * n_flow[i]
                for i in range(3, 6):
                    sdv_new[i] = ep_old[i] + 2.0 * flow_fac * n_flow[i]
                sdv_new[6] = eq_p_new

            if len(sdv_new) >= 13 and h_code > 0.5:
                alpha_inc_fac = (C_kin * d_gamma) / max(q_trial, 1e-12)
                for i in range(6):
                    sdv_new[7 + i] = alpha_old[i] + alpha_inc_fac * xi_trial[i]

            # Algorithmic consistent elastoplastic tangent C_ep (Simo & Hughes 1998)
            beta0 = (3.0 * mu * d_gamma) / max(q_trial, 1e-12)
            beta1 = (3.0 * mu) / (3.0 * mu + H_eff)
            n_vec = np.sqrt(1.5) * xi_trial / max(q_trial, 1e-12)

            C_vol = np.zeros((6, 6), dtype=np.float64)
            for r in range(3):
                for c in range(3):
                    C_vol[r, c] = K

            C_dev = np.zeros((6, 6), dtype=np.float64)
            for r in range(3):
                for c in range(3):
                    C_dev[r, c] = - (2.0 / 3.0) * mu
                C_dev[r, r] += 2.0 * mu
            C_dev[3, 3] = mu
            C_dev[4, 4] = mu
            C_dev[5, 5] = mu

            C_mat = C_vol + (1.0 - beta0) * C_dev - 2.0 * mu * (beta1 - beta0) * np.outer(n_vec, n_vec)

    elif mat_type == MAT_J2_PLASTICITY_NONLINEAR:
        # props: [E, nu, sigma_y0, H_lin, R_inf, b_exp] (Voce saturation hardening)
        # sigma_y(eqps) = sigma_y0 + H_lin*eqps + R_inf*(1 - exp(-b_exp*eqps))
        E = props[0]
        nu = props[1]
        sigma_y0 = props[2]
        H_lin = props[3]
        R_inf = props[4]
        b_exp = max(props[5], 0.0)

        mu = E / (2.0 * (1.0 + nu))
        K = E / (3.0 * (1.0 - 2.0 * nu))
        lam = K - (2.0 / 3.0) * mu

        # Elastic tangent matrix
        C_mat[0, 0] = lam + 2*mu; C_mat[0, 1] = lam;        C_mat[0, 2] = lam
        C_mat[1, 0] = lam;        C_mat[1, 1] = lam + 2*mu; C_mat[1, 2] = lam
        C_mat[2, 0] = lam;        C_mat[2, 1] = lam;        C_mat[2, 2] = lam + 2*mu
        C_mat[3, 3] = mu
        C_mat[4, 4] = mu
        C_mat[5, 5] = mu

        ep_old = np.zeros(6, dtype=np.float64)
        eq_p_old = 0.0
        if len(sdv_prev) >= 7:
            for i in range(6):
                ep_old[i] = sdv_prev[i]
            eq_p_old = sdv_prev[6]

        e_trial = E_voigt - ep_old
        trace_e = e_trial[0] + e_trial[1] + e_trial[2]
        e_dev = np.zeros(6, dtype=np.float64)
        e_dev[0] = e_trial[0] - trace_e / 3.0
        e_dev[1] = e_trial[1] - trace_e / 3.0
        e_dev[2] = e_trial[2] - trace_e / 3.0
        e_dev[3] = e_trial[3]
        e_dev[4] = e_trial[4]
        e_dev[5] = e_trial[5]

        s_trial = np.zeros(6, dtype=np.float64)
        s_trial[0] = 2.0 * mu * e_dev[0]
        s_trial[1] = 2.0 * mu * e_dev[1]
        s_trial[2] = 2.0 * mu * e_dev[2]
        s_trial[3] = mu * e_dev[3]
        s_trial[4] = mu * e_dev[4]
        s_trial[5] = mu * e_dev[5]

        norm_s = np.sqrt(
            s_trial[0]**2 + s_trial[1]**2 + s_trial[2]**2 +
            2.0 * (s_trial[3]**2 + s_trial[4]**2 + s_trial[5]**2)
        )
        q_trial = np.sqrt(1.5) * norm_s
        sigma_y_cur = sigma_y0 + H_lin * eq_p_old + R_inf * (1.0 - np.exp(-b_exp * eq_p_old))
        f_trial = q_trial - sigma_y_cur

        hydro_p = K * trace_e
        if f_trial <= 0.0:
            S_voigt = s_trial.copy()
            S_voigt[0] += hydro_p
            S_voigt[1] += hydro_p
            S_voigt[2] += hydro_p
        else:
            # Local Newton loop for delta_gamma under non-linear hardening
            d_gamma = 0.0
            eq_p_new = eq_p_old
            H_eff = H_lin + R_inf * b_exp * np.exp(-b_exp * eq_p_old)
            for _iter in range(20):
                sig_y = sigma_y0 + H_lin * eq_p_new + R_inf * (1.0 - np.exp(-b_exp * eq_p_new))
                res = q_trial - 3.0 * mu * d_gamma - sig_y
                if abs(res) < 1e-11:
                    break
                H_eff = H_lin + R_inf * b_exp * np.exp(-b_exp * eq_p_new)
                denom = 3.0 * mu + H_eff
                d_dgamma = res / denom
                d_gamma += d_dgamma
                eq_p_new = eq_p_old + d_gamma
                if abs(d_dgamma) < 1e-12:
                    break

            scale_s = 1.0 - (3.0 * mu * d_gamma) / max(q_trial, 1e-12)
            s_new = s_trial * scale_s

            S_voigt = s_new.copy()
            S_voigt[0] += hydro_p
            S_voigt[1] += hydro_p
            S_voigt[2] += hydro_p

            if len(sdv_new) >= 7:
                n_flow = s_trial / max(norm_s, 1e-12)
                flow_fac = d_gamma * np.sqrt(1.5)
                for i in range(3):
                    sdv_new[i] = ep_old[i] + flow_fac * n_flow[i]
                for i in range(3, 6):
                    sdv_new[i] = ep_old[i] + 2.0 * flow_fac * n_flow[i]
                sdv_new[6] = eq_p_new

            # Consistent elastoplastic tangent
            H_eff = H_lin + R_inf * b_exp * np.exp(-b_exp * eq_p_new)
            beta0 = (3.0 * mu * d_gamma) / max(q_trial, 1e-12)
            beta1 = (3.0 * mu) / (3.0 * mu + H_eff)
            n_vec = s_trial / max(norm_s, 1e-12)

            C_vol = np.zeros((6, 6), dtype=np.float64)
            for r in range(3):
                for c in range(3):
                    C_vol[r, c] = K

            C_dev = np.zeros((6, 6), dtype=np.float64)
            for r in range(3):
                for c in range(3):
                    C_dev[r, c] = - (2.0 / 3.0) * mu
                C_dev[r, r] += 2.0 * mu
            C_dev[3, 3] = mu
            C_dev[4, 4] = mu
            C_dev[5, 5] = mu

            C_mat = C_vol + (1.0 - beta0) * C_dev - 2.0 * mu * (beta1 - beta0) * np.outer(n_vec, n_vec)

    elif mat_type == MAT_VISCOELASTIC_PRONY:
        # props: [E, nu, g1, tau1] -- ONE layout (task4). The old dual
        # interpretation ([E,nu] vs [mu,K] by p1<0.5) is gone; the only
        # creators (catalog.py, model/material.py) both pack [E, nu].
        E = props[0]
        nu = props[1]
        mu = E / (2.0 * (1.0 + nu))
        K = E / (3.0 * max(1.0 - 2.0 * nu, 1e-8))

        g1 = props[2]
        tau1 = max(props[3], 1e-12)

        # Deviatoric and volumetric strain
        eps_vol = E_voigt[0] + E_voigt[1] + E_voigt[2]
        e_dev = np.zeros(6, dtype=np.float64)
        e_dev[0] = E_voigt[0] - eps_vol / 3.0
        e_dev[1] = E_voigt[1] - eps_vol / 3.0
        e_dev[2] = E_voigt[2] - eps_vol / 3.0
        e_dev[3] = E_voigt[3]
        e_dev[4] = E_voigt[4]
        e_dev[5] = E_voigt[5]

        # Instantaneous elastic deviatoric stress (shear: 2*mu*(gamma/2) = mu*gamma)
        s_dev_el = np.zeros(6, dtype=np.float64)
        s_dev_el[0] = 2.0 * mu * e_dev[0]
        s_dev_el[1] = 2.0 * mu * e_dev[1]
        s_dev_el[2] = 2.0 * mu * e_dev[2]
        s_dev_el[3] = mu * e_dev[3]
        s_dev_el[4] = mu * e_dev[4]
        s_dev_el[5] = mu * e_dev[5]

        # Time integration parameters (linearized midpoint rule, Simo & Hughes 1998)
        dt_safe = max(dt, 1e-12)
        xi = dt_safe / tau1
        beta1 = np.exp(-xi)
        gamma1 = (1.0 - beta1) / xi if xi > 1e-6 else (1.0 - 0.5 * xi)

        h_old = np.zeros(6, dtype=np.float64)
        s_dev_prev = np.zeros(6, dtype=np.float64)
        if sdv_prev.shape[0] >= 12:
            for i in range(6):
                h_old[i] = sdv_prev[i]
                s_dev_prev[i] = sdv_prev[6 + i]

        # Update overstress h1(t + dt) = beta1 * h1(t) + g1 * gamma1 * (s_dev_el - s_dev_prev)
        h_new = np.zeros(6, dtype=np.float64)
        for i in range(6):
            delta_s = s_dev_el[i] - s_dev_prev[i]
            h_new[i] = beta1 * h_old[i] + g1 * gamma1 * delta_s
            if sdv_new.shape[0] >= 12:
                sdv_new[i] = h_new[i]
                sdv_new[6 + i] = s_dev_el[i]

        # Total stress: S = S_vol + S_dev, where S_dev = (1 - g1) * s_dev_el + h_new
        g_inf = 1.0 - g1
        S_voigt[0] = K * eps_vol + g_inf * s_dev_el[0] + h_new[0]
        S_voigt[1] = K * eps_vol + g_inf * s_dev_el[1] + h_new[1]
        S_voigt[2] = K * eps_vol + g_inf * s_dev_el[2] + h_new[2]
        S_voigt[3] = g_inf * s_dev_el[3] + h_new[3]
        S_voigt[4] = g_inf * s_dev_el[4] + h_new[4]
        S_voigt[5] = g_inf * s_dev_el[5] + h_new[5]

        # Algorithmic consistent tangent C_visco = C_vol + (g_inf + g1 * gamma1) * C_dev
        factor_dev = g_inf + g1 * gamma1
        mu_eff = mu * factor_dev

        for r in range(3):
            for c in range(3):
                C_mat[r, c] = K - (2.0 / 3.0) * mu_eff
            C_mat[r, r] += 2.0 * mu_eff
        C_mat[3, 3] = mu_eff
        C_mat[4, 4] = mu_eff
        C_mat[5, 5] = mu_eff

    elif mat_type == MAT_HYPERELASTIC_MOONEY_RIVLIN:
        # props: [c10, c01, d1]
        c10 = props[0]
        c01 = props[1]
        d1 = props[2]
        S_voigt = _mooney_rivlin_pk2_voigt(E_voigt, c10, c01, d1)

        # Consistent tangent via adaptive-step central finite difference
        sqrt_eps = 1.4901161193847656e-08
        for j in range(6):
            h = sqrt_eps * max(abs(E_voigt[j]), 1.0)
            E_p = E_voigt.copy()
            E_p[j] += h
            E_m = E_voigt.copy()
            E_m[j] -= h
            S_p = _mooney_rivlin_pk2_voigt(E_p, c10, c01, d1)
            S_m = _mooney_rivlin_pk2_voigt(E_m, c10, c01, d1)
            for i in range(6):
                C_mat[i, j] = (S_p[i] - S_m[i]) / (2.0 * h)

    elif mat_type == MAT_HYPERELASTIC_OGDEN:
        # props: [n_terms, d1, mu1, a1, mu2, a2, mu3, a3, mu4, a4, mu5, a5, mu6, a6]
        n_terms = int(props[0])
        if n_terms < 1:
            n_terms = 1
        if n_terms > 6:
            n_terms = 6
        d1 = props[1]
        mus = np.zeros(n_terms, dtype=np.float64)
        alphas = np.zeros(n_terms, dtype=np.float64)
        for p in range(n_terms):
            mus[p] = props[2 + 2 * p]
            alphas[p] = props[3 + 2 * p]

        S_voigt = _ogden_pk2_voigt(E_voigt, n_terms, mus, alphas, d1)

        # Consistent tangent via adaptive-step central finite difference
        sqrt_eps = 1.4901161193847656e-08
        for j in range(6):
            h = sqrt_eps * max(abs(E_voigt[j]), 1.0)
            E_p = E_voigt.copy()
            E_p[j] += h
            E_m = E_voigt.copy()
            E_m[j] -= h
            S_p = _ogden_pk2_voigt(E_p, n_terms, mus, alphas, d1)
            S_m = _ogden_pk2_voigt(E_m, n_terms, mus, alphas, d1)
            for i in range(6):
                C_mat[i, j] = (S_p[i] - S_m[i]) / (2.0 * h)

    elif mat_type == MAT_HYPERELASTIC_POLYNOMIAL:
        # props: [c10, c01, c20, c11, c02, d1, d2]
        c10 = props[0]; c01 = props[1]; c20 = props[2]; c11 = props[3]; c02 = props[4]
        d1 = props[5]; d2 = props[6]
        S_voigt = _polynomial_pk2_voigt(E_voigt, c10, c01, c20, c11, c02, d1, d2)

        sqrt_eps = 1.4901161193847656e-08
        for j in range(6):
            h = sqrt_eps * max(abs(E_voigt[j]), 1.0)
            E_p = E_voigt.copy()
            E_p[j] += h
            E_m = E_voigt.copy()
            E_m[j] -= h
            S_p = _polynomial_pk2_voigt(E_p, c10, c01, c20, c11, c02, d1, d2)
            S_m = _polynomial_pk2_voigt(E_m, c10, c01, c20, c11, c02, d1, d2)
            for i in range(6):
                C_mat[i, j] = (S_p[i] - S_m[i]) / (2.0 * h)

    elif mat_type == MAT_HYPERELASTIC_MARLOW:
        # Marlow: non-parametric potential modeled via Yeoh 3-term fit
        c10 = props[0]; c20 = props[1]; c30 = props[2]
        d1 = props[3]; d2 = props[4] if len(props) > 4 else 0.0; d3 = props[5] if len(props) > 5 else 0.0
        S_voigt = _yeoh_pk2_voigt(E_voigt, c10, c20, c30, d1, d2, d3)

        sqrt_eps = 1.4901161193847656e-08
        for j in range(6):
            h = sqrt_eps * max(abs(E_voigt[j]), 1.0)
            E_p = E_voigt.copy()
            E_p[j] += h
            E_m = E_voigt.copy()
            E_m[j] -= h
            S_p = _yeoh_pk2_voigt(E_p, c10, c20, c30, d1, d2, d3)
            S_m = _yeoh_pk2_voigt(E_m, c10, c20, c30, d1, d2, d3)
            for i in range(6):
                C_mat[i, j] = (S_p[i] - S_m[i]) / (2.0 * h)

    elif mat_type == MAT_J2_PLASTICITY_TABULAR:
        # props: [E, nu, n_pts, eps_fail, sigma_fail, sy0, ep0, sy1, ep1, ..., sy_k, ep_k]
        E = props[0]
        nu = props[1]
        n_pts = int(props[2])
        eps_fail = props[3]
        sigma_fail = props[4]
        lin_extrap = props[40] > 0.5     # *PLASTIC, EXTRAPOLATION=LINEAR (catalog packs it; 0 = CONSTANT)

        table_sy = np.zeros(n_pts, dtype=np.float64)
        table_ep = np.zeros(n_pts, dtype=np.float64)
        for p in range(n_pts):
            table_sy[p] = props[5 + 2 * p]
            table_ep[p] = props[6 + 2 * p]

        mu = E / (2.0 * (1.0 + nu))
        K = E / (3.0 * (1.0 - 2.0 * nu))
        lam = K - (2.0 / 3.0) * mu

        ep_old = np.zeros(6, dtype=np.float64)
        eq_p_old = 0.0
        is_failed_old = 0.0
        if len(sdv_prev) >= 8:
            for i in range(6):
                ep_old[i] = sdv_prev[i]
            eq_p_old = sdv_prev[6]
            is_failed_old = sdv_prev[7]

        e_trial = E_voigt - ep_old
        trace_e = e_trial[0] + e_trial[1] + e_trial[2]
        e_dev = np.zeros(6, dtype=np.float64)
        e_dev[0] = e_trial[0] - trace_e / 3.0
        e_dev[1] = e_trial[1] - trace_e / 3.0
        e_dev[2] = e_trial[2] - trace_e / 3.0
        e_dev[3] = e_trial[3]
        e_dev[4] = e_trial[4]
        e_dev[5] = e_trial[5]

        s_trial = np.zeros(6, dtype=np.float64)
        s_trial[0] = 2.0 * mu * e_dev[0]
        s_trial[1] = 2.0 * mu * e_dev[1]
        s_trial[2] = 2.0 * mu * e_dev[2]
        s_trial[3] = mu * e_dev[3]
        s_trial[4] = mu * e_dev[4]
        s_trial[5] = mu * e_dev[5]

        norm_s = np.sqrt(
            s_trial[0]**2 + s_trial[1]**2 + s_trial[2]**2 +
            2.0 * (s_trial[3]**2 + s_trial[4]**2 + s_trial[5]**2)
        )
        q_trial = np.sqrt(1.5) * norm_s
        sy_cur, H_cur = _interp_tabular_hardening(eq_p_old, n_pts, table_sy, table_ep, lin_extrap)
        f_trial = q_trial - sy_cur
        hydro_p = K * trace_e

        if f_trial <= 0.0:
            S_voigt = s_trial.copy()
            S_voigt[0] += hydro_p
            S_voigt[1] += hydro_p
            S_voigt[2] += hydro_p
            # Elastic tangent
            C_mat[0, 0] = lam + 2*mu; C_mat[0, 1] = lam;        C_mat[0, 2] = lam
            C_mat[1, 0] = lam;        C_mat[1, 1] = lam + 2*mu; C_mat[1, 2] = lam
            C_mat[2, 0] = lam;        C_mat[2, 1] = lam;        C_mat[2, 2] = lam + 2*mu
            C_mat[3, 3] = mu
            C_mat[4, 4] = mu
            C_mat[5, 5] = mu
        else:
            # Local Newton return mapping for arbitrary tabular curve
            d_gamma = 0.0
            eq_p_new = eq_p_old
            H_eff = H_cur
            for _ in range(25):
                sy_eval, H_eff = _interp_tabular_hardening(eq_p_new, n_pts, table_sy, table_ep, lin_extrap)
                res = q_trial - 3.0 * mu * d_gamma - sy_eval
                denom = 3.0 * mu + H_eff
                d_dgamma = res / max(denom, 1e-12)
                d_gamma += d_dgamma
                eq_p_new = eq_p_old + d_gamma
                if abs(d_dgamma) < 1e-12:
                    break

            scale_s = 1.0 - (3.0 * mu * d_gamma) / max(q_trial, 1e-12)
            s_new = s_trial * scale_s

            # Check failure / damage criterion
            is_failed = 1.0 if (eq_p_new >= eps_fail and eps_fail > 0.0) or is_failed_old > 0.5 else 0.0
            soften = 0.01 if is_failed > 0.5 else 1.0

            S_voigt = (s_new * soften).copy()
            S_voigt[0] += hydro_p * soften
            S_voigt[1] += hydro_p * soften
            S_voigt[2] += hydro_p * soften

            if len(sdv_new) >= 8:
                n_flow = s_trial / max(norm_s, 1e-12)
                flow_fac = d_gamma * np.sqrt(1.5)
                for i in range(3):
                    sdv_new[i] = ep_old[i] + flow_fac * n_flow[i]
                for i in range(3, 6):
                    sdv_new[i] = ep_old[i] + 2.0 * flow_fac * n_flow[i]
                sdv_new[6] = eq_p_new
                sdv_new[7] = is_failed

            # Consistent elastoplastic tangent
            beta0 = (3.0 * mu * d_gamma) / max(q_trial, 1e-12)
            beta1 = (3.0 * mu) / max(3.0 * mu + H_eff, 1e-12)
            n_vec = s_trial / max(norm_s, 1e-12)

            C_vol = np.zeros((6, 6), dtype=np.float64)
            for r in range(3):
                for c in range(3):
                    C_vol[r, c] = K

            C_dev = np.zeros((6, 6), dtype=np.float64)
            for r in range(3):
                for c in range(3):
                    C_dev[r, c] = - (2.0 / 3.0) * mu
                C_dev[r, r] += 2.0 * mu
            C_dev[3, 3] = mu
            C_dev[4, 4] = mu
            C_dev[5, 5] = mu

            C_mat = (C_vol + (1.0 - beta0) * C_dev - 2.0 * mu * (beta1 - beta0) * np.outer(n_vec, n_vec)) * soften

    elif mat_type == MAT_J2_DUCTILE_DAMAGE:
        # props: [E, nu, sy0, H, init_type, p0..p4, Gf, L, evol_type,
        #         T, Troom, Tmelt, eps0 (13..16, solver-maintained temperature)]
        #   init 0 = const eD (p0); init 1 = triax 2-pt (eta0,e0,eta1,e1);
        #   init 2 = JC (D1..D5 triax part + rate (D4) + temperature (D5) terms).
        #   evol 0 = linear D=u/u_f; evol 1 = exponential D=1-exp(-3u/u_f).
        # SDV: [0:6] ep, [6] eq_p, [7] omega_D, [8] u_bar, [9] D.
        E = props[0]
        nu = props[1]
        sigma_y0 = props[2]
        H = props[3]
        init_type = int(props[4])
        Gf = props[10]
        Lch = props[11]
        evol_type = int(props[12])
        if Gf <= 0.0 or Lch <= 0.0 or init_type < 0 or init_type > 2 or evol_type < 0 or evol_type > 1:
            error_flag = 1
            return S_voigt, C_mat, sdv_new, error_flag
        Temp = props[13] if len(props) > 13 else 20.0
        Troom = props[14] if len(props) > 14 else 20.0
        Tmelt = props[15] if len(props) > 15 else 1000.0
        eps0 = props[16] if len(props) > 16 else 1.0
        if eps0 <= 0.0:
            eps0 = 1.0

        mu = E / (2.0 * (1.0 + nu))
        K = E / (3.0 * (1.0 - 2.0 * nu))
        lam = K - (2.0 / 3.0) * mu

        ep_old = np.zeros(6, dtype=np.float64)
        eq_p_old = 0.0
        omega_old = 0.0
        u_bar_old = 0.0
        D_old = 0.0
        if len(sdv_prev) >= 10:
            for i in range(6):
                ep_old[i] = sdv_prev[i]
            eq_p_old = sdv_prev[6]
            omega_old = sdv_prev[7]
            u_bar_old = sdv_prev[8]
            D_old = sdv_prev[9]

        e_trial = E_voigt - ep_old
        trace_e = e_trial[0] + e_trial[1] + e_trial[2]
        e_dev = np.zeros(6, dtype=np.float64)
        e_dev[0] = e_trial[0] - trace_e / 3.0
        e_dev[1] = e_trial[1] - trace_e / 3.0
        e_dev[2] = e_trial[2] - trace_e / 3.0
        e_dev[3] = e_trial[3]
        e_dev[4] = e_trial[4]
        e_dev[5] = e_trial[5]

        s_trial = np.zeros(6, dtype=np.float64)
        s_trial[0] = 2.0 * mu * e_dev[0]
        s_trial[1] = 2.0 * mu * e_dev[1]
        s_trial[2] = 2.0 * mu * e_dev[2]
        s_trial[3] = mu * e_dev[3]
        s_trial[4] = mu * e_dev[4]
        s_trial[5] = mu * e_dev[5]

        norm_s = np.sqrt(
            s_trial[0]**2 + s_trial[1]**2 + s_trial[2]**2 +
            2.0 * (s_trial[3]**2 + s_trial[4]**2 + s_trial[5]**2)
        )
        q_trial = np.sqrt(1.5) * norm_s
        sigma_y_cur = sigma_y0 + H * eq_p_old
        f_trial = q_trial - sigma_y_cur
        hydro_p = K * trace_e

        C_el = np.zeros((6, 6), dtype=np.float64)
        for r in range(3):
            for c in range(3):
                C_el[r, c] = K - (2.0 / 3.0) * mu
            C_el[r, r] += 2.0 * mu
        C_el[3, 3] = mu
        C_el[4, 4] = mu
        C_el[5, 5] = mu

        if f_trial <= 0.0:
            # Damaged elasticity: no healing on unload.
            S_voigt = (1.0 - D_old) * s_trial.copy()
            S_voigt[0] += (1.0 - D_old) * hydro_p
            S_voigt[1] += (1.0 - D_old) * hydro_p
            S_voigt[2] += (1.0 - D_old) * hydro_p
            C_mat = (1.0 - D_old) * C_el
        else:
            d_gamma = f_trial / (3.0 * mu + H)
            eq_p_new = eq_p_old + d_gamma
            scale_s = 1.0 - (3.0 * mu * d_gamma) / max(q_trial, 1e-12)
            s_tilde = s_trial * scale_s
            q_new = q_trial - 3.0 * mu * d_gamma

            # Initiation on the undamaged updated stress.
            eta = -hydro_p / max(q_new, 1e-12)
            if init_type == 0:
                eD = props[5]
            elif init_type == 1:
                if eta <= props[5]:
                    eD = props[6]
                elif eta >= props[7]:
                    eD = props[8]
                else:
                    eD = props[6] + (props[8] - props[6]) * (eta - props[5]) / max(props[7] - props[5], 1e-300)
            else:
                eD_triax = props[5] + props[6] * np.exp(props[7] * eta)
                rate = d_gamma / dt if dt > 0.0 else 0.0
                if rate > 0.0 and props[8] != 0.0:
                    eD_triax *= 1.0 + props[8] * np.log(max(rate / eps0, 1e-300))
                if props[9] != 0.0:
                    tstar = (Temp - Troom) / max(Tmelt - Troom, 1e-300)
                    if tstar < 0.0:
                        tstar = 0.0
                    elif tstar > 1.0:
                        tstar = 1.0
                    eD_triax *= 1.0 + props[9] * tstar
                # D4 log term can flip the sign at rate < eps0; a non-positive
                # fracture strain is non-physical, so floor it at eD_triax/100.
                if eD_triax <= 0.0:
                    eD_triax = max(props[5] + props[6] * np.exp(props[7] * eta), 1e-300) * 0.01
                eD = eD_triax
            omega_new = omega_old + d_gamma / max(eD, 1e-300)

            u_f = 2.0 * Gf / max(sigma_y0, 1e-300)
            u_bar_new = u_bar_old
            D_new = D_old
            dDdu = 0.0
            if D_old < 1.0 and omega_new >= 1.0:
                if omega_old >= 1.0:
                    u_bar_new = u_bar_old + Lch * d_gamma
                else:
                    # Exact initiation crossing inside the step: only the
                    # post-initiation fraction (d_gamma - (1-omega_old)*eD)
                    # accumulates. The old full-step add overshot by O(step)
                    # and made coarse increments damage more than refined
                    # ones (same shear-storage signature as the A8 bug).
                    u_bar_new = (u_bar_old + Lch * (d_gamma - (1.0 - omega_old) * eD))
                if evol_type == 0:
                    D_new = u_bar_new / u_f
                    dDdu = 1.0 / u_f
                else:
                    D_new = 1.0 - np.exp(-3.0 * u_bar_new / u_f)
                    dDdu = 3.0 * (1.0 - D_new) / u_f
            failed = 1.0 if D_new >= 1.0 or D_old >= 1.0 else 0.0
            if failed > 0.5:
                D_new = 1.0
                dDdu = 0.0
            soften = 0.01 if failed > 0.5 else 1.0

            S_voigt = (soften * (1.0 - D_new)) * s_tilde.copy()
            S_voigt[0] += soften * (1.0 - D_new) * hydro_p
            S_voigt[1] += soften * (1.0 - D_new) * hydro_p
            S_voigt[2] += soften * (1.0 - D_new) * hydro_p

            if len(sdv_new) >= 10:
                n_flow = s_trial / max(norm_s, 1e-12)
                flow_fac = d_gamma * np.sqrt(1.5)
                for i in range(3):
                    sdv_new[i] = ep_old[i] + flow_fac * n_flow[i]
                for i in range(3, 6):
                    sdv_new[i] = ep_old[i] + 2.0 * flow_fac * n_flow[i]
                sdv_new[6] = eq_p_new
                sdv_new[7] = omega_new
                sdv_new[8] = u_bar_new
                sdv_new[9] = D_new

            # Consistent tangent: degraded J2 + softening outer term.
            beta0 = (3.0 * mu * d_gamma) / max(q_trial, 1e-12)
            beta1 = (3.0 * mu) / (3.0 * mu + H)
            n_vec = s_trial / max(norm_s, 1e-12)

            C_vol = np.zeros((6, 6), dtype=np.float64)
            for r in range(3):
                for c in range(3):
                    C_vol[r, c] = K

            C_dev = np.zeros((6, 6), dtype=np.float64)
            for r in range(3):
                for c in range(3):
                    C_dev[r, c] = - (2.0 / 3.0) * mu
                C_dev[r, r] += 2.0 * mu
            C_dev[3, 3] = mu
            C_dev[4, 4] = mu
            C_dev[5, 5] = mu

            C_ep = C_vol + (1.0 - beta0) * C_dev - 2.0 * mu * (beta1 - beta0) * np.outer(n_vec, n_vec)
            dgam_de = beta1 * np.sqrt(2.0 / 3.0) * n_vec
            dDde = dDdu * Lch * dgam_de
            sig_tilde = s_tilde.copy()
            sig_tilde[0] += hydro_p
            sig_tilde[1] += hydro_p
            sig_tilde[2] += hydro_p
            C_mat = soften * ((1.0 - D_new) * C_ep - np.outer(sig_tilde, dDde))

    elif mat_type == MAT_DRUCKER_PRAGER:
        # Linear Drucker-Prager, Abaqus shear criterion, K=1 (t=q, Mises circle):
        #   f = q + h*tanb - (d0 + H*eq),  g = q + h*tanpsi  (h tension-positive mean)
        # props: [E, nu, d0, H, beta_deg, psi_deg, K_lode (6th slot)]. beta=0
        # reduces to J2 exactly. K_lode=1 is the Mises circle; K<1 flattens
        # triaxial (omega=-30 deg). SDV: [0:6] ep, [6] eq_p. Apex return.
        E = props[0]
        nu = props[1]
        d0 = props[2]
        H = props[3]
        tanb = np.tan(props[4] * np.pi / 180.0)
        tanpsi = np.tan(props[5] * np.pi / 180.0)

        mu = E / (2.0 * (1.0 + nu))
        K = E / (3.0 * (1.0 - 2.0 * nu))

        ep_old = np.zeros(6, dtype=np.float64)
        eq_p_old = 0.0
        if len(sdv_prev) >= 7:
            for i in range(6):
                ep_old[i] = sdv_prev[i]
            eq_p_old = sdv_prev[6]

        e_trial = E_voigt - ep_old
        trace_e = e_trial[0] + e_trial[1] + e_trial[2]
        e_dev = np.zeros(6, dtype=np.float64)
        e_dev[0] = e_trial[0] - trace_e / 3.0
        e_dev[1] = e_trial[1] - trace_e / 3.0
        e_dev[2] = e_trial[2] - trace_e / 3.0
        e_dev[3] = e_trial[3]
        e_dev[4] = e_trial[4]
        e_dev[5] = e_trial[5]

        s_trial = np.zeros(6, dtype=np.float64)
        s_trial[0] = 2.0 * mu * e_dev[0]
        s_trial[1] = 2.0 * mu * e_dev[1]
        s_trial[2] = 2.0 * mu * e_dev[2]
        s_trial[3] = mu * e_dev[3]
        s_trial[4] = mu * e_dev[4]
        s_trial[5] = mu * e_dev[5]

        norm_s = np.sqrt(
            s_trial[0]**2 + s_trial[1]**2 + s_trial[2]**2 +
            2.0 * (s_trial[3]**2 + s_trial[4]**2 + s_trial[5]**2)
        )
        q_trial = np.sqrt(1.5) * norm_s
        hydro_tr = K * trace_e

        # Deviatoric Lode support is deliberately disabled (MAT14 slot 6
        # reserved, unused): the Mises-circle shear criterion is the verified
        # branch. Generalizing to t-quantile needs the Menetrey-Willig
        # substitution checked against the closed-form return map separately.
        f_trial = q_trial + hydro_tr * tanb - (d0 + H * eq_p_old)

        C_el = np.zeros((6, 6), dtype=np.float64)
        for r in range(3):
            for c in range(3):
                C_el[r, c] = K - (2.0 / 3.0) * mu
            C_el[r, r] += 2.0 * mu
        C_el[3, 3] = mu
        C_el[4, 4] = mu
        C_el[5, 5] = mu

        if f_trial <= 0.0:
            S_voigt = s_trial.copy()
            S_voigt[0] += hydro_tr
            S_voigt[1] += hydro_tr
            S_voigt[2] += hydro_tr
            C_mat = C_el.copy()
        else:
            D0 = 3.0 * mu + K * tanpsi * tanb + H
            if D0 <= 0.0:
                error_flag = 1
                return S_voigt, C_mat, sdv_new, error_flag
            d_lam = f_trial / D0
            q_new = q_trial - 3.0 * mu * d_lam
            n_vec = s_trial / max(norm_s, 1e-12)
            if q_new >= 0.0:
                ratio = q_new / max(q_trial, 1e-12)
                s_new = s_trial * ratio
                hydro_new = hydro_tr - K * tanpsi * d_lam
                eq_p_new = eq_p_old + d_lam
                S_voigt = s_new.copy()
                S_voigt[0] += hydro_new
                S_voigt[1] += hydro_new
                S_voigt[2] += hydro_new
                if len(sdv_new) >= 7:
                    flow_fac = d_lam * np.sqrt(1.5)
                    for i in range(3):
                        sdv_new[i] = ep_old[i] + flow_fac * n_vec[i]
                    for i in range(3, 6):
                        sdv_new[i] = ep_old[i] + 2.0 * flow_fac * n_vec[i]
                    sdv_new[0] += d_lam * tanpsi / 3.0
                    sdv_new[1] += d_lam * tanpsi / 3.0
                    sdv_new[2] += d_lam * tanpsi / 3.0
                    sdv_new[6] = eq_p_new
                # Consistent tangent: J2 radial part + pressure coupling.
                # dDlam = A*(n.de) + B*tr(de), A=Q1/D0, B=tb*K/D0, Q1=2m*sqrt1.5.
                Q1 = 2.0 * mu * np.sqrt(1.5)
                Acoef = Q1 / D0
                Bcoef = tanb * K / D0
                qq = max(q_trial * q_trial, 1e-24)
                cn = ((Q1 - 3.0 * mu * Acoef) * q_trial - q_new * Q1) / qq
                ct = -3.0 * mu * Bcoef / max(q_trial, 1e-12)
                one3 = np.zeros(6, dtype=np.float64)
                one3[0] = 1.0
                one3[1] = 1.0
                one3[2] = 1.0
                wrow = cn * n_vec + ct * one3
                vcol = -K * tanpsi * Acoef * n_vec - K * tanpsi * Bcoef * one3
                C_dev = np.zeros((6, 6), dtype=np.float64)
                for r in range(3):
                    for c in range(3):
                        C_dev[r, c] = - (2.0 / 3.0) * mu
                    C_dev[r, r] += 2.0 * mu
                C_dev[3, 3] = mu
                C_dev[4, 4] = mu
                C_dev[5, 5] = mu
                C_vol = np.zeros((6, 6), dtype=np.float64)
                for r in range(3):
                    for c in range(3):
                        C_vol[r, c] = K
                C_mat = C_vol + ratio * C_dev + np.outer(s_trial, wrow) + np.outer(one3, vcol)
            else:
                # Apex return (q=0): linear 1D solve for eq, exact volumetric
                # consistency via ep update, purely volumetric tangent.
                if tanb <= 0.0:
                    error_flag = 1
                    return S_voigt, C_mat, sdv_new, error_flag
                denom = K * tanpsi * tanb + H
                if denom <= 0.0:
                    error_flag = 1
                    return S_voigt, C_mat, sdv_new, error_flag
                eq_new = (hydro_tr * tanb - d0 + K * tanpsi * tanb * eq_p_old) / denom
                hydro_new = (d0 + H * eq_new) / tanb
                S_voigt = np.zeros(6, dtype=np.float64)
                S_voigt[0] = hydro_new
                S_voigt[1] = hydro_new
                S_voigt[2] = hydro_new
                if len(sdv_new) >= 7:
                    dtr = (hydro_tr - hydro_new) / max(K, 1e-300)
                    for i in range(6):
                        sdv_new[i] = ep_old[i]
                    sdv_new[0] += dtr / 3.0
                    sdv_new[1] += dtr / 3.0
                    sdv_new[2] += dtr / 3.0
                    sdv_new[6] = eq_new
                kfac = K * (1.0 - K * tanpsi * tanb / denom)
                C_mat = np.zeros((6, 6), dtype=np.float64)
                for r in range(3):
                    for c in range(3):
                        C_mat[r, c] = kfac

    elif mat_type == MAT_CONCRETE_DP:
        # Concrete damaged plasticity on a DP backbone (Lee-Fenves
        # spirit), backward Euler on EVERY plastic variable including
        # the tension weight r (solved so w(sig_end) = r; the consistency
        # condition is piecewise linear in dl and is solved exactly by
        # _cdp_march over the table rows, tables constant beyond the last
        # row). Tangent: self-contained central difference of
        # _cdp_response (exact against the coded law, per-column
        # adaptive step after Dennis & Schnabel 1983).
        S_voigt, sdv_new, error_flag = _cdp_response(
            E_voigt, sdv_prev, props, dt)
        if error_flag != 0:
            return S_voigt, C_mat, sdv_new, error_flag
        sqrt_eps = 1.4901161193847656e-08
        for j in range(6):
            h = sqrt_eps * max(abs(E_voigt[j]), 1.0)
            E_p = E_voigt.copy()
            E_p[j] += h
            E_m = E_voigt.copy()
            E_m[j] -= h
            S_p, sdv_p, e_p = _cdp_response(E_p, sdv_prev, props, dt)
            S_m, sdv_m, e_m = _cdp_response(E_m, sdv_prev, props, dt)
            if e_p != 0 or e_m != 0:
                # FD straddles an invalid state (apex snap-back): keep
                # the elastic tangent for that column.
                E = props[0]
                nu_ = props[1]
                lam_ = E * nu_ / ((1.0 + nu_) * (1.0 - 2.0 * nu_))
                mu_ = E / (2.0 * (1.0 + nu_))
                C_mat[0, 0] = lam_ + 2 * mu_; C_mat[0, 1] = lam_; C_mat[0, 2] = lam_
                C_mat[1, 0] = lam_; C_mat[1, 1] = lam_ + 2 * mu_; C_mat[1, 2] = lam_
                C_mat[2, 0] = lam_; C_mat[2, 1] = lam_; C_mat[2, 2] = lam_ + 2 * mu_
                C_mat[3, 3] = mu_
                C_mat[4, 4] = mu_
                C_mat[5, 5] = mu_
            else:
                for i2 in range(6):
                    C_mat[i2, j] = (S_p[i2] - S_m[i2]) / (2.0 * h)
    elif mat_type == MAT_HYPER_VISCOELASTIC:
        # Finite-strain Hyperelastic base + Multi-term Prony series (Simo 1987)
        # props: [base_model (1=NH, 4=AB, 8=MR), p0, p1, p2, n_terms, g1, tau1, g2, tau2, ..., g6, tau6]
        # Yeoh is REFUSED: its compressibility D1 has no slot of its own here
        # (the deck reader refuses MR/Yeoh for *VISCOELASTIC too; the slot
        # props[5] it used to read is the first Prony g1).
        base_model = int(props[0])
        p0 = props[1]
        p1 = props[2]
        p2 = props[3]
        n_terms = int(props[4])
        if n_terms < 1:
            n_terms = 1
        if n_terms > 6:
            n_terms = 6
        if base_model == MAT_HYPERELASTIC_YEOH:
            error_flag = 1
            return S_voigt, C_mat, sdv_new, error_flag

        # 1. Compute base instantaneous hyperelastic stress S_base_el
        if base_model == MAT_HYPERELASTIC_ARRUDA_BOYCE:
            mu = p0
            lambda_m = p1 if p1 > 0.0 else 3.0
            K = p2
            S_base_el = _arruda_boyce_pk2_voigt(E_voigt, mu, lambda_m, K)
        elif base_model == MAT_HYPERELASTIC_MOONEY_RIVLIN:
            c10 = p0; c01 = p1; d1 = p2
            S_base_el = _mooney_rivlin_pk2_voigt(E_voigt, c10, c01, d1)
        else:
            # Default to Neo-Hookean base
            mu = p0
            K = p1
            S_base_el = _neohookean_pk2_voigt(E_voigt, mu, K)

        # 2. Volumetric / deviatoric split, MODEL-INDEPENDENT:
        #   S_vol = ((S_base : C)/3) * Cinv,  S_dev = S_base - S_vol.
        # The old split (vol_k*lnJ*Cinv with vol_k guessed per model) put
        # model-dependent parts of the hydrostatic stress into the
        # deviatoric slot, so a held pure-volume change relaxed the
        # pressure (NeoHooke -2..7 %, Mooney-Rivlin -50 %). With this
        # split a hydrostatic S_base (pure volume change) gives
        # S_dev = 0 exactly: only deviatoric stress relaxes.
        S_vol_voigt, S_dev_el = _hyper_vol_split(S_base_el, E_voigt)

        # 3. Retrieve previous state: sdv layout [h_1 (6) .. h_6 (6), S_dev_prev (6)] (size 42)
        S_dev_prev = np.zeros(6, dtype=np.float64)
        if sdv_prev.shape[0] >= 42:
            for c in range(6):
                S_dev_prev[c] = sdv_prev[36 + c]
        elif sdv_prev.shape[0] >= 30:
            for c in range(6):
                S_dev_prev[c] = sdv_prev[24 + c]

        delta_S_dev = S_dev_el - S_dev_prev

        # 4. Multi-term Maxwell evolution (M <= 6)
        dt_safe = max(dt, 1e-12)
        sum_g = 0.0
        S_overstress_sum = np.zeros(6, dtype=np.float64)
        h_all_new = np.zeros((6, 6), dtype=np.float64)
        gamma_sum_factor = 0.0

        for m in range(n_terms):
            idx_g = 5 + 2 * m
            idx_tau = 6 + 2 * m
            g_m = props[idx_g]
            tau_m = max(props[idx_tau], 1e-12)
            sum_g += g_m

            xi_m = dt_safe / tau_m
            if xi_m < 1e-6:
                # series: (1 - exp(-xi))/xi = 1 - xi/2 + O(xi^2); the direct
                # formula cancels catastrophically for tiny xi and pushes a
                # ~1e-8 relative error into the fresh-state (dt -> 0) stress.
                beta_m = 1.0 - xi_m
                gamma_m = 1.0 - 0.5 * xi_m
            else:
                beta_m = np.exp(-xi_m)
                gamma_m = (1.0 - beta_m) / xi_m

            gamma_sum_factor += g_m * gamma_m

            h_m_old = np.zeros(6, dtype=np.float64)
            if sdv_prev.shape[0] >= 42:
                for c in range(6):
                    h_m_old[c] = sdv_prev[m * 6 + c]
            elif sdv_prev.shape[0] >= 30 and m < 4:
                for c in range(6):
                    h_m_old[c] = sdv_prev[m * 6 + c]

            for c in range(6):
                h_m_new = beta_m * h_m_old[c] + g_m * gamma_m * delta_S_dev[c]
                h_all_new[m, c] = h_m_new
                S_overstress_sum[c] += h_m_new

        # Save updated SDVs
        if sdv_new.shape[0] >= 42:
            for m in range(n_terms):
                for c in range(6):
                    sdv_new[m * 6 + c] = h_all_new[m, c]
            for c in range(6):
                sdv_new[36 + c] = S_dev_el[c]
        elif sdv_new.shape[0] >= 30:
            for m in range(min(n_terms, 4)):
                for c in range(6):
                    sdv_new[m * 6 + c] = h_all_new[m, c]
            for c in range(6):
                sdv_new[24 + c] = S_dev_el[c]

        g_inf = 1.0 - sum_g
        S_voigt = S_vol_voigt + g_inf * S_dev_el + S_overstress_sum

        # 5. Algorithmic Tangent Modulus.
        # dS/dE = dS_vol/dE + f (C_base - dS_vol/dE)
        #       = f C_base + (1-f) dS_vol/dE,  f = g_inf + sum g_m gamma_m
        # (dh_m/dE = g_m gamma_m dS_dev/dE; dS_dev/dE = C_base - dS_vol/dE).
        # dS_vol/dE is the central difference of the model-independent
        # S_vol projection itself (Sp/Sm already computed).
        sqrt_eps = 1.4901161193847656e-08
        C_base = np.zeros((6, 6), dtype=np.float64)
        dSvol_dE = np.zeros((6, 6), dtype=np.float64)
        for j in range(6):
            h = sqrt_eps * max(abs(E_voigt[j]), 1.0)
            E_p = E_voigt.copy()
            E_p[j] += h
            E_m = E_voigt.copy()
            E_m[j] -= h
            if base_model == MAT_HYPERELASTIC_ARRUDA_BOYCE:
                Sp = _arruda_boyce_pk2_voigt(E_p, mu, lambda_m, K)
                Sm = _arruda_boyce_pk2_voigt(E_m, mu, lambda_m, K)
            elif base_model == MAT_HYPERELASTIC_MOONEY_RIVLIN:
                Sp = _mooney_rivlin_pk2_voigt(E_p, c10, c01, d1)
                Sm = _mooney_rivlin_pk2_voigt(E_m, c10, c01, d1)
            else:
                Sp = _neohookean_pk2_voigt(E_p, mu, K)
                Sm = _neohookean_pk2_voigt(E_m, mu, K)
            for i in range(6):
                C_base[i, j] = (Sp[i] - Sm[i]) / (2.0 * h)
            Svol_p, _Sdev_p = _hyper_vol_split(Sp, E_p)
            Svol_m, _Sdev_m = _hyper_vol_split(Sm, E_m)
            for i in range(6):
                dSvol_dE[i, j] = (Svol_p[i] - Svol_m[i]) / (2.0 * h)

        factor_visco = g_inf + gamma_sum_factor
        for r in range(6):
            for c in range(6):
                C_mat[r, c] = factor_visco * C_base[r, c] \
                    + (1.0 - factor_visco) * dSvol_dE[r, c]

    elif mat_type == MAT_CUSTOM_ELASTIC:
        # props: flattened 6x6 matrix (36 values)
        for i in range(6):
            for j in range(6):
                C_mat[i, j] = props[6 * i + j]
        S_voigt = C_mat @ E_voigt

    else:
        # Unsupported material type fallback
        error_flag = 2

    return S_voigt, C_mat, sdv_new, error_flag


@njit(fastmath=True, cache=True)
def elastic_moduli(mat_type: int, props: np.ndarray):
    """Reference-state elastic moduli (mu, K) for EVERY material id, one
    explicit branch per id, in the same layout `material_dispatch_3d` reads.

    Returns (mu, K, err); err=1 for ids that have no solid moduli
    (cohesive) or a refused base (Yeoh under hyper-viscoelastic: its d1
    slot is the first Prony g1).

    Why this exists (task4): the H3 value-shape guessing cleanup left the
    mixed elements' last `else` reading `[mu, K]`, and `[E, nu, ...]`
    materials without an explicit branch fell into it as mu=E, K=nu=0.3
    (C3D8H PLASTIC/DP/CDP and CPE4IH/C3D8IH DP/CDP bulk 62 % off; measured
    by a2_a7_repro/chk_hybrid_bulk.py). The old guessing hit those cases
    only by accident; the elements call this single source instead.
    """
    if mat_type == MAT_LINEAR_ELASTIC:                      # 0: [E, nu]
        E_ = props[0]
        nu_ = props[1]
        return E_ / (2.0 * (1.0 + nu_)), E_ / (3.0 * max(1.0 - 2.0 * nu_, 1e-9)), 0
    elif mat_type == MAT_HYPERELASTIC_NEOHOOKEAN:           # 1: [mu, K]
        return props[0], max(props[1], 1e-8), 0
    elif mat_type == MAT_J2_PLASTICITY:                     # 2: [E, nu, sy0, H, ...]
        E_ = props[0]
        nu_ = props[1]
        return E_ / (2.0 * (1.0 + nu_)), E_ / (3.0 * max(1.0 - 2.0 * nu_, 1e-9)), 0
    elif mat_type == MAT_VISCOELASTIC_PRONY:                # 3: [E, nu, g1, tau1]
        E_ = props[0]
        nu_ = props[1]
        return E_ / (2.0 * (1.0 + nu_)), E_ / (3.0 * max(1.0 - 2.0 * nu_, 1e-9)), 0
    elif mat_type == MAT_HYPERELASTIC_ARRUDA_BOYCE:         # 4: [mu, lambda_m, K]
        return props[0], max(props[2], 1e-8), 0
    elif mat_type == MAT_HYPERELASTIC_YEOH:                 # 5: [c10, c20, c30, d1, d2, d3]
        d1_ = max(props[3], 1e-12)
        return 2.0 * props[0], 2.0 / d1_, 0
    elif mat_type == MAT_HYPER_VISCOELASTIC:                # 6: [base, p0, p1, p2, n, g, tau, ...]
        base_ = int(props[0])
        if base_ == MAT_HYPERELASTIC_ARRUDA_BOYCE:          # AB: [mu, lambda_m, K]
            return props[1], max(props[3], 1e-8), 0
        elif base_ == MAT_HYPERELASTIC_MOONEY_RIVLIN:       # MR: [c10, c01, d1]
            d1_ = max(props[3], 1e-12)
            return 2.0 * (props[1] + props[2]), 2.0 / d1_, 0
        elif base_ == MAT_HYPERELASTIC_YEOH:
            return 0.0, 0.0, 1  # refused base (d1 collides with Prony g1)
        elif base_ == MAT_HYPERELASTIC_NEOHOOKEAN:          # NH: [mu, K]
            return props[1], max(props[2], 1e-8), 0
        else:
            return 0.0, 0.0, 1
    elif mat_type == MAT_J2_PLASTICITY_NONLINEAR:           # 7: [E, nu, sy0, H_lin, R_inf, b]
        E_ = props[0]
        nu_ = props[1]
        return E_ / (2.0 * (1.0 + nu_)), E_ / (3.0 * max(1.0 - 2.0 * nu_, 1e-9)), 0
    elif mat_type == MAT_HYPERELASTIC_MOONEY_RIVLIN:        # 8: [c10, c01, d1]
        d1_ = max(props[2], 1e-12)
        return 2.0 * (props[0] + props[1]), 2.0 / d1_, 0
    elif mat_type == MAT_HYPERELASTIC_OGDEN:                # 9: [n, d1, mu1, a1, mu2, a2, ...]
        n_ = int(props[0])
        mu_ = 0.0
        for p in range(min(n_, 6)):
            mu_ += props[2 + 2 * p]
        return mu_, 2.0 / max(props[1], 1e-12), 0
    elif mat_type == MAT_HYPERELASTIC_POLYNOMIAL:           # 10: [c10, c01, c20, c11, c02, d1, d2]
        d1_ = max(props[5], 1e-12)
        return 2.0 * (props[0] + props[1]), 2.0 / d1_, 0
    elif mat_type == MAT_HYPERELASTIC_MARLOW:               # 11: [c10, c20, c30, d1, d2, d3]
        d1_ = max(props[3], 1e-12)
        return 2.0 * props[0], 2.0 / d1_, 0
    elif mat_type == MAT_J2_PLASTICITY_TABULAR:             # 12: [E, nu, n_pts, ...]
        E_ = props[0]
        nu_ = props[1]
        return E_ / (2.0 * (1.0 + nu_)), E_ / (3.0 * max(1.0 - 2.0 * nu_, 1e-9)), 0
    elif mat_type == MAT_J2_DUCTILE_DAMAGE:                 # 13: [E, nu, ...]
        E_ = props[0]
        nu_ = props[1]
        return E_ / (2.0 * (1.0 + nu_)), E_ / (3.0 * max(1.0 - 2.0 * nu_, 1e-9)), 0
    elif mat_type == MAT_DRUCKER_PRAGER:                    # 14: [E, nu, d0, H, beta, psi, ...]
        E_ = props[0]
        nu_ = props[1]
        return E_ / (2.0 * (1.0 + nu_)), E_ / (3.0 * max(1.0 - 2.0 * nu_, 1e-9)), 0
    elif mat_type == MAT_CONCRETE_DP:                       # 15: [E, nu, beta, psi, ...]
        E_ = props[0]
        nu_ = props[1]
        return E_ / (2.0 * (1.0 + nu_)), E_ / (3.0 * max(1.0 - 2.0 * nu_, 1e-9)), 0
    elif mat_type == MAT_ORTHOTROPIC_CYLINDRICAL:           # 17: flattened C matrix
        lam_ = props[1]
        mu_ = props[21]
        return mu_, lam_ + (2.0 / 3.0) * mu_, 0
    elif mat_type == MAT_CUSTOM_ELASTIC:                    # 99: flattened C matrix (36)
        lam_ = props[1]
        mu_ = props[21]
        return mu_, lam_ + (2.0 / 3.0) * mu_, 0
    else:
        # cohesive (18) and anything unknown: no solid moduli
        return 0.0, 0.0, 1


@njit(fastmath=True, cache=True)
def material_dispatch_2d(
    mat_type: int,
    props: np.ndarray,
    sdv_prev: np.ndarray,
    eps_2d: np.ndarray,
    dt: float = 0.0
):
    """
    2D Plane Strain Material Dispatcher (Abaqus UMAT parity).
    Computes 2D Cauchy/PK2 stress vector [s_xx, s_yy, s_xy] and 3x3 consistent tangent C_mat_2d.
    Supports Linear Elasticity, J2 Plasticity (Linear/Nonlinear/Tabular), etc.
    """
    # Fast path for linear elastic
    # Only id 0 is linear elastic. Id 1 is MAT_HYPERELASTIC_NEOHOOKEAN in the
    # shared table; it used to be caught here too, so every 2D Neo-Hooke
    # material silently ran as linear elastic (keyword audit 2026-10-04).
    if mat_type == MAT_LINEAR_ELASTIC:
        E = props[0]
        nu = props[1]
        c_fac = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
        C11 = c_fac * (1.0 - nu)
        C12 = c_fac * nu
        C33 = c_fac * 0.5 * (1.0 - 2.0 * nu)

        sigma = np.zeros(3, dtype=np.float64)
        sigma[0] = C11 * eps_2d[0] + C12 * eps_2d[1]
        sigma[1] = C12 * eps_2d[0] + C11 * eps_2d[1]
        sigma[2] = C33 * eps_2d[2]

        C_mat_2d = np.zeros((3, 3), dtype=np.float64)
        C_mat_2d[0, 0] = C11
        C_mat_2d[0, 1] = C12
        C_mat_2d[1, 0] = C12
        C_mat_2d[1, 1] = C11
        C_mat_2d[2, 2] = C33
        return sigma, C_mat_2d, sdv_prev, 0

    # General nonlinear path via 3D dispatch
    E_voigt = np.zeros(6, dtype=np.float64)
    E_voigt[0] = eps_2d[0]
    E_voigt[1] = eps_2d[1]
    E_voigt[3] = eps_2d[2]

    F_dummy = np.eye(3, dtype=np.float64)
    detF_dummy = 1.0

    S_voigt, C_6x6, sdv_new, err = material_dispatch_3d(
        mat_type, props, sdv_prev, E_voigt, F_dummy, detF_dummy, dt
    )

    sigma = np.zeros(3, dtype=np.float64)
    sigma[0] = S_voigt[0]
    sigma[1] = S_voigt[1]
    sigma[2] = S_voigt[3]

    C_mat_2d = np.zeros((3, 3), dtype=np.float64)
    C_mat_2d[0, 0] = C_6x6[0, 0]
    C_mat_2d[0, 1] = C_6x6[0, 1]
    C_mat_2d[0, 2] = C_6x6[0, 3]

    C_mat_2d[1, 0] = C_6x6[1, 0]
    C_mat_2d[1, 1] = C_6x6[1, 1]
    C_mat_2d[1, 2] = C_6x6[1, 3]

    C_mat_2d[2, 0] = C_6x6[3, 0]
    C_mat_2d[2, 1] = C_6x6[3, 1]
    C_mat_2d[2, 2] = C_6x6[3, 3]

    return sigma, C_mat_2d, sdv_new, err


@njit(cache=True)
def is_hyperelastic_material(mat_type: int) -> bool:
    """Materials whose law is written in finite-strain (Green-Lagrange / F) form: Neo-Hookean, Arruda-Boyce, Yeoh,
    their viscoelastic / Ogden-type siblings. Everything else (linear elastic, the J2 family) is a small-strain law
    in these elements."""
    return (mat_type == 1 or mat_type == 4 or mat_type == 5 or mat_type == 6 or mat_type == 8
            or mat_type == 9 or mat_type == 10 or mat_type == 11)


@njit(cache=True)
def resolve_hourglass_mode(code: float, mat_type: int) -> float:
    """Hourglass control a reduced-integration kernel applies: 0 = ENHANCED, 1 = STIFFNESS.

    `code` is the section-controls value (0 ENHANCED, 1 STIFFNESS, 2 VISCOUS, HG_UNSET = not given). Not given
    resolves as the Keywords Guide says (*SECTION CONTROLS, HOURGLASS): STIFFNESS, except ENHANCED for
    hyperelastic materials. The in-house default had been ENHANCED for everything, which for C3D8R is the
    constant G*Le/12 stabilization and locks pure bending (bending ratio 0.498, LOCKED)."""
    if code != 3.0:
        return code
    if (mat_type == 1 or mat_type == 4 or mat_type == 5 or mat_type == 6 or mat_type == 8
            or mat_type == 9 or mat_type == 10 or mat_type == 11):
        return 0.0
    return 1.0
