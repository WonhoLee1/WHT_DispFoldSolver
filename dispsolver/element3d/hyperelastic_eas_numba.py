"""Incompatible-mode element for finite-strain hyperelasticity (CPE4I; the kernel is written for 2D and 3D).

Abaqus Theory Guide 3.2.5, "Continuum elements with incompatible modes", geometrically nonlinear formulation: the
modes are added to the deformation gradient of the increment, not to the total one (the total form of Simo and Armero
fails the patch test once the element is distorted):

    Fbar_n+1 = dFbar Fbar_n,   dFbar = (dx_n+1/dx_n + sum_i alpha_i (x) h_i) exp(sum_j beta_j psi_j)
    h_i = j(0)/j(xi) xi_i t^-T e_i,   psi_j = j(0)/j(xi) theta_j,   t = dx_n/dxi at the centre

with every geometric quantity at the start of the increment, from the nodal displacements only.  theta = xi eta in 2D
and xi eta, xi zeta, eta zeta, xi eta zeta in 3D; in plane strain the volumetric mode acts in the plane (F33 = 1).

alpha and beta start from zero in every increment and are eliminated in the element.  The potential of the increment is

    Pi = int W(Fbar) / det(Fbar_n) dv_n

whose variation is int sigma : dLbar det(dFbar) dv_n.  For a homogeneous increment h_i and psi_j integrate to zero, so a
distorted patch stays homogeneous; integrating over dV0 instead would lose that.  The stiffness is symmetric.

Limit: as in every element of this kind the modes lose their stiffness under a pressure of several times the shear
modulus (a nearly incompressible material stretched by some percent in volume); the element then finds another minimum
or reports an error, which cuts the increment back.

The converged Fbar_n (minus the identity) and the displacement of the start of the increment are kept in the last
n*n + n state variables of the element: one Gauss point and one node per row.
"""
import numpy as np
from numba import njit, prange

from dispsolver.element3d.hyperelastic_tl_numba import _G2, _inv_det, material_point, spatial_operators

LOCAL_ITERATIONS = 60


def extra_state(n: int) -> int:
    """State variables per row that the element keeps besides those of the material."""
    return n * n + n


def corner_points(n: int):
    from dispsolver.element3d.hyperelastic_tl_numba import _HEX, _QUAD, _RULES
    nodes = np.array(_QUAD if n == 2 else _HEX, float)
    return nodes, np.array(_RULES["QUAD4_FBAR" if n == 2 else "HEX8_FBAR"][2], float)


@njit(cache=True)
def _shape_gradient(nodes, xi):
    nn, n = nodes.shape
    dN = np.ones((nn, n)) / 2.0 ** n
    for a in range(nn):
        for d in range(n):
            for e in range(n):
                dN[a, d] *= nodes[a, d] if e == d else 1.0 + nodes[a, e] * xi[e]
    return dN


@njit(cache=True)
def _increment_start(x_n, nodes, points):
    """Gradients with respect to x_n of the nodes and of the modes alpha, the modes psi, and dv_n."""
    nn, n = nodes.shape
    ng = len(points)
    nb = 1 if n == 2 else 4
    h = np.zeros((ng, nn + n, n)); psi = np.zeros((ng, nb)); dv = np.empty(ng)
    tinv, j0 = _inv_det(x_n.T.copy() @ _shape_gradient(nodes, np.zeros(n)))
    if not j0 > 0.0:
        return h, psi, dv, 1
    for q in range(ng):
        xi = points[q]
        dN = _shape_gradient(nodes, xi)
        jinv, j = _inv_det(x_n.T.copy() @ dN)
        if not j > 0.0:
            return h, psi, dv, 1
        dv[q] = j
        h[q, :nn] = dN @ jinv
        for i in range(n):
            h[q, nn + i] = j0 / j * xi[i] * tinv[i]
        psi[q, 0] = j0 / j * xi[0] * xi[1]
        if n == 3:
            psi[q, 1] = j0 / j * xi[0] * xi[2]
            psi[q, 2] = j0 / j * xi[1] * xi[2]
            psi[q, 3] = j0 / j * xi[0] * xi[1] * xi[2]
    return h, psi, dv, 0


@njit(cache=True)
def _force_and_stiffness(d, beta, Fn, h, psi, dv, mat_type, props, sdvs, dt):
    """First and second variation of Pi; d holds the displacement increments of the nodes and alpha."""
    ng, nm, n = h.shape
    nb = psi.shape[1]
    nd = nm * n + nb
    f = np.zeros(nd); K = np.zeros((nd, nd)); Fb_new = np.empty((ng, n, n)); sdv_out = sdvs.copy()
    L = np.zeros((n * n, nd)); a = np.zeros(nd); tl = np.zeros(nd); geo = np.zeros((n * n, n * n))
    failed = 0
    for q in range(ng):
        A = np.eye(n) + d.T.copy() @ h[q]
        Ainv, detA = _inv_det(A)
        if not detA > 0.0:
            return f, K, Fb_new, sdv_out, 1
        rho = np.exp((beta * psi[q]).sum())
        Fb_new[q] = rho * (A @ Fn[q].copy())
        Fb, S, D, sdv_new, err = material_point(Fb_new[q], 1.0, mat_type, props, sdvs[q].copy(), dt)
        if err:
            failed = 1
        for s in range(min(len(sdv_new), sdvs.shape[1])):
            sdv_out[q, s] = sdv_new[s]
        T, Sv, Dv, tau = spatial_operators(Fb, S, D, n)
        g = h[q].copy() @ Ainv
        _, det_n = _inv_det(Fn[q].copy())
        weight = dv[q] / det_n
        L[:] = 0.0
        for m in range(nm):
            for i in range(n):
                tl[m * n + i] = 0.0
                for j in range(n):
                    L[i * n + j, m * n + i] = g[m, j]
                    tl[m * n + i] += tau[i, j] * g[m, j]
        p = 0.0
        for i in range(n):
            p += tau[i, i]
            for b in range(nb):
                L[i * n + i, nm * n + b] = psi[q, b]
        a[nm * n:] = psi[q]
        B = T @ L
        f += B.T @ Sv * weight
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    geo[i * n + j, i * n + k] = tau[j, k]
        K += (B.T @ (Dv @ B) + L.T @ (geo @ L)) * weight
        for r in range(nd):
            for s in range(nd):
                K[r, s] += (a[s] * tl[r] + a[r] * tl[s] + a[r] * a[s] * p) * weight
    return f, K, Fb_new, sdv_out, failed


@njit(cache=True)
def _solve_positive_definite(A, b, shift):
    """(x, ok): (A + shift diag|A|) x = b by Cholesky; ok is False when the matrix is not positive definite."""
    m = len(b)
    C = np.zeros((m, m)); x = b.copy()
    for i in range(m):
        for j in range(i + 1):
            s = A[i, j] + (shift * abs(A[i, i]) if i == j else 0.0)
            for k in range(j):
                s -= C[i, k] * C[j, k]
            if i == j:
                if not s > 1e-14 * abs(A[i, i]):
                    return x, False
                C[i, i] = np.sqrt(s)
            else:
                C[i, j] = s / C[j, j]
    for i in range(m):
        for k in range(i):
            x[i] -= C[i, k] * x[k]
        x[i] /= C[i, i]
    for i in range(m - 1, -1, -1):
        for k in range(i + 1, m):
            x[i] -= C[k, i] * x[k]
        x[i] /= C[i, i]
    return x, True


@njit(cache=True)
def incompatible_element(X, u, nodes, points, mat_type, props, sdvs, dt):
    """(f, K, error); sdvs is replaced by the state at the end of the increment."""
    nn, n = X.shape
    ng = len(points)
    ns = sdvs.shape[1] - n * n - n
    Fn = np.empty((ng, n, n)); u_n = np.empty((nn, n))
    for q in range(ng):
        for i in range(n):
            u_n[q, i] = sdvs[q, ns + n * n + i]
            for j in range(n):
                Fn[q, i, j] = sdvs[q, ns + i * n + j] + (1.0 if i == j else 0.0)
    nu = nn * n
    h, psi, dv, err = _increment_start(X + u_n, nodes, points)
    if err:
        return np.zeros(nu), np.zeros((nu, nu)), 1
    nb = psi.shape[1]
    d = np.zeros((nn + n, n)); beta = np.zeros(nb)
    d[:nn] = u - u_n
    state = sdvs[:, :ns].copy()
    length = np.abs(X - X[0]).max()
    f, K, Fb, sdv_new, err = _force_and_stiffness(d, beta, Fn, h, psi, dv, mat_type, props, state, dt)
    if err:
        return np.zeros(nu), np.zeros((nu, nu)), 1
    for it in range(LOCAL_ITERATIONS):
        # the potential is minimised over the modes: a trial state far from equilibrium can have an indefinite Kqq,
        # which is shifted until it is positive definite so that the step goes downhill
        Kqq, r = K[nu:, nu:].copy(), f[nu:].copy()
        dq, positive = _solve_positive_definite(Kqq, -r, 0.0)
        minimum = positive
        shift = 1e-3
        while not positive and shift < 1e6:
            dq, positive = _solve_positive_definite(Kqq, -r, shift)
            shift *= 10.0
        if not positive:
            break
        slope = (dq * r).sum()
        stiffest = 0.0
        for i in range(nu):
            stiffest = max(stiffest, abs(K[i, i]))
        # converged when the force on the modes is round-off (also where the modes are not stable, as in a homogeneous
        # state under high pressure), or when the next step would change them by round-off
        if np.abs(r).max() <= 1e-14 * stiffest * length or (minimum and abs(slope) <= 1e-24 * stiffest * (d * d).sum()):
            Kuq = K[:nu, nu:].copy()
            Kcond = K[:nu, :nu] - Kuq @ np.linalg.solve(Kqq, Kuq.T.copy())
            for q in range(ng):
                sdvs[q, :ns] = sdv_new[q]
                for i in range(n):
                    sdvs[q, ns + n * n + i] = u[q, i]
                    for j in range(n):
                        sdvs[q, ns + i * n + j] = Fb[q, i, j] - (1.0 if i == j else 0.0)
            return f[:nu].copy(), Kcond, 0
        step, accepted = 1.0, False
        for _ in range(12):
            d_try, beta_try = d.copy(), beta + step * dq[n * n:]
            for i in range(n):
                for j in range(n):
                    d_try[nn + i, j] += step * dq[i * n + j]
            f, K, Fb, sdv_new, err = _force_and_stiffness(d_try, beta_try, Fn, h, psi, dv, mat_type, props, state, dt)
            # along the step the derivative of the potential must not have grown past its starting size
            if not err and (dq * f[nu:]).sum() <= 0.9 * abs(slope):
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        d, beta = d_try, beta_try
    return np.zeros(nu), np.zeros((nu, nu)), 1


@njit(cache=True, parallel=True)
def assemble_mesh_hyperelastic_eas(node_coords, elem_conn, u_global, elem_mat_types, elem_props, elem_sdvs, dt,
                                   nodes, points):
    ne = elem_conn.shape[0]
    nn, n = nodes.shape
    f = np.zeros((ne, nn * n)); K = np.zeros((ne, nn * n, nn * n)); errors = np.zeros(ne, dtype=np.int64)
    for e in prange(ne):
        X = np.empty((nn, n)); u = np.empty((nn, n))
        for m in range(nn):
            for i in range(n):
                X[m, i] = node_coords[elem_conn[e, m], i]
                u[m, i] = u_global[elem_conn[e, m] * n + i]
        state = elem_sdvs[e, :len(points)].copy()
        f[e], K[e], errors[e] = incompatible_element(X, u, nodes, points, elem_mat_types[e], elem_props[e], state, dt)
        elem_sdvs[e, :len(points)] = state
    return f, K, int(errors.sum() > 0)


def assemble_finite_strain_hyperelastic(rule, node_coords, elem_conn, u_global, elem_mat_types, elem_props, elem_sdvs, dt):
    """(f, K, error) of a kernel whose KernelInfo names `rule`."""
    if rule.endswith("_INCOMPATIBLE"):
        return assemble_mesh_hyperelastic_eas(node_coords, elem_conn, u_global, elem_mat_types, elem_props, elem_sdvs,
                                              dt, *corner_points(node_coords.shape[1]))
    if rule == "TRI6_MODIFIED":
        from dispsolver.element2d.cpe6m_hyperelastic_numba import assemble_mesh_cpe6m_hyperelastic
        return assemble_mesh_cpe6m_hyperelastic(node_coords, elem_conn, u_global, elem_mat_types, elem_props, elem_sdvs, dt)
    from dispsolver.element3d.hyperelastic_tl_numba import assemble_mesh_hyperelastic_tl, element_table
    return assemble_mesh_hyperelastic_tl(node_coords, elem_conn, u_global, elem_mat_types, elem_props, elem_sdvs, dt,
                                         *element_table(rule))


def element_cauchy(rule, X, u, mat_type, props, sdvs):
    """(stresses, F, volumes) at the integration points of one element: Cauchy stress and deformation gradient as the
    element uses them (3 x 3), and the current volumes; None where the element has no valid state."""
    X, u, n = np.array(X, float), np.array(u, float), X.shape[1]
    props, sdvs = np.array(props, float), np.array(sdvs, float)
    if rule == "TRI6_MODIFIED":
        from dispsolver.element2d.cpe6m_hyperelastic_numba import cell_deformation
        points = cell_deformation(X, u, mat_type, props, sdvs)
    elif rule.endswith("_INCOMPATIBLE"):
        # the modes were integrated over the increments: the converged Fbar is kept with the state
        nodes, gp = corner_points(n)
        ns = sdvs.shape[1] - extra_state(n)
        gradients = [_shape_gradient(nodes, xi) for xi in gp]
        points = [(np.eye(n) + sdvs[q, ns:ns + n * n].reshape(n, n), np.linalg.det(X.T @ g))
                  for q, g in enumerate(gradients)]
    else:
        from dispsolver.element3d.hyperelastic_tl_numba import element_kinematics, element_table
        F, _, _, dV, ratio, _, _, err = element_kinematics(X, X + u, *element_table(rule))
        points = None if err else [(F[q] * ratio[q], dV[q]) for q in range(len(dV))]
    if points is None:
        return None
    stresses, gradients, volumes = [], [], []
    for q, (F, volume) in enumerate(points):
        Fb, S, _, _, err = material_point(np.ascontiguousarray(F), 1.0, mat_type, props, sdvs[q].copy(), 0.0)
        J = np.linalg.det(Fb)
        if err or not J > 0.0:
            return None
        T = np.array([[S[0], S[3], S[5]], [S[3], S[1], S[4]], [S[5], S[4], S[2]]])
        stresses.append(Fb @ T @ Fb.T / J); gradients.append(Fb); volumes.append(J * volume)
    return stresses, gradients, volumes
