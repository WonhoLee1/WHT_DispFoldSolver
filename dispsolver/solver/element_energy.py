"""Element-wise strain energy from element internal forces.

    W = 1/2 sum_e u_e . f_e      in the element's co-rotated frame

f_e is the ELEMENT force (not the assembled vector: shared nodes would be counted
once per element). With a rigid rotation R_e (Kabsch) of the element,
u_local = R^T (x - x_c) - (X - X_c) and f_local = R^T f, so

    W_e = 1/2 sum_a [ (x_a - x_c) . f_a  -  (X_a - X_c) . (R^T f_a) ].

The solvers keep the last assembly's element forces (a "term" per element group);
the energy is evaluated only when asked for.
"""
from __future__ import annotations

import numpy as np


def group_strain_energy(node_coords: np.ndarray, conn: np.ndarray, u_eval: np.ndarray, f_elems: np.ndarray,
                        dim: int, nlgeom: bool, axisymmetric: bool = False) -> float:
    """Strain energy of one element group. u_eval: translational DOFs (dim per node),
    f_elems: (ne, dim*nn) element forces in the same (global) frame."""
    conn = np.asarray(conn)
    ne, nn = conn.shape
    if ne == 0:
        return 0.0
    X = np.asarray(node_coords, dtype=np.float64)[:, :dim][conn]
    U = np.asarray(u_eval, dtype=np.float64).reshape(-1, dim)[conn]
    F = np.asarray(f_elems, dtype=np.float64).reshape(ne, nn, dim)
    if axisymmetric:
        # hoop forces do not sum to zero and an r-z rotation is not a rigid motion
        return 0.5 * float(np.sum(U * F))
    x = X + U
    xr = x - x.mean(axis=1, keepdims=True)
    Xr = X - X.mean(axis=1, keepdims=True)
    if nlgeom:
        W, _, Vt = np.linalg.svd(np.einsum("eai,eaj->eij", xr, Xr))
        W[np.linalg.det(W @ Vt) < 0.0, :, -1] *= -1.0
        F_local = np.einsum("eij,eai->eaj", W @ Vt, F)          # R^T f
    else:
        F_local = F
    return 0.5 * float(np.sum(xr * F) - np.sum(Xr * F_local))
