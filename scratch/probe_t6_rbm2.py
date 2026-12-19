import math
import numpy as np
from tests.test_p2_1_variational_cr import COORDS, _plastic_props, _eval
from dispsolver.element2d.cr_wrapper_2d import (
    _extract_corotational_variational_quad2d, compute_cpe4i_element_numba,
    compute_cpe4i_cr_element_numba,
)

mid, props = _plastic_props(4000.0, 0.3, 80.0, 400.0)
th = math.radians(40.0)
R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
u_sh = np.zeros((4, 2)); u_sh[:, 0] = COORDS[:, 1]
x_sh = (COORDS + u_sh) @ R.T + np.array([1.2, -0.7])
u_sh = (x_sh - COORDS).reshape(8)
sdvs_hist = np.zeros((4, 8))
_, _, _ = _eval(compute_cpe4i_element_numba, COORDS, u_sh, mid, props, sdvs_hist)

Q2 = R @ R
x_pure1 = COORDS @ R.T + np.array([2.5, -1.3])
x_pure2 = COORDS @ Q2.T + np.array([-1.1, 0.6])
u_rbm1 = (x_pure1 - COORDS).reshape(8)
u_rbm2 = (x_pure2 - COORDS).reshape(8)

R1, ul1, p1, q1, g1, H1, G1 = _extract_corotational_variational_quad2d(COORDS, u_rbm1)
R2, ul2, p2, q2, g2, H2, G2 = _extract_corotational_variational_quad2d(COORDS, u_rbm2)
fl, _, _ = _eval(compute_cpe4i_element_numba, COORDS, np.zeros(8), mid, props, sdvs_hist.copy())

f1 = G1.T @ fl
f2 = G2.T @ fl
Qb = np.kron(np.eye(4), R)  # blockdiag(R40)
print("g2 - Qb g1:", float(np.linalg.norm(g2 - Qb @ g1)))
print("q2 - q1:", float(np.linalg.norm(q2 - q1)))
print("T2^T fl - Qb T1^T fl:", float(np.linalg.norm(G2.T @ fl - Qb @ (G1.T @ fl))))
# per-part
T1 = G1 - np.outer(q1, g1)  # not exactly; G = T + q g^T so T = G - q g^T
T2 = G2 - np.outer(q2, g2)
print("T2 - Qb T1:", float(np.linalg.norm(T2 - Qb @ T1)))
print("R2 - R1 @ R40.T:", float(np.linalg.norm(R2 - R1 @ R.T)))
# difference of the two force terms
print("f2 - Qb f1:", float(np.linalg.norm(f2 - Qb @ f1)))
d1 = g1 * float(q1 @ fl)
d2 = g2 * float(q2 @ fl)
print("g1 m1:", d1, " g2 m2:", d2, " Qb d1:", Qb @ d1)
