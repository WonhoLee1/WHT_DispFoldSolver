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
_, _, err = _eval(compute_cpe4i_element_numba, COORDS, u_sh, mid, props, sdvs_hist)
print("hist sdvnorm", float(np.linalg.norm(sdvs_hist)))

Q2 = R @ R
x_pure1 = COORDS @ R.T + np.array([2.5, -1.3])
x_pure2 = COORDS @ Q2.T + np.array([-1.1, 0.6])
u_rbm1 = (x_pure1 - COORDS).reshape(8)
u_rbm2 = (x_pure2 - COORDS).reshape(8)

f1, _, _ = _eval(compute_cpe4i_cr_element_numba, COORDS, u_rbm1, mid, props, sdvs_hist.copy())
f2, _, _ = _eval(compute_cpe4i_cr_element_numba, COORDS, u_rbm2, mid, props, sdvs_hist.copy())
print("f_rbm1", f1.reshape(4,2))
print("f_rbm2", f2.reshape(4,2))
print("Q2 @ f1 ", (f1.reshape(4,2) @ Q2.T))
print("cov", float(np.linalg.norm(f2.reshape(4,2) - f1.reshape(4,2) @ Q2.T)/max(np.linalg.norm(f1),1e-30)))

# manual: extract for both motions
R1, ul1, p1, q1, g1, H1, G1 = _extract_corotational_variational_quad2d(COORDS, u_rbm1)
R2, ul2, p2, q2, g2, H2, G2 = _extract_corotational_variational_quad2d(COORDS, u_rbm2)
print("ul1", float(np.linalg.norm(ul1)), "ul2", float(np.linalg.norm(ul2)))
print("R1", R1, "R2", R2)
f_loc = np.zeros(8)
# residual local force with u_loc = 0: evaluate core
fl, _, _ = _eval(compute_cpe4i_element_numba, COORDS, np.zeros(8), mid, props, sdvs_hist.copy())
print("f_loc(rbm)", fl)
m1 = float(q1 @ fl); m2 = float(q2 @ fl)
print("m1", m1, "m2", m2)
print("G2^T f - (Q2 kron?) check: f_manual2 =", (G2.T @ fl), "vs f_kernel2", f2)
print("f_manual1 =", (G1.T @ fl), "vs f_kernel1", f1)
