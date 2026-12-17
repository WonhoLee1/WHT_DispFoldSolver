import math
import numpy as np
from dispsolver.element2d.cr_wrapper_2d import (
    compute_cpe4r_cr_element_numba, compute_cpe4i_cr_element_numba,
)
from tests.test_p2_1_variational_cr import COORDS, _elastic_props, _eval, _fd_jacobian

for label, fn in (("CPE4R_CR", compute_cpe4r_cr_element_numba), ("CPE4I_CR", compute_cpe4i_cr_element_numba)):
    for theta_deg, gamma in ((40.0, 0.0), (80.0, 0.5), (10.0, 1.0)):
        th = math.radians(theta_deg)
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        # simple shear deformation then rotation
        u_def = np.zeros((4, 2))
        u_def[:, 0] = gamma * COORDS[:, 1]
        x = (COORDS + u_def) @ R.T + np.array([0.7, -0.2])
        u = (x - COORDS).reshape(8)
        props = _elastic_props(4000.0, 0.30)
        sdvs = np.zeros((4, 8))
        fe, Ke, err = _eval(fn, COORDS, u, 0, props, sdvs)
        Kfd = _fd_jacobian(fn, COORDS, u, 0, props, sdvs)
        fd = float(np.linalg.norm(Ke - Kfd) / max(np.linalg.norm(Kfd), 1e-30))
        f_xy = fe.reshape(4, 2)
        fs = max(float(np.linalg.norm(fe)), 1e-30)
        msum = abs(float(np.sum(x[:, 0] * f_xy[:, 1] - x[:, 1] * f_xy[:, 0]))) / (fs * float(np.linalg.norm(x)))
        print(f"{label} theta={theta_deg:g} gamma={gamma:g}: err={err} fd={fd:.3e} msum={msum:.3e}")
