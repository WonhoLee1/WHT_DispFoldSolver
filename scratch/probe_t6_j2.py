import math
import numpy as np
from dispsolver.material.resolve import resolve_material
from dispsolver.element2d.cr_wrapper_2d import compute_cpe4i_cr_element_numba, compute_cpe4r_cr_element_numba
from tests.test_p2_1_variational_cr import COORDS, _eval

th = math.radians(40.0)
R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
u_def = np.zeros((4, 2)); u_def[:, 0] = 1.0 * COORDS[:, 1]
x = (COORDS + u_def) @ R.T + np.array([1.2, -0.7])
u = (x - COORDS).reshape(8)
mid, props = resolve_material({"type": "J2_PLASTICITY", "E": 4000.0, "nu": 0.3, "yield_stress": 80.0, "H": 400.0}, dim=2)
props = np.asarray(props, dtype=np.float64)
if props.size < 24:
    props = np.pad(props, (0, 24 - props.size))
print("props[:6]", props[:6])
for label, fn in (("CPE4I_CR", compute_cpe4i_cr_element_numba), ("CPE4R_CR", compute_cpe4r_cr_element_numba)):
    sdvs = np.zeros((4, 24))
    fe, Ke, err = _eval(fn, COORDS, u, mid, props, sdvs)
    print(label, "err", err, "sdvnorm", float(np.linalg.norm(sdvs)), "sdv[0,:7]", sdvs[0, :7], "|fe|", float(np.linalg.norm(fe)))
