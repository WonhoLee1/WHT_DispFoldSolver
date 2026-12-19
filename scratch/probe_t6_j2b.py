import math
import numpy as np
from dispsolver.material.resolve import resolve_material
from dispsolver.element2d.cpe4i_numba import compute_cpe4i_element_numba
from tests.test_p2_1_variational_cr import COORDS, U_ELEM, _eval

mid, props = resolve_material({"type": "J2_PLASTICITY", "E": 4000.0, "nu": 0.3, "yield_stress": 80.0, "H": 400.0}, dim=2)
props = np.asarray(props, dtype=np.float64)
if props.size < 24:
    props = np.pad(props, (0, 24 - props.size))
for w in (7, 8, 13, 24):
    sdvs = np.zeros((4, w))
    fe, Ke, err = _eval(compute_cpe4i_element_numba, COORDS, U_ELEM, mid, props, sdvs)
    print("w", w, "err", err, "sdvnorm", float(np.linalg.norm(sdvs)), "|fe|", float(np.linalg.norm(fe)), "sdv[0,:7]", sdvs[0, :7])
