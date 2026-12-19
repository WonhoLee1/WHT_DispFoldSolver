import numpy as np
from tests.test_p2_1_variational_cr import (
    COORDS, U_ELEM, X_ROT, R40, ELEMENTS_ELASTIC, _elastic_props, _plastic_props, _eval, _fd_jacobian,
)

for label, fn in ELEMENTS_ELASTIC:
    props = _elastic_props(4000.0, 0.30)
    sdvs = np.zeros((4, 8), dtype=np.float64)
    fe, Ke, err = _eval(fn, COORDS, U_ELEM, 0, props, sdvs)
    Kfd = _fd_jacobian(fn, COORDS, U_ELEM, 0, props, sdvs)
    fd = float(np.linalg.norm(Ke - Kfd) / max(np.linalg.norm(Kfd), 1e-30))
    asym = float(np.linalg.norm(Ke - Ke.T) / max(np.linalg.norm(Ke), 1e-30))
    f_xy = fe.reshape(4, 2)
    fs = max(float(np.linalg.norm(fe)), 1e-30)
    fsum = float(np.linalg.norm(f_xy.sum(axis=0))) / fs
    msum = abs(float(np.sum(X_ROT[:, 0] * f_xy[:, 1] - X_ROT[:, 1] * f_xy[:, 0]))) / max(fs * float(np.linalg.norm(X_ROT)), 1e-30)
    x2 = X_ROT @ R40.T + np.array([-0.4, 0.9])
    fe2, _, _ = _eval(fn, COORDS, (x2 - COORDS).reshape(8), 0, props, sdvs)
    cov = float(np.linalg.norm(fe2.reshape(4, 2) - f_xy @ R40.T) / fs)
    xp = COORDS @ R40.T + np.array([2.5, -1.3])
    fr, _, _ = _eval(fn, COORDS, (xp - COORDS).reshape(8), 0, props, sdvs)
    rbm = float(np.linalg.norm(fr)) / fs
    print(f"{label:12s} err={err} fd={fd:.3e} asym={asym:.3e} fsum={fsum:.3e} msum={msum:.3e} cov={cov:.3e} rbm={rbm:.3e} |f|={fs:.3e}")

print("--- J2 probe ---")
mat_id, props = _plastic_props(4000.0, 0.30, sy=80.0, H=400.0)
print("mat_id", mat_id, "props[:8]", props[:8])
from dispsolver.element2d.cpe4i_numba import compute_cpe4i_element_numba
sdvs = np.zeros((4, 8), dtype=np.float64)
fe, Ke, err = _eval(compute_cpe4i_element_numba, COORDS, U_ELEM, mat_id, props, sdvs)
print("core err", err, "|fe|", float(np.linalg.norm(fe)), "sdvs norm", float(np.linalg.norm(sdvs)))
print(sdvs)
