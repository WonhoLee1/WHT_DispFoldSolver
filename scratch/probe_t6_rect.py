import numpy as np
from dispsolver.element2d.cr_wrapper_2d import compute_cpe4i_cr_element_numba

props = np.zeros(24); props[0] = 4000.0; props[1] = 0.30
for name, coords in (("rect AR4", np.array([[0.0,0.0],[2.0,0.0],[2.0,0.5],[0.0,0.5]])),
                     ("rect AR1", np.array([[0.0,0.0],[1.0,0.0],[1.0,1.0],[0.0,1.0]])),
                     ("distorted", np.array([[0.0,0.0],[0.52,0.03],[0.49,0.085],[-0.02,0.06]]))):
    th = np.deg2rad(40.0)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    u_def = np.array([[0.0,0.0],[0.03,0.016],[0.044,0.024],[-0.008,0.010]])
    x = (coords + u_def) @ R.T + np.array([1.2,-0.7])
    u = (x - coords).reshape(8)
    fe, Ke, err = compute_cpe4i_cr_element_numba(np.ascontiguousarray(coords), np.ascontiguousarray(u), 0, props, np.zeros((4,8)), 1.0, None)
    Kfd = np.zeros((8,8)); h = 1e-7
    for j in range(8):
        up = u.copy(); um = u.copy(); up[j] += h; um[j] -= h
        fp,_,_ = compute_cpe4i_cr_element_numba(np.ascontiguousarray(coords), np.ascontiguousarray(up), 0, props, np.zeros((4,8)), 1.0, None)
        fm,_,_ = compute_cpe4i_cr_element_numba(np.ascontiguousarray(coords), np.ascontiguousarray(um), 0, props, np.zeros((4,8)), 1.0, None)
        Kfd[:, j] = (fp - fm) / (2*h)
    print(f"{name}: err={err} FD={float(np.linalg.norm(Ke-Kfd)/max(np.linalg.norm(Kfd),1e-30)):.3e}")
