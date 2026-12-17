import sys, numpy as np
sys.path.insert(0, 'tests')
from test_c3d10m_patent import _tet_mesh, J2_HARD, RANDOM_H
from dispsolver.solver3d.dynamic3d import DynamicSolver3D

mesh = _tet_mesh("C3D10M")
solver = DynamicSolver3D(mesh, nlgeom=False, materials={1: J2_HARD})
nid_to_idx = mesh.node_id_to_index()
for nid, node in mesh.nodes.items():
    idx = nid_to_idx[nid]
    up = RANDOM_H @ np.array([node.x, node.y, node.z])
    for d in range(3):
        solver.set_dirichlet_bc(3 * idx + d, float(up[d]))
sdvs0 = solver.elem_sdvs.copy()
conv, _ = solver.solve_step(dt=1.0, tol=1e-11, max_iters=30)
print('conv', conv)
solver.elem_sdvs[:] = sdvs0
u = solver.u.copy()
K, f0 = solver.assemble_system(u, dt=1.0, update_state=False)
v = u / np.linalg.norm(u)
kv = np.asarray(K @ v).ravel()
print('|u|', np.linalg.norm(u), '|f0|', np.linalg.norm(f0), '|kv|', np.linalg.norm(kv))
for rel in [1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10]:
    eps = rel * np.linalg.norm(u)
    _Kp, fp = solver.assemble_system(u + eps * v, dt=1.0, update_state=False)
    fd = (np.asarray(fp).ravel() - np.asarray(f0).ravel()) / eps
    relerr = np.linalg.norm(kv - fd) / np.linalg.norm(fd)
    # central
    _Km, fm = solver.assemble_system(u - eps * v, dt=1.0, update_state=False)
    fdc = (np.asarray(fp).ravel() - np.asarray(fm).ravel()) / (2 * eps)
    relerrc = np.linalg.norm(kv - fdc) / np.linalg.norm(fdc)
    print(f'rel={rel:.0e} fwd={relerr:.3e} cen={relerrc:.3e}')
