"""compute_strain_energy uses ELEMENT forces in each element's co-rotated frame.

Before: the assembled f_int was multiplied per element (shared nodes counted once per
element: 0.150 instead of 0.100 here) and u . f was used under large rotation.
Exact value: two unit elements stretched by eps = 0.01, E = 1000, nu = 0:
W = 1/2 E eps^2 V = 1/2 * 1000 * 1e-4 * 2 = 0.1.
"""
import numpy as np
import pytest

from dispsolver.mesh2d.mesh2d import Mesh2D
from dispsolver.mesh3d import Mesh3D
from dispsolver.solver2d.dynamic2d import DynamicSolver2D
from dispsolver.solver3d.dynamic3d import DynamicSolver3D


def _rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _solver(dim):
    """Two unit elements side by side in y."""
    mesh = Mesh3D() if dim == 3 else Mesh2D()
    ids, nid = {}, 0
    for i in range(2):
        for j in range(3):
            for k in range(2 if dim == 3 else 1):
                nid += 1
                mesh.add_node(nid, *((float(i), float(j), float(k)) if dim == 3 else (float(i), float(j))))
                ids[(i, j, k)] = nid
    for j in range(2):
        c = [ids[(0, j, 0)], ids[(1, j, 0)], ids[(1, j + 1, 0)], ids[(0, j + 1, 0)]]
        if dim == 3:
            c += [ids[(0, j, 1)], ids[(1, j, 1)], ids[(1, j + 1, 1)], ids[(0, j + 1, 1)]]
        mesh.add_element(j + 1, c, "C3D8" if dim == 3 else "CPE4", pid=0)
    cls = DynamicSolver3D if dim == 3 else DynamicSolver2D
    return cls(mesh, materials={0: {"E": 1000.0, "nu": 0.0}})


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("theta", [0.0, 1.0])
def test_stretch_with_rigid_rotation(dim, theta):
    s = _solver(dim)
    X = np.asarray(s.mesh.nodes_array(), dtype=np.float64)[:, :dim]
    x = (X * ([1.01] + [1.0] * (dim - 1))) @ _rot_z(theta)[:dim, :dim].T
    s.u[:] = (x - X).ravel()
    s.assemble_system(s.u)
    assert s.compute_strain_energy() == pytest.approx(0.1, rel=1e-8)


def test_no_assembly_gives_zero():
    assert _solver(3).compute_strain_energy() == 0.0
