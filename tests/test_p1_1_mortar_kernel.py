"""P1-1 T2 (seam S2): the single surface-to-surface mortar geometry kernel.

Expected values are exact properties of the mortar integrals on surfaces whose
answer is known in closed form (areas, consistent nodal loads, linear fields),
never output of another implementation.  Reference: Puso & Laursen (2004);
Popp et al. (2010) for the dual basis and the weighted gap.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import diags

from dispsolver.contact.mortar_kernel3d import mortar_coupling

TOL = 1e-12


def _grid(nx, ny, z, *, lx=1.0, ly=1.0, x0=0.0, up=True, triangles=False, distort=0.0):
    xs, ys = np.linspace(0, lx, nx + 1), np.linspace(0, ly, ny + 1)
    nodes = np.array([[x0 + x, y, z] for y in ys for x in xs])
    if distort:
        rng = np.random.default_rng(7)
        inner = [(j * (nx + 1) + i) for j in range(1, ny) for i in range(1, nx)]
        nodes[inner, :2] += distort * rng.uniform(-1, 1, (len(inner), 2))
    faces = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            quad = (a, a + 1, a + nx + 2, a + nx + 1)
            faces += [(quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])] if triangles else [quad]
    if not up:
        faces = [f[::-1] for f in faces]
    return nodes, faces


def _pair(slave, master):
    """Stack two grids into one coordinate array."""
    (xs, fs), (xm, fm) = slave, master
    return np.vstack([xs, xm]), fs, [tuple(n + len(xs) for n in f) for f in fm]


def _coupling(x, fs, fm, **kw):
    return mortar_coupling(fs, fm, x, search_distance=kw.pop("search_distance", 0.5), **kw)


def _rotation(axis, angle):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


MESHES = {
    "quads": dict(),
    "distorted quads": dict(distort=0.06),
    "triangles": dict(triangles=True),
}


@pytest.mark.parametrize("kind", MESHES)
@pytest.mark.parametrize("basis", ["DUAL", "STANDARD"])
def test_nonmatching_coincident_surfaces_reproduce_linear_fields(kind, basis):
    """D x_s = M x_m for every nodal position: the geometric half of the patch test."""
    opt = MESHES[kind]
    x, fs, fm = _pair(_grid(3, 3, 0.0, up=False, **opt), _grid(4, 5, 0.0, **opt))
    c = _coupling(x, fs, fm, basis=basis)
    assert c.area == pytest.approx(1.0, abs=TOL)
    np.testing.assert_allclose(c.M.sum(axis=1).A1, c.D.sum(axis=1).A1, atol=TOL)
    np.testing.assert_allclose(c.D @ x[c.slave_nodes], c.M @ x[c.master_nodes], atol=TOL)
    if basis == "DUAL":
        assert abs(c.D - diags(c.D.diagonal())).max() < TOL


@pytest.mark.parametrize("basis", ["DUAL", "STANDARD"])
def test_constant_pressure_gives_the_consistent_nodal_loads_on_both_sides(basis):
    """Puso-Laursen patch, force side: p = 1 must load each side with integral N dA, i.e.
    h_x h_y times 1/4, 1/2, 1 on corner, edge, interior nodes of a uniform grid."""
    ns, nm = (3, 3), (4, 5)
    x, fs, fm = _pair(_grid(*ns, 0.0, up=False), _grid(*nm, 0.0))
    c = _coupling(x, fs, fm, basis=basis)

    def loads(nx, ny):
        wx, wy = np.full(nx + 1, 1.0 / nx), np.full(ny + 1, 1.0 / ny)
        wx[[0, -1]] /= 2
        wy[[0, -1]] /= 2
        return np.outer(wy, wx).ravel()

    ones = np.ones(len(c.slave_nodes))
    np.testing.assert_allclose(c.D.T @ ones, loads(*ns), atol=TOL)
    np.testing.assert_allclose(c.M.T @ ones, loads(*nm), atol=TOL)


@pytest.mark.parametrize("gap", [0.1, 0.0, -0.1])
def test_weighted_gap_of_parallel_planes(gap):
    """Slave above the master by `gap`: positive when open, negative when penetrating."""
    x, fs, fm = _pair(_grid(3, 2, gap, up=False), _grid(4, 5, 0.0))
    c = _coupling(x, fs, fm)
    np.testing.assert_allclose(c.gap, gap * c.weight, atol=TOL)
    assert np.all(c.weight > 0)
    np.testing.assert_allclose(c.normals, np.tile([0, 0, -1.0], (len(c.normals), 1)), atol=TOL)


def test_partial_overlap_integrates_only_the_overlap():
    x, fs, fm = _pair(_grid(3, 3, 0.0, up=False), _grid(2, 4, 0.0, x0=0.7))
    c = _coupling(x, fs, fm)
    assert c.area == pytest.approx(0.3, abs=TOL)
    np.testing.assert_allclose(c.M.sum(axis=1).A1, c.weight, atol=TOL)
    assert c.weight.sum() == pytest.approx(0.3, abs=TOL)


@pytest.mark.parametrize("width", [1e-2, 1e-4, 1e-7, 1e-10])
def test_sliver_overlap_keeps_the_force_balance(width):
    """A very narrow overlap makes the facet mass matrix singular for the dual basis."""
    x, fs, fm = _pair(_grid(2, 2, 0.0, up=False), _grid(2, 2, 0.0, x0=1.0 - width))
    c = _coupling(x, fs, fm)
    assert c.area == pytest.approx(width, rel=1e-6)
    np.testing.assert_allclose(c.M.sum(axis=1).A1, c.weight, atol=1e-8 * width)
    assert np.abs(c.M).max() <= 10 * c.area


@pytest.mark.parametrize("axis, angle", [((0, 0, 1), np.pi / 2), ((1, 0, 0), np.pi / 2),
                                         ((1, 2, -0.5), 1.1)])
def test_rigid_rotation_leaves_gap_and_couplings_unchanged(axis, angle):
    xs, fs = _grid(3, 3, 0.02, up=False, distort=0.05)
    xs[:, 2] += 0.03 * np.sin(3 * xs[:, 0]) * np.cos(2 * xs[:, 1])  # warped facets
    x, fs, fm = _pair((xs, fs), _grid(4, 5, 0.0))
    R = _rotation(axis, angle)
    a = _coupling(x, fs, fm)
    b = _coupling(x @ R.T + [3.0, -2.0, 5.0], fs, fm)
    np.testing.assert_allclose(b.gap, a.gap, atol=TOL)
    np.testing.assert_allclose(b.M.toarray(), a.M.toarray(), atol=TOL)
    np.testing.assert_allclose(b.normals, a.normals @ R.T, atol=TOL)


@pytest.mark.parametrize("scale", [1e-4, 1e4])
def test_units_do_not_matter(scale):
    """Same model in other length units: no absolute tolerance may decide anything."""
    x, fs, fm = _pair(_grid(3, 3, 0.1, up=False, distort=0.06), _grid(4, 5, 0.0))
    a = _coupling(x, fs, fm)
    b = _coupling(scale * x, fs, fm, search_distance=0.5 * scale)
    np.testing.assert_allclose(b.M.toarray() / scale**2, a.M.toarray(), atol=TOL)
    np.testing.assert_allclose(b.gap / scale**3, a.gap, atol=TOL)


def test_surfaces_facing_the_same_way_or_out_of_reach_do_not_couple():
    lower = _grid(2, 2, 0.0)
    assert _coupling(*_pair(_grid(2, 2, 0.1, up=True), lower)).area == 0.0
    assert _coupling(*_pair(_grid(2, 2, 0.6, up=False), lower)).area == 0.0


def test_reach_is_measured_along_the_normal_not_by_bounding_boxes():
    """Inclined 45 degrees, the boxes of two parallel surfaces 0.6 apart overlap."""
    x, fs, fm = _pair(_grid(1, 1, 0.6, up=False), _grid(1, 1, 0.0))
    x = x @ _rotation((1, 0, 0), np.pi / 4).T
    assert _coupling(x, fs, fm, search_distance=0.5).area == 0.0
    assert _coupling(x, fs, fm, search_distance=0.7).area == pytest.approx(1.0, abs=TOL)


def test_facet_mass_is_integrated_exactly():
    """int N_a N_b over a unit square = (1/36) [4 2 1 2; ...]: a degree-4 integrand."""
    x, fs, fm = _pair(_grid(1, 1, 0.0, up=False), _grid(1, 1, 0.0))
    c = _coupling(x, fs, fm, basis="STANDARD")
    exact = np.array([[4, 2, 2, 1], [2, 4, 1, 2], [2, 1, 4, 2], [1, 2, 2, 4]]) / 36  # grid order
    np.testing.assert_allclose(c.D.toarray(), exact, atol=TOL)
    np.testing.assert_allclose(c.M.toarray(), exact, atol=TOL)


def test_broadphase_finds_every_overlapping_pair_on_a_large_surface():
    """60 x 60 against 50 x 50 facets, 500k candidates; a truncated pair buffer would lose area."""
    x, fs, fm = _pair(_grid(60, 60, 0.0, up=False), _grid(50, 50, 0.0))
    assert _coupling(x, fs, fm, search_distance=0.1).area == pytest.approx(1.0, abs=1e-11)
