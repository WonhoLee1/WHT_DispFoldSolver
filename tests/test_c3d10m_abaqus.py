"""C3D10M against Abaqus 2024 LE element matrices (*MATRIX GENERATE, STIFFNESS).

Reference data: tests/data/c3d10m_abaqus/<deck>.inp + <deck>_STIF1.mtx (33x33, the
body-centre node is matrix node 1; nodes then follow in increasing label order).
Oracles: Abaqus matrix (independent program), finite differences of the force,
Schur complement of the Abaqus matrix (independent condensation).
"""
from __future__ import annotations

import os
import re

import numpy as np
import pytest

from dispsolver.element3d.c3d10m_numba import (
    c3d10m_reference_matrix_33,
    compute_c3d10m_element_numba,
)
from dispsolver.material3d.numba_materials import MAT_LINEAR_ELASTIC

DATA = os.path.join(os.path.dirname(__file__), "data", "c3d10m_abaqus")
DECKS = ["a1", "a2", "a3", "a5", "a7", "rnd35", "rndc", "rg30", "shr0", "shr3",
         "t0n30", "t0n45", "rtn0", "rtn30", "box3", "cube3", "ec3aske1def"]


def _read_deck(name):
    lines = open(os.path.join(DATA, name + ".inp")).read().splitlines()
    nodes, conn, mat = {}, None, None
    mode = None
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("*"):
            mode = s.split(",")[0].upper()
            continue
        if mode == "*NODE":
            p = [float(v) for v in s.split(",")]
            nodes[int(p[0])] = np.array(p[1:4])
        elif mode == "*ELEMENT":
            conn = [int(v) for v in s.split(",")[1:] if v.strip()]
        elif mode == "*ELASTIC" and mat is None:
            e, nu = [float(v) for v in s.rstrip(",").split(",")[:2]]
            mat = (e, nu)
    coords = np.array([nodes[n] for n in conn])
    return coords, conn, mat


def _read_matrix(name):
    K = np.zeros((33, 33))
    for ln in open(os.path.join(DATA, name + "_STIF1.mtx")):
        t = ln.split()
        if len(t) == 3 and not ln.startswith("*"):
            K[int(t[0]) - 1, int(t[1]) - 1] = float(t[2])
    return K


def _abaqus_in_my_order(name):
    """33x33 Abaqus matrix with rows ordered: element nodes 1..10 (connectivity
    order), then the body centre."""
    coords, conn, mat = _read_deck(name)
    K = _read_matrix(name)
    srt = sorted(conn)
    node_pos = [1 + srt.index(n) for n in conn] + [0]
    ix = (np.array(node_pos)[:, None] * 3 + np.arange(3)).ravel()
    return coords, mat, K[np.ix_(ix, ix)]


def _props(mat):
    return np.array([mat[0], mat[1]], dtype=np.float64)


@pytest.mark.parametrize("name", DECKS)
def test_small_strain_matrix_equals_abaqus(name):
    coords, mat, Ka = _abaqus_in_my_order(name)
    K33, err = c3d10m_reference_matrix_33(coords, MAT_LINEAR_ELASTIC, _props(mat))
    assert err == 0
    rel = np.abs(K33 - Ka).max() / np.abs(Ka).max()
    assert rel < 1e-6, f"{name}: 33x33 relative error {rel:.3e}"


@pytest.mark.parametrize("name", ["a1", "a2", "rnd35", "t0n45", "ec3aske1def"])
def test_condensed_30x30_equals_schur_complement_of_abaqus(name):
    coords, mat, Ka = _abaqus_in_my_order(name)
    sdvs = np.zeros((5, 3))
    K30, f30, err = compute_c3d10m_element_numba(
        coords, np.zeros(30), MAT_LINEAR_ELASTIC, _props(mat), sdvs, 1.0)
    assert err == 0
    Kff, Kfc, Kcf, Kcc = Ka[:30, :30], Ka[:30, 30:], Ka[30:, :30], Ka[30:, 30:]
    Ks = Kff - Kfc @ np.linalg.solve(Kcc, Kcf)
    assert np.abs(K30 - Ks).max() / np.abs(Ks).max() < 1e-6
    assert np.abs(f30).max() < 1e-9 * np.abs(Ks).max()


def test_rigid_translation_and_zero_modes_of_one_element():
    coords, mat, _Ka = _abaqus_in_my_order("a1")
    sdvs = np.zeros((5, 3))
    K30, _f, err = compute_c3d10m_element_numba(
        coords, np.zeros(30), MAT_LINEAR_ELASTIC, _props(mat), sdvs, 1.0)
    assert err == 0
    w = np.linalg.eigvalsh(0.5 * (K30 + K30.T))
    assert np.all(np.abs(w[:6]) < 1e-9 * w.max()), w[:8]
    assert w[6] > 1e-4 * w.max(), w[:8]
    # rigid translation produces no force
    t = np.tile([0.3, -0.2, 0.1], 10)
    _K, f, err = compute_c3d10m_element_numba(
        coords, t, MAT_LINEAR_ELASTIC, _props(mat), np.zeros((5, 3)), 1.0)
    assert err == 0 and np.abs(f).max() < 1e-9 * np.abs(K30).max()
    # small rigid rotation: first-order zero force (small-strain kernel)
    th = 1e-6
    R = np.array([[1, -th, 0], [th, 1, 0], [0, 0, 1.0]]) - np.eye(3)
    u = (coords @ R.T).ravel()
    _K, f, err = compute_c3d10m_element_numba(
        coords, u, MAT_LINEAR_ELASTIC, _props(mat), np.zeros((5, 3)), 1.0)
    assert err == 0 and np.abs(f).max() < 1e-9 * np.abs(K30).max()


def test_force_tangent_finite_difference_after_condensation():
    coords, mat, _Ka = _abaqus_in_my_order("a2")
    rng = np.random.default_rng(3)
    u0 = 1e-3 * rng.standard_normal(30)
    sd = np.zeros((5, 3))
    K, f0, err = compute_c3d10m_element_numba(
        coords, u0, MAT_LINEAR_ELASTIC, _props(mat), sd.copy(), 1.0)
    assert err == 0
    v = rng.standard_normal(30)
    v /= np.linalg.norm(v)
    h = 1e-6
    _, fp, _ = compute_c3d10m_element_numba(coords, u0 + h * v, MAT_LINEAR_ELASTIC, _props(mat), sd.copy(), 1.0)
    _, fm, _ = compute_c3d10m_element_numba(coords, u0 - h * v, MAT_LINEAR_ELASTIC, _props(mat), sd.copy(), 1.0)
    fd = (fp - fm) / (2 * h)
    assert np.linalg.norm(K @ v - fd) / np.linalg.norm(fd) < 1e-6
