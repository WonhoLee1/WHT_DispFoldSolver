"""P1-1 T4 (seam S3): what a contact enforcement request turns into.

Two stacked blocks of side `size`, frictionless, squeezed by DELTA = 1e-4 size with nu = 0: the
state is one-dimensional, so force and penetration have closed forms.  With the Abaqus
default penalty stiffness -- 10 times the stiffness E/h of the softer underlying element
(Analysis User's Guide, "Contact Constraint Enforcement Methods") -- the interface adds the
compliance h / (10 E_soft) to size/E_1 + size/E_2.
"""
from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pytest

from dispsolver.constraint3d.dual_mortar_clipping3d import DualMortarClippedContactConstraint3D
from dispsolver.constraint3d.finite_sliding_mortar3d import FiniteSlidingDualMortar3D
from dispsolver.contact.general_contact3d import GeneralContact3D
from dispsolver.io.abaqus_reader import _parse_source
from dispsolver.solver.step_executor import MultiStepExecutor

E_SOFT, E_STIFF, N = 1.0e5, 1.0e7, 2


def _block(name, z0, size, material):
    ids = np.arange(1, (N + 1) ** 3 + 1).reshape((N + 1,) * 3)  # [k, j, i]
    s = np.linspace(0.0, size, N + 1).tolist()
    lines = [f"*PART, NAME={name}", "*NODE"]
    lines += [f"{ids[k, j, i]}, {s[i]!r}, {s[j]!r}, {(z0 + s[k])!r}"
              for k in range(N + 1) for j in range(N + 1) for i in range(N + 1)]
    lines.append(f"*ELEMENT, TYPE=C3D8, ELSET=E_{name}")
    layer = {k: [] for k in range(N)}
    eid = 0
    for k in range(N):
        for j in range(N):
            for i in range(N):
                eid += 1
                layer[k].append(eid)
                q = [(0, 0), (0, 1), (1, 1), (1, 0)]
                lines.append(f"{eid}, " + ", ".join(str(ids[k + c, j + a, i + b]) for c in (0, 1) for a, b in q))
    for label, nodes in (("XSYM", ids[:, :, 0]), ("YSYM", ids[:, 0]), ("ZBOT", ids[0]), ("ZTOP", ids[-1])):
        lines.append(f"*NSET, NSET={label}")
        lines += [f"{n}," for n in nodes.ravel()]
    lines += [f"*SURFACE, NAME={name}_TOP, TYPE=ELEMENT"] + [f"{e}, S2" for e in layer[N - 1]]
    lines += [f"*SURFACE, NAME={name}_BOT, TYPE=ELEMENT"] + [f"{e}, S1" for e in layer[0]]
    return lines + [f"*SOLID SECTION, ELSET=E_{name}, MATERIAL={material}", "*END PART"]


def _model(tmp_path, *, size=1.0, overclosure=0.0, behavior=("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD",),
           pair="*CONTACT PAIR, INTERACTION=INT", step=(), delta=-1.0e-4, enforcement="DUAL_MORTAR",
           rigid=False):
    """The lower block is the soft one and carries the slave surface.  rigid=True drives the upper
    block by a reference node; "BOTH" also holds the lower one by the reference node of its base."""
    lower = _block("LOW", 0.0, size, "SOFT")
    if rigid == "BOTH":
        lower[-1:-1] = ["*NODE, NSET=RP", "1000, 0.0, 0.0, 0.0"]
    lines = ["*HEADING", "two blocks"] + lower
    upper = _block("UP", size * (1.0 - overclosure), size, "STIFF")
    if rigid:
        upper[-1:-1] = ["*NODE, NSET=RP", f"1000, 0.0, 0.0, {2.0 * size}"]
    lines += upper
    lines += ["*ASSEMBLY, NAME=A", "*INSTANCE, NAME=L1, PART=LOW", "*END INSTANCE",
              "*INSTANCE, NAME=U1, PART=UP", "*END INSTANCE",
              "*SURFACE, NAME=SLAVE, COMBINE=UNION", "L1.LOW_TOP",
              "*SURFACE, NAME=MASTER, COMBINE=UNION", "U1.UP_BOT", "*END ASSEMBLY",
              "*MATERIAL, NAME=SOFT", "*ELASTIC", f"{E_SOFT}, 0.0",
              "*MATERIAL, NAME=STIFF", "*ELASTIC", f"{E_STIFF}, 0.0",
              *(["*RIGID BODY, REF NODE=U1.RP, ELSET=U1.E_UP"] if rigid else []),
              *(["*RIGID BODY, REF NODE=L1.RP, PIN NSET=L1.ZBOT"] if rigid == "BOTH" else []),
              "*SURFACE INTERACTION, NAME=INT", *behavior, pair, "SLAVE, MASTER",
              "*BOUNDARY", *(["L1.RP, 1, 6"] if rigid == "BOTH" else
                             ["L1.XSYM, 1, 1", "L1.YSYM, 2, 2", "L1.ZBOT, 3, 3"]),
              *(["U1.RP, 1, 2", "U1.RP, 4, 6"] if rigid else ["U1.XSYM, 1, 1", "U1.YSYM, 2, 2"]),
              "*STEP, NAME=PRESS, NLGEOM=YES", "*STATIC", "0.25, 1.0, 1e-5, 0.25",
              "*BOUNDARY", f"U1.{'RP' if rigid else 'ZTOP'}, 3, 3, {delta * size!r}", *step, "*END STEP"]
    path = tmp_path / "blocks.inp"
    path.write_text("\n".join(lines) + "\n")
    _, model = _parse_source(str(path), dim=3, strict=True)
    for owner in [model.interactions, *(s.interactions for s in model.steps.values())]:
        for entry in owner.values():
            entity = getattr(entry, "entity", entry)
            if enforcement is not None and hasattr(entity, "constraint_enforcement"):
                entity.constraint_enforcement = enforcement
    return model


def _solve(model):
    executor = MultiStepExecutor(model, verbose=False, dim=3)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        for step in model.steps.values():
            assert executor.execute_step(step, from_parent_checkpoint=True)
    return executor


def _base_reaction(executor):
    solver = executor.solver
    _, f_int = solver.assemble_system(solver.u, dt=1.0)
    nsets = executor.sys.global_nsets  # a rigid base hands its force to the reference node
    base = {*nsets["L1.ZBOT"], *nsets.get("L1.RP", ())}
    return abs(sum(f_int[solver.dof_map.transl_dofs[i, 2]] for i in base))


def _force(strain, interface_stiffness_times_size):
    """Force / size^2 for a squeeze of `strain`, interface stiffness in units of 1/size."""
    return strain / (1.0 / E_SOFT + 1.0 / E_STIFF + 1.0 / interface_stiffness_times_size)


@pytest.mark.parametrize("pair", ["*CONTACT PAIR, INTERACTION=INT", "*CONTACT PAIR, INTERACTION=INT, SMALL SLIDING"])
@pytest.mark.parametrize("size", [1.0, 0.05])
def test_default_mortar_stiffness_is_ten_times_the_soft_element(tmp_path, size, pair):
    executor = _solve(_model(tmp_path, size=size, pair=pair))
    expected = _force(1.0e-4, 10.0 * E_SOFT * N) * size ** 2  # element height = size / N
    assert _base_reaction(executor) == pytest.approx(expected, rel=2e-3)


def test_linear_pressure_overclosure_slope_is_the_mortar_stiffness(tmp_path):
    k = 3.0e5
    executor = _solve(_model(tmp_path, behavior=("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR", f"{k}")))
    assert _base_reaction(executor) == pytest.approx(_force(1.0e-4, k), rel=2e-3)


@pytest.mark.parametrize("behavior, sliding, message", [
    (("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=EXPONENTIAL", "0.001, 10.0"), "", "pressure-overclosure"),
    (("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD", "*FRICTION", "0.3"), ", SMALL SLIDING", "friction"),
], ids=["exponential", "friction with small sliding"])
def test_mortar_refuses_interaction_properties_it_does_not_implement(tmp_path, behavior, sliding, message):
    with pytest.raises(NotImplementedError, match=message):
        _solve(_model(tmp_path, behavior=behavior, pair=f"*CONTACT PAIR, INTERACTION=INT{sliding}"))


def test_general_contact_class_refuses_augmented_lagrange():
    coords = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    with pytest.raises(NotImplementedError):
        GeneralContact3D(faces=[(1, 2, 3, 4)], coords=coords, nid_to_idx={i + 1: i for i in range(4)},
                         augmented_lagrange=True)


# --- surface-to-surface discretization and augmented Lagrange from the deck -------------------
S2S = "*CONTACT PAIR, INTERACTION=INT, TYPE=SURFACE TO SURFACE"
AL = ("*SURFACE BEHAVIOR, AUGMENTED LAGRANGE",)


@pytest.mark.parametrize("sliding", ["", ", SMALL SLIDING"], ids=["finite", "small"])
def test_surface_to_surface_penalty_pair(tmp_path, sliding):
    executor = _solve(_model(tmp_path, pair=S2S + sliding, enforcement=None))
    assert _base_reaction(executor) == pytest.approx(_force(1.0e-4, 10.0 * E_SOFT * N), rel=2e-3)


@pytest.mark.parametrize("sliding", ["", ", SMALL SLIDING"], ids=["finite", "small"])
def test_surface_to_surface_augmented_lagrange_removes_the_penalty_compliance(tmp_path, sliding):
    """Within the requested penetration tolerance the interface is rigid: F = strain / sum(1/E)."""
    tolerance = 1.0e-9
    executor = _solve(_model(tmp_path, pair=S2S + sliding, behavior=AL, enforcement=None, step=(
        f"*CONTACT CONTROLS, ABSOLUTE PENETRATION TOLERANCE={tolerance}",)))
    contact, = executor.solver.constraints
    assert isinstance(contact, DualMortarClippedContactConstraint3D if sliding else FiniteSlidingDualMortar3D)
    assert max(contact.penetration(executor.solver.u).values()) <= tolerance
    assert _base_reaction(executor) == pytest.approx(_force(1.0e-4, np.inf), rel=2e-4)


@pytest.mark.parametrize("pair", [S2S, S2S + ", SMALL SLIDING", "*CONTACT PAIR, INTERACTION=INT, SMALL SLIDING"],
                         ids=["finite s2s", "small s2s", "node to surface"])
@pytest.mark.parametrize("rigid", [True, "BOTH"])
def test_augmented_lagrange_contact_under_a_rigid_body(tmp_path, pair, rigid):
    """The multipliers must follow the current position of the eliminated *RIGID BODY slaves.  With two
    reference nodes the rotations of the first shift the DOF numbering of the nodes after it."""
    executor = _solve(_model(tmp_path, pair=pair, behavior=AL, enforcement=None, rigid=rigid, step=(
        "*CONTACT CONTROLS, ABSOLUTE PENETRATION TOLERANCE=1e-9",)))
    assert _base_reaction(executor) == pytest.approx(1.0e-4 * E_SOFT, rel=2e-4)


@pytest.mark.parametrize("cls", [DualMortarClippedContactConstraint3D, FiniteSlidingDualMortar3D])
def test_assembly_does_not_move_the_multipliers(cls):
    """The line search assembles trial states; only an accepted iterate may augment."""
    x = np.array([[0.0, 0, -0.01], [0, 1, -0.01], [1, 1, -0.01], [1, 0, -0.01],
                  [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    faces = {"slave_faces": [(0, 1, 2, 3)], "master_faces": [(4, 5, 6, 7)]}
    c = cls(**faces, nid_to_idx={i: i for i in range(8)}, coords=x, penalty_stiffness=1.0e3, augmented_lagrange=True,
            master_interior={(4, 5, 6, 7): np.array([0.5, 0.5, -1.0])})
    u = np.zeros(x.size)
    first = np.asarray(c.assemble(u)[0]).copy()
    np.testing.assert_array_equal(c.assemble(u)[0], first)
    assert c.augmentation_residual(u) == pytest.approx(0.01)
    c.update_augmented_multipliers(u)
    np.testing.assert_allclose(c.assemble(u)[0], 2.0 * first, rtol=1e-12)


# --- *CONTACT INTERFERENCE (Abaqus: h(t) - v(t) <= 0, v = allowed penetration) ---------------
OVERCLOSURE = 2.0e-4


def _interference(tmp_path, *keyword, **kw):
    kw.setdefault("enforcement", "DUAL_MORTAR")
    return _model(tmp_path, overclosure=OVERCLOSURE, delta=0.0, step=keyword, **kw)


def _soft_block_shortening(executor):
    """Mean vertical displacement of the slave surface at every accepted increment."""
    solver = executor.solver
    top = executor.sys.global_nsets["L1.ZTOP"]
    return np.array(solver.history_t), np.array([-np.mean([u[3 * i + 2] for i in top]) for u in solver.history_u])


@pytest.mark.parametrize("keyword", [
    ("*CONTACT INTERFERENCE, SHRINK", "SLAVE, MASTER"),
    ("*CONTACT INTERFERENCE", f"SLAVE, MASTER, {OVERCLOSURE}"),
], ids=["shrink", "value"])
@pytest.mark.parametrize("enforcement", ["DUAL_MORTAR", "PENALTY"])
def test_interference_is_resolved_linearly_over_the_step(tmp_path, keyword, enforcement):
    executor = _solve(_interference(tmp_path, *keyword, enforcement=enforcement))
    t, shortening = _soft_block_shortening(executor)
    assert len(t) > 3
    np.testing.assert_allclose(shortening, t / t[-1] * shortening[-1], atol=2e-3 * shortening[-1])
    if enforcement == "DUAL_MORTAR":  # the nodal penalty has no closed form at edges and corners
        assert _base_reaction(executor) == pytest.approx(_force(OVERCLOSURE, 10.0 * E_SOFT * N), rel=2e-3)


def test_interference_amplitude_scales_the_allowed_penetration(tmp_path):
    model = _interference(tmp_path, "*CONTACT INTERFERENCE, AMPLITUDE=HALF", f"SLAVE, MASTER, {OVERCLOSURE}")
    model.TabularAmplitude(name="HALF", data=((0.0, 1.0), (1.0, 0.5)))
    executor = _solve(model)
    assert _base_reaction(executor) == pytest.approx(_force(0.5 * OVERCLOSURE, 10.0 * E_SOFT * N), rel=2e-3)


@pytest.mark.parametrize("keyword, message", [
    (("*CONTACT INTERFERENCE, TYPE=ELEMENT", "SLAVE, 0.1"), "TYPE=ELEMENT is not supported"),
    (("*CONTACT INTERFERENCE", "SLAVE, MASTER, 0.1, 0., 0., 1."), "shift direction is not supported"),
    (("*CONTACT INTERFERENCE", "SLAVE, MASTER"), "reference allowable interference"),
    (("*END STEP", "*STEP, NAME=SECOND", "*STATIC", "0.25, 1.0", "*CONTACT INTERFERENCE, SHRINK", "SLAVE, MASTER"),
     "SHRINK can be used in the first step only"),
], ids=["element type", "shift direction", "no value", "shrink in step 2"])
def test_unsupported_interference_input_is_reported_as_an_error(tmp_path, keyword, message):
    """The reader's convention: the keyword is rejected with an "error" diagnostic, which warns."""
    with pytest.warns(UserWarning, match=f"CONTACT INTERFERENCE: .*{message}"):
        _interference(tmp_path, *keyword)


def test_interference_on_an_unknown_pair_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="CONTACT INTERFERENCE"):
        _solve(_interference(tmp_path, "*CONTACT INTERFERENCE, SHRINK", "SLAVE, NOWHERE"))


def _general_mortar(prop=None, **kw):
    """Two unit C3D8 cubes, z in [-1, 0] and [0, 1], tied into one GeneralContact mortar pair."""
    from dispsolver.mesh3d import Mesh3D
    from dispsolver.model.interaction import GeneralContact
    from dispsolver.model.material import Material

    mesh = Mesh3D()
    quad = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for k, z in enumerate((-1.0, 0.0, 0.0, 1.0)):
        for i, xy in enumerate(quad):
            mesh.add_node(4 * k + i + 1, *xy, z)
    mesh.add_element(1, list(range(1, 9)), "C3D8", pid=1)
    mesh.add_element(2, list(range(9, 17)), "C3D8", pid=1)
    material = Material(name="M", mat_type="ELASTIC")
    material.E, material.nu = E_SOFT, 0.0
    contact = GeneralContact(name="GC", contact_enforcement="DUAL_MORTAR", interaction_property=prop,
                             included_pairs=[([(5, 6, 7, 8)], [(9, 12, 11, 10)])], **kw)
    coords = np.array([[n.x, n.y, n.z] for n in mesh.nodes.values()])
    return contact.build_runtime_constraint(mesh, {n: i for i, n in enumerate(mesh.nodes)}, coords,
                                            materials={1: material})


def test_general_contact_mortar_uses_the_interaction_property():
    from dispsolver.model.interaction import ContactProperty

    assert _general_mortar().k_contact == pytest.approx(10.0 * E_SOFT)
    assert _general_mortar(penalty_stiffness=7.0).k_contact == 7.0
    soft = ContactProperty(name="S")
    soft.NormalBehavior(pressureOverclosure="LINEAR", table=((5.0,),))
    assert _general_mortar(soft).k_contact == pytest.approx(5.0)
    rough = ContactProperty(name="R")
    rough.TangentialBehavior(formulation="PENALTY", table=((0.3,),))
    with pytest.raises(NotImplementedError, match="friction with DUAL_MORTAR"):
        _general_mortar(rough)


@pytest.mark.parametrize("pair", [S2S, S2S + ", SMALL SLIDING", "*CONTACT PAIR, INTERACTION=INT, SMALL SLIDING"],
                         ids=["finite s2s", "small s2s", "node to surface"])
def test_step_checkpoint_restores_the_multipliers(tmp_path, pair):
    # a penetration tolerance the penalty solution cannot meet, so that the multipliers move at all:
    # within the default tolerance (1000x stiffness) no augmentation happens and they stay zero
    executor = _solve(_model(tmp_path, pair=pair, behavior=AL, enforcement=None, step=(
        "*CONTACT CONTROLS, ABSOLUTE PENETRATION TOLERANCE=1e-9",)))
    contact, = executor.solver.constraints
    multipliers = dict(contact._lam)
    assert max(multipliers.values()) > 1.0
    contact._lam = dict.fromkeys(contact._lam, 0.0)
    executor.restore_checkpoint("PRESS")
    assert contact._lam == multipliers


def test_surface_to_surface_on_an_analytical_rigid_surface_is_reported():
    """The pair is solved node-to-surface, so it also gets the node-to-surface penetration tolerance."""
    from dispsolver.mesh3d import Mesh3D
    from dispsolver.model.interaction import AnalyticalRigidSurface, ContactPair, ContactProperty

    mesh = Mesh3D()
    for k, z in enumerate((0.0, 1.0)):
        for i, xy in enumerate([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
            mesh.add_node(4 * k + i + 1, *xy, z)
    mesh.add_element(1, list(range(1, 9)), "C3D8", pid=1)
    coords = np.array([[n.x, n.y, n.z] for n in mesh.nodes.values()])

    def build(discretization):
        pair = ContactPair(name="P", main=AnalyticalRigidSurface(name="F", point=[0, 0, 0], normal=[0, 0, 1]),
                           secondary=[1, 2, 3, 4], interactionProperty=ContactProperty(name="I"),
                           constraint_enforcement="AUGMENTED_LAGRANGE", discretization=discretization)
        return pair.build_runtime_constraint(mesh, {n: i for i, n in enumerate(mesh.nodes)}, coords)

    with pytest.warns(UserWarning, match="analytical rigid surface"):
        reported = build("SURFACE_TO_SURFACE")
    assert reported.augmentation_tolerance == build("NODE_TO_SURFACE").augmentation_tolerance


def test_field_output_does_not_depend_on_where_the_reference_nodes_are_numbered(tmp_path):
    """The rotations of L1.RP precede the nodes of the upper block in the global DOF numbering."""
    from dispsolver.output.recovery3d import recover_3d_fields

    executor = _solve(_model(tmp_path, pair=S2S, behavior=AL, enforcement=None, rigid="BOTH"))
    solver, nsets = executor.solver, executor.sys.global_nsets
    fields = recover_3d_fields(solver, ["U", "RF", "S"])
    u, rf, s = fields["U"].data, fields["RF"].data, np.asarray(fields["S"].data)
    assert len(u) == len(fields["U"].labels)
    np.testing.assert_allclose(u[nsets["U1.ZTOP"], 2], -1.0e-4, rtol=1e-9)
    force = 1.0e-4 * E_SOFT
    assert rf[nsets["U1.RP"], 2].sum() == pytest.approx(-force, rel=2e-3)
    assert rf[nsets["L1.RP"], 2].sum() == pytest.approx(force, rel=2e-3)
    assert np.abs(s).max() == pytest.approx(force, rel=2e-3)  # uniform uniaxial stress, unit area
