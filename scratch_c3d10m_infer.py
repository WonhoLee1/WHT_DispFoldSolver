import sys
sys.path.insert(0, r'D:/PythonCodeStudy/WHT_DispFoldSolver/.omc/handoffs/a2_a7_repro/c3d10m_abaqus')
import numpy as np
from cmpk5 import *

p = perm(3); ix = (p[:, None]*3 + np.arange(3)).ravel()
Ka = rd("ec3aske1def", "STIF")[np.ix_(ix, ix)]
C3 = cells(X3, .006803281, .162131146, -1/15, .4)
K0 = element(X3, E, nu, rho, .006803281, .162131146, -1/15, .4, 0.)[0]
R = Ka - K0
D = Dmat(E, nu, 3)
g = 1/np.sqrt(3)

Wblocks = []
for k, (P, Xc) in enumerate(C3):
    Gm, V, _ = sub(Xc)
    gm = H3[3] - (H3[3] @ Xc) @ Gm.T
    Pk = np.kron(P, np.eye(3))
    Wg = np.kron(gm[None, :], np.eye(3)) @ Pk  # (3,33)
    Wblocks.append(Wg)
    w = gm @ P
    print("cell", k, "gm", np.round(gm, 5))
    print("  w (11):", np.round(w, 6), "norm2", w @ w)
    print("  Wg norm2", (Wg @ Wg.T)[0, 0])
W = np.vstack(Wblocks)
print("W W^T diagonal", np.round(np.diag(W @ W.T), 6))
print("off max", abs(W @ W.T - np.diag(np.diag(W @ W.T))).max())
Wi = np.linalg.pinv(W)
Sq = Wi.T @ R @ Wi
print("Sq/(G*64)? blocks:")
for a in range(4):
    print(a, np.round(Sq[3*a:3*a+3, 3*a:3*a+3] / (G*64), 8))
print("Sq/G diag scale", np.round(Sq.diagonal() / G, 6))
print("eig R", np.round(np.linalg.eigvalsh(R)[-16:], 3))

# For each cell: what actual nodal displacement does q=e_x give?
for k, (P, Xc) in enumerate(C3):
    e = np.zeros(12); e[3*k] = 1.0
    U = Wi @ e  # element nodal displacement
    # cell-local nodal displacement
    Uc = np.kron(P, np.eye(3)) @ U  # (24,)
    Ucm = Uc.reshape(8, 3)
    Gm, V, _ = sub(Xc)
    gm = H3[3] - (H3[3] @ Xc) @ Gm.T
    print("cell", k, "q=e_x -> cell nodal pattern / gm:", np.round(Ucm[:, 0], 5))
    print("   yz max", abs(Ucm[:, 1:]).max(), " gm", np.round(gm, 4))
    # compute actual strain energy under D for this displacement field at 8 GPs
    Kfull = np.zeros((24, 24))
    sg = np.array([(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)], float)
    for q in itertools.product((-g, g), repeat=3):
        q = np.array(q)
        dN = np.array([sg[:, i]*np.prod(np.delete(1 + sg*q, i, axis=1), axis=1) for i in range(3)]) / 8
        J = dN @ Xc; detJ = np.linalg.det(J)
        dN_dX = np.linalg.inv(J) @ dN
        B = Bm(dN_dX.T)
        Kfull += B.T @ D @ B * detJ
    print("   full-Gauss energy /G for q=e_x:", (Uc @ Kfull @ Uc)/G)
