"""3D linear-elastic FEM of the torque wrench (open-source: scikit-fem, 27-node hex elements).
Geometry: handle (length L from drive axis, width h in y, thickness b in z), 3/8 in square
drive 0.5 in tall on top, clamped on its upper 0.4 in.  Load P = T/L in +y on the end face.
"""
import sys
import numpy as np
from scipy.sparse.linalg import splu
from skfem import (MeshHex, ElementHex1, ElementHex2, ElementVector, Basis, FacetBasis,
                   LinearForm, BilinearForm, asm, condense, solve)
from skfem.models.elasticity import linear_elasticity, lame_parameters
from skfem.helpers import sym_grad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = 0.375  # drive square (in)


def run(name, L, h, b, E, nu, T=600.0, head_w=None, blend=1.0, tag="out"):
    head_w = head_w or h
    back = 0.375 if head_w > h else 0.3

    def width(x):
        if head_w == h:
            return np.full_like(x, h)
        s = np.clip((x - 0.375) / blend, 0, 1)
        return head_w + (h - head_w) * 0.5 * (1 - np.cos(np.pi * s))

    # tensor grid
    dx = D / 4
    xs = list(np.arange(-back, 1.6 + 1e-9, dx))
    step = dx
    while xs[-1] < L - 1e-9:
        step = min(step * 1.25, 0.5)
        xs.append(min(xs[-1] + step, L))
    if L - xs[-2] < 0.3 * step:
        xs.pop(-2)
    xs = np.array(xs)
    ynd = (D / 2) / head_w
    yn = np.unique(np.concatenate([np.linspace(-0.5, -ynd, 2), np.linspace(-ynd, ynd, 5),
                                   np.linspace(ynd, 0.5, 2)]))
    zs = np.unique(np.concatenate([np.linspace(-b, 0, 4), [0.1], np.linspace(0.1, 0.5, 3)]))
    m = MeshHex.init_tensor(xs, yn, zs)
    mid = m.p[:, m.t].mean(axis=1)
    in_drive = (np.abs(mid[0]) < D / 2) & (np.abs(mid[1]) < ynd) & (mid[2] > 0)
    keep = (mid[2] < 0) | in_drive
    m = m.remove_elements(np.nonzero(~keep)[0])
    p = m.p.copy()
    p[1] = p[1] * width(p[0])
    m = MeshHex(p, m.t)

    basis = Basis(m, ElementVector(ElementHex2()))
    K = asm(linear_elasticity(*lame_parameters(E, nu)), basis)
    P = T / L
    fb = FacetBasis(m, ElementVector(ElementHex2()),
                    facets=m.facets_satisfying(lambda x: np.isclose(x[0], L)))
    f = asm(LinearForm(lambda v, w: (P / (b * h)) * v.value[1]), fb)
    fixed = basis.get_dofs(lambda x: x[2] > 0.1)
    import pypardiso; print("dofs", basis.N, flush=True); u = solve(*condense(K, f, D=fixed), solver=lambda A, rhs, **kw: pypardiso.spsolve(A.tocsr(), rhs))

    # stresses projected to nodes
    lam, mu = lame_parameters(E, nu)
    sb = basis.with_element(ElementHex1())
    eps = sym_grad(basis.interpolate(u))
    tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
    M = splu(asm(BilinearForm(lambda a, v, w: a * v), sb).tocsc())
    S = np.zeros((3, 3, m.p.shape[1]))
    for i in range(3):
        for j in range(i, 3):
            sij = 2 * mu * eps[i, j] + (lam * tr if i == j else 0)
            S[i, j] = S[j, i] = M.solve(asm(LinearForm(lambda v, w: w["s"] * v), sb, s=sij))
    s1 = np.linalg.eigvalsh(S.transpose(2, 0, 1))[:, -1]

    X, Y, Z = m.p
    uy = u[basis.nodal_dofs[1]]
    tip = np.isclose(X, L)
    defl = uy[tip].mean()
    imax = np.argmax(s1)
    # nominal bending stress probe on the tension face of the handle, mid thickness
    xp = 3.0
    ix = xs[np.argmin(np.abs(xs - xp))]
    probe = np.isclose(X, ix) & (np.abs(np.abs(Y) - h / 2) < 1e-9)
    sxx_probe = np.abs(S[0, 0][probe]).max()
    I = b * h**3 / 12
    print(f"=== {name} ===")
    print(f"elements {m.t.shape[1]}, dofs {basis.N}")
    print(f"load-point deflection (FEM) = {defl:.4f} in")
    print(f"max principal stress (FEM)  = {s1[imax]/1e3:.2f} ksi at "
          f"x={X[imax]:.3f}, y={Y[imax]:.3f}, z={Z[imax]:.3f}")
    hm = (X > 1.5) & (Z < 0)
    print(f"max principal stress in handle, x>1.5 in = {s1[hm].max()/1e3:.2f} ksi")
    print(f"sigma_xx on handle face at x={ix:.2f}: FEM {sxx_probe/1e3:.2f} ksi, "
          f"beam {P*(L-ix)*(h/2)/I/1e3:.2f} ksi\n")

    # contour plots
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.5))
    top = np.isclose(Z, 0) | (Z > 0)
    for a, xlim, ttl in ((ax[0], (-0.5, L), "Top view (full wrench)"),
                         (ax[1], (-0.5, 2.5), "Top view (drive / handle root)")):
        sel = np.isclose(Z, 0) & (X <= xlim[1])
        import matplotlib.tri as mtri
        tri = mtri.Triangulation(X[sel], Y[sel])
        cx = X[sel][tri.triangles].mean(axis=1); cy = Y[sel][tri.triangles].mean(axis=1)
        tri.set_mask(np.abs(cy) > width(cx) / 2 * 1.001)
        tc = a.tricontourf(tri, s1[sel] / 1e3, levels=20, cmap="jet")
        a.set_title(f"{name}: max principal stress at z = 0 (ksi) - {ttl}")
        a.set_xlabel("x (in)"); a.set_ylabel("y (in)")
        if xlim[1] < 5:
            a.set_aspect("equal")
        fig.colorbar(tc, ax=a)
    fig.tight_layout(); fig.savefig(f"{tag}_stress.png", dpi=150); plt.close(fig)

    fig, a = plt.subplots(figsize=(11, 3))
    cl = np.isclose(Z, zs[2]) & np.isclose(Y, 0)
    o = np.argsort(X[cl])
    a.plot(X[cl][o], uy[cl][o], "b-", label="FEM centerline $u_y$")
    xx = np.linspace(0, L, 100)
    a.plot(xx, P * xx**2 * (3 * L - xx) / (6 * E * I), "k--", label="Beam theory")
    a.set_xlabel("x (in)"); a.set_ylabel("deflection (in)"); a.legend(); a.grid(alpha=.3)
    a.set_title(f"{name}: deflection")
    fig.tight_layout(); fig.savefig(f"{tag}_deflection.png", dpi=150); plt.close(fig)
    return defl, s1[imax]


if __name__ == "__main__":
    run("Baseline (M42 steel)", L=16, h=0.45, b=0.5, E=32e6, nu=0.29, tag="baseline")
    run("Improved (AISI 4340)", L=16, h=0.3125, b=0.5625, E=29.7e6, nu=0.29,
        head_w=0.625, blend=1.0, tag="improved")
