#!/usr/bin/env python3
"""Generate the reflectance basis of the Paint mix space (src/brush/pigment.rs, BASIS and PROJ).

    nix-shell -p 'python3.withPackages(p:[p.numpy p.scipy])' --run 'python3 scripts/pigment-basis.py'

Three reflectance curves, one per linear-sRGB primary, sampled in BANDS bands over 400..700 nm:
the least-slope curves that are within 0..1, sum to 1 in every band (white is a perfect
reflector) and project back exactly onto their primary. A colour's reflectance is then
r * red + g * green + b * blue, and mixing two colours as pigments (Kubelka-Munk) is done on
those curves. The projection (PROJ) is the CIE 1931 observer (the analytic fit of Wyman, Sloan
and Shirley, 2013) to XYZ, then to linear sRGB, each row scaled so the perfect reflector is
white. The Rust tests recompute PROJ from the same fit and check BASIS against it.
"""
import numpy as np
from scipy.optimize import minimize

BANDS, LO, HI = 16, 400.0, 700.0


def lobe(l, mu, s1, s2):
    s = np.where(l < mu, s1, s2)
    return np.exp(-0.5 * ((l - mu) / s) ** 2)


def cmf(l):
    x = 1.056 * lobe(l, 599.8, 37.9, 31.0) + 0.362 * lobe(l, 442.0, 16.0, 26.7) - 0.065 * lobe(l, 501.1, 20.4, 26.2)
    y = 0.821 * lobe(l, 568.8, 46.9, 40.5) + 0.286 * lobe(l, 530.9, 16.3, 31.1)
    z = 1.217 * lobe(l, 437.0, 11.8, 36.0) + 0.681 * lobe(l, 459.0, 26.0, 13.8)
    return np.stack([x, y, z])


XYZ_TO_RGB = np.array([
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
])

l = np.linspace(LO, HI, BANDS)
P = XYZ_TO_RGB @ cmf(l)
P = P / P.sum(1, keepdims=True)
D = np.diff(np.eye(BANDS), axis=0)


def slope(b):
    B = b.reshape(3, BANDS)
    return sum(((D @ B[i]) ** 2).sum() for i in range(3))


cons = [
    {"type": "eq", "fun": lambda b: (P @ b.reshape(3, BANDS).T - np.eye(3)).ravel()},
    {"type": "eq", "fun": lambda b: b.reshape(3, BANDS).sum(0) - 1.0},
]


def equality_solution(zero):
    """The least-slope curves meeting the constraints with the entries in `zero` held at 0."""
    n = 3 * BANDS
    H = np.kron(np.eye(3), D.T @ D)
    A, c = [], []
    for i in range(3):
        for j in range(3):
            row = np.zeros(n)
            row[j * BANDS:(j + 1) * BANDS] = P[i]
            A.append(row)
            c.append(1.0 if i == j else 0.0)
    for k in range(BANDS):
        row = np.zeros(n)
        row[[k, BANDS + k, 2 * BANDS + k]] = 1.0
        A.append(row)
        c.append(1.0)
    for z in sorted(zero):
        row = np.zeros(n)
        row[z] = 1.0
        A.append(row)
        c.append(0.0)
    A, c = np.array(A), np.array(c)
    K = np.block([[2 * H, A.T], [A, np.zeros((len(c), len(c)))]])
    return np.linalg.lstsq(K, np.concatenate([np.zeros(3 * BANDS), c]), rcond=None)[0][:n]


# A start: hold every entry that goes negative at 0 until none does; then let a general solver
# polish it (it may release entries the start held at 0).
zero = set()
for _ in range(50):
    b0 = equality_solution(zero)
    neg = {i for i in range(3 * BANDS) if b0[i] < -1e-12}
    if not neg:
        break
    zero |= neg
res = minimize(slope, np.clip(b0, 0, 1), constraints=cons, bounds=[(0, 1)] * (3 * BANDS),
               method="SLSQP", options={"maxiter": 2000, "ftol": 1e-15})
assert res.success, res.message
best = res.x if slope(res.x) <= slope(b0) else b0
B = np.clip(best.reshape(3, BANDS).T, 0.0, 1.0)
# Spread the clip's crumbs so every band still sums to exactly 1 (the clip moves ~1e-9).
B = B / B.sum(1, keepdims=True)


def rows(a):
    return "\n".join("    [" + ", ".join(f"{v:.7f}" for v in row) + "]," for row in a)


print(f"/// Reflectance of the linear-sRGB primaries [r, g, b] in each band ({LO:.0f}..{HI:.0f} nm).")
print(f"pub(crate) const BASIS: [[f32; 3]; BANDS] = [\n{rows(B)}\n];")
print("/// A reflectance spectrum to linear sRGB (rows: r, g, b; each sums to 1).")
print(f"pub(crate) const PROJ: [[f32; BANDS]; 3] = [\n{rows(P)}\n];")
print(f"// max |PROJ * BASIS - I| = {np.abs(P @ B - np.eye(3)).max():.2e}, slope {slope(B.T.ravel()):.6f} (start {slope(b0):.6f})")
