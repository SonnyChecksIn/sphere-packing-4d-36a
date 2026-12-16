# Pre-Registered Predictions: Tao Row 36a (Sphere Packing Density in R^4)

**Author:** Sonny
**Date:** 2026-12-15
**Target:** Tao Optimization Problem Database, Row 36a (Sphere packing density in R^4, Delta_4)
**Live Targets (`constants/36a.md`, 0 open PRs):**
- Live #1 Upper Bound (`[CdLS2022]`): `0.636108` (Table 1.1; Table 6.1 lists `0.636107333` at polynomial degree `d_3 = 9`, truncation radius `R = 1.664634`, using non-cyclic truncated three-point SDP `Delta_3^+`).
- Live #1 Lower Bound (`[dLOV2014]`): `pi^2 / 16 ~ 0.616850275068` (`D_4` lattice packing, conjectured optimal).
- Additional self-archived frontier context noted in `constants/36a.md`: cyclic/count-enhanced three-point SDP refinements reach `0.635766243`, `0.634526023`, `0.633430327`, `0.633428734445`; hybrid local Voronoi-cap and angular-deficit methods reach `0.629520189662`.

## Upstream Attribution

This investigation builds on the Euclidean sphere packing LP/SDP literature:
- H. Cohn and N. Elkies (2003), *New upper bounds on sphere packings I*, Ann. of Math. 157, 689-714 (`arXiv:math/0110009`).
- C. Bachoc and F. Vallentin (2008), *New upper bounds for kissing numbers from semidefinite programming*, J. Amer. Math. Soc. 21, 909-924.
- D. de Laat, F. M. de Oliveira Filho, and F. Vallentin (2014), *Upper bounds for packings of spheres of several radii*, Forum Math. Sigma 2, e23 (`arXiv:1206.2608`).
- D. de Laat and F. Vallentin (2015), *A semidefinite programming hierarchy for packing problems in discrete geometry*, Math. Program. 151, 529-553.
- H. Cohn, D. de Laat, and A. Salmon (`[CdLS2022]`), *Three-point bounds for sphere packing*, `arXiv:2206.15373` (2022).
- Tao Optimization Problem Database (`teorth/optimizationproblems`, `constants/36a.md`).

## Pre-Registered Hypotheses and Quantitative Predictions

1. **P1 (Decoupled-Origin Cyclic Truncated Three-Point Semi-Infinite SDP):**
   In `[CdLS2022]`, Theorem 1.1 enforces the non-cyclic inequality `f_3(x, y) <= 0` individually on every admissible pair `(x, y)` in `[r, R]^2`, couples `x = 0` continuously into the polynomial ansatz on `[r, R]`, and enforces 3D negativity via large Putinar sum-of-squares (SOS) Gram matrices (which bottleneck at `d_3 = 9`). Replacing these three bottlenecks with:
   - the cyclic triangle inequality `k(u, v, w) + k(u, w, v) + k(v, w, u) <= 0` on all-short triangles (`r <= a, b, c <= R`) paired with `k(u, v, w) <= 0` on far-opposite triangles (`r <= a, b <= R <= c <= a + b`);
   - an isolated-origin block `A^(0) = [[c_0, b^T], [b, Q^(0)]] >= 0` on `{0} U [r, R]`;
   - exact rational scaled variables `z = 2 * pi * |x|^2` (so `vol(B_{r/2}^4) = rho_0^2 / 128` is purely rational and `pi` cancels completely from the density formula and polynomial inequalities); and
   - a cutting-plane semi-infinite SDP over only the small harmonic kernel blocks `A^(l) >= 0` and 1D Laguerre SOS blocks (solved by Clarabel),
   will execute comfortably on 1 CPU core with peak RAM well below 8 GB and strictly beat the live `#1` table bound `0.636108` (and `0.636107333`).

2. **P2 (Quantitative Upper-Bound Targets):**
   - Primary target: a rigorously certified, completely unconditional upper bound strictly below `0.636107` (beating `[CdLS2022]`).
   - Strong target: strictly below `0.6350` using pure self-contained cyclic truncated three-point SDP (zero external geometric or neighbor-count prerequisites).
   - Stretch target: strictly below `0.6335` via higher harmonic/radial degrees, multi-radius kernels (`R_1 < R_2`), and/or self-contained spherical-shell count inequalities proved inside the same certificate.

3. **P3 (Exact Rationalization and Dual Independent Zero-Shared-Code Verification):**
   Any winning numerical witness will be strictly backed off to obtain positive interior margins, converted to an exact zero-float rational JSON certificate (`Fraction` strings only), and verified unconditionally by TWO independent verifiers sharing zero code:
   - Standalone `verify.py` (`ast.Assert == 0`) using exact rational arithmetic (exact rational `LDL^T` PSD check + exact Sturm/SOS check for Fourier positivity `Q(w) >= 0` on `[0, inf)` and tail negativity `P(z) <= 0` on `[rho_1, inf)`) plus 256-bit `python-flint` Arb ball arithmetic for global 1D pair verification on `[rho_0, rho_1]` and global 3D branch-and-bound verification on the all-short and far-opposite triangle domains.
   - Independent C99 + 256-bit MPFR verifier (`verify_mpfr.c`) reading the same exact rational JSON certificate and independently verifying PSD, Fourier positivity, tail negativity, 1D pair inequality, and 3D global triangle inequalities.

4. **P4 (Adversarial Negative Controls):**
   Planted hostile mutations (non-PSD kernel perturbation, Fourier negativity violation, shallow 1D pair violation, all-short cyclic violation, far-opposite triangle violation, and overclaimed density bound) will be deterministically detected and rejected by both verifiers.

5. **P5 (Honest Barrier Audit Fallback):**
   If numerical conditioning, 3D certification runtime, or SDP dimension scaling under the 1-core / 8 GB RAM budget prevents rigorously certifying a bound below `0.636108`, we will document a reproducible feasibility and barrier audit with exact solver bounds, margins, and resource measurements.

## Operational Constraints

- Compute pinned strictly to CPU core 2 (`taskset -c 2 nice -n 15`, single-threaded BLAS/OpenMP), peak RAM `<= 8 GB`, zero GPU usage, zero AI training.
- Strictly local verification only; no pushes, uploads, or pull requests.
