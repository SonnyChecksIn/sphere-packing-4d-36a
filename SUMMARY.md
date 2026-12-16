# Summary Report: Tao Row 36a Unconditional Upper Bound for Sphere Packing in R^4

**Author:** Sonny
**Date:** 2026-12-15
**Target:** Tao Optimization Problem Database (`teorth/optimizationproblems`), Row 36a: Sphere packing density in $\mathbb{R}^4$ ($\Delta_4$)

---

## 1. Certified Result

We construct and verify via two independent implementations an exact rational, zero-float certificate (`cert_36a.json`) proving the unconditional pure three-point upper bound:

$$\Delta_4 \le \frac{633338969}{1000000000} = 0.633338969$$

(exact certificate evaluation: `0.633338968078...`).

| Reference | Method & External Inputs | Bound on $\Delta_4$ | Gap Comparison |
| :--- | :--- | :--- | :--- |
| `[dLOV2014]` Lower Bound | $D_4$ lattice packing | $\pi^2 / 16 \approx 0.616850275$ | Live `#1` lower bound |
| `[CE2003]` Two-Point LP | Radial linear programming bound $\Delta_2$ | `0.647705576` | Classical two-point baseline |
| `[CdLS2022]` Live `#1` Table Bound | Non-cyclic truncated 3-point SDP $\Delta_3^+$ ($d_3 = 9$, $R = 1.664634$) | `0.636108` (`0.636107333` Table 6.1) | Live `#1` table entry (`0` open PRs) |
| `alexlegeartis` (`refinement_p6` / 3-pt) | Cyclic 3-point SDP + 4 external `[dLOV2014]` Table 2 neighbor-count bounds | `0.633430327` / `0.633428734445` | Self-archived unrefereed 3-pt benchmark |
| **This Work (`cert_36a.json`)** | **Pure decoupled-origin cyclic truncated 3-point SDP ($L = 16, m = 9, D_2 = 35, R/r = 16/9$, zero external count/Voronoi inputs)** | **`633338969 / 1000000000 = 0.633338969`** | **`-0.002769031` below `[CdLS2022]` (`14.38%` of gap to $D_4$); `-0.000089765` below `0.633428734445`** |
| `Felpix-Studios` + `alexlegeartis` hybrid | Local 4D Voronoi-cell + 124-row census + external preprint tables (`v12` Prop. 41 & Table 7) | `0.629521681653` -> `0.629520189074` | Self-archived hybrid Voronoi/census frontier (see Section 5) |

An earlier dual-verified `m = 8` certificate (`633663229 / 1000000000 = 0.633663229`) is preserved in `work/preserved_m8_0.633663229/`.

---

## 2. Exact Mathematical Formulation ($\pi$-Free Rational Geometry)

Work in the scaled squared-distance variable $z = 2\pi |x|^2$ on $\mathbb{R}^4$, with exact rational geometry parameters:

- Minimum packing squared-distance $\rho_0 = 9$ ($r_s = \sqrt{\rho_0} = 3$),
- Truncation ratio $R / r = 16 / 9 \approx 1.777778 < 2$, so $R_s = 16 / 3$ and $\rho_1 = 256 / 9$,
- Radial exponential damping rate $\beta = 1 / 4$.

Because $r = \sqrt{\rho_0 / (2\pi)}$, the 4-dimensional ball volume $\operatorname{vol}(B_{r/2}^4) = \frac{\pi^2 (r/2)^4}{2} = \frac{\rho_0^2}{128} = \frac{81}{128}$ is purely rational, eliminating $\pi$ completely from the density formula and all polynomial constraints.

### 2.1 Two-Point Function $f_2$

Let $D_2 = 35$ (odd). Using the 4D radial Fourier eigenbasis $\phi_k(z) = \frac{L_k^{(1)}(z)}{k+1} e^{-z/2}$ (with eigenvalue $(-1)^k$ under the 4D Fourier transform $\widehat{f}(\xi) = \int_{\mathbb{R}^4} f(x) e^{-2\pi i x \cdot \xi}\,dx$):

$$f_2(x) = P(2\pi |x|^2) e^{-\pi |x|^2}, \qquad \widehat{f_2}(\xi) = Q(2\pi |\xi|^2) e^{-\pi |\xi|^2},$$

$$P(z) = \sum_{k=0}^{35} c_k \frac{L_k^{(1)}(z)}{k+1}, \qquad Q(w) = \sum_{k=0}^{35} (-1)^k c_k \frac{L_k^{(1)}(w)}{k+1}, \qquad Q(0) = \sum_{k=0}^{35} (-1)^k c_k = 1.$$

### 2.2 Decoupled-Origin Three-Point Kernel $f_3$

Define the rotationally invariant three-point kernel $f_3 : \mathbb{R}^4 \times \mathbb{R}^4 \to \mathbb{R}$ supported on $D = \{0\} \cup [\rho_0, \rho_1]$ via Chebyshev polynomials $T_j(\tilde u)$ on $\tilde u = \frac{2u - (\rho_1 + \rho_0)}{\rho_1 - \rho_0} \in [-1, 1]$ and normalized 4D Gegenbauer polynomials $P_\ell^{(4)}(\tau) = \frac{U_\ell(\tau)}{\ell + 1}$ ($\ell = 0, \dots, 16$), parameterized by 17 exact rational positive-definite blocks:
- $A^{(0)} = \begin{pmatrix} c_0 & b^T \\ b & Q^{(0)} \end{pmatrix} \in \mathbb{S}_{++}^{10}$ ($m_0 = 9$),
- $A^{(\ell)} \in \mathbb{S}_{++}^{9}$ ($\ell = 1, \dots, 16$, $m_\ell = 9$).

Writing $u = 2\pi |x|^2$, $v = 2\pi |y|^2$, $w = 2\pi |x - y|^2$, and $\tau = \frac{u + v - w}{2\sqrt{uv}} = \frac{x \cdot y}{|x||y|}$:

$$f_3(0, 0) = c_0, \qquad f_3(x, 0) = e^{-\beta(u - \rho_0)} b^T T(\tilde u), \qquad f_3(x, y) = e^{-\beta(u + v - 2\rho_0)} \tilde k(u, v, \tau),$$

$$\tilde k(u, v, \tau) = T(\tilde u)^T Q^{(0)} T(\tilde v) + \sum_{\ell=1}^{16} \bigl(T(\tilde u)^T A^{(\ell)} T(\tilde v)\bigr) \frac{U_\ell(\tau)}{\ell + 1}.$$

Since every $A^{(\ell)} \succ 0$ and $P_\ell^{(4)}(\hat x \cdot \hat y)$ is positive definite on $S^3 \times S^3$, the kernel $f_3$ is strictly positive semidefinite on every finite point configuration $\Lambda \subset \mathbb{R}^4$.

### 2.3 Sufficient Conditions for the Density Upper Bound

If the exact rational witness $(c, \{A^{(\ell)}\}_{\ell=0}^{16})$ satisfies:
1. **Strict PSD:** $A^{(\ell)} \succ 0$ for all $\ell = 0, \dots, 16$;
2. **Fourier Positivity & Tail Negativity:** $Q(w) > 0$ for all $w \in [0, \infty)$ and $P(z) < 0$ for all $z \in [\rho_1, \infty)$;
3. **1D Pair Inequality:** $F_{\mathrm{pair}}(u) := e^{(2\beta - 1/2) u - 2\beta \rho_0} P(u) + 2 e^{\beta(u - \rho_0)} b^T T(\tilde u) + \tilde k(u, u, 1) < 0$ for all $u \in [\rho_0, \rho_1]$;
4. **3D All-Short Cyclic Triangle Inequality:** Since $R / r = 16 / 9 < 2$, every ordered triple $(u, v, w)$ in the tetrahedron $\rho_0 \le u \le v \le w \le \rho_1$ forms a valid Euclidean triangle, and
   $$F_{\mathrm{short}}(u, v, w) := e^{\beta(w - \rho_0)} \tilde k\bigl(u, v, \tau(u,v,w)\bigr) + e^{\beta(v - \rho_0)} \tilde k\bigl(u, w, \tau(u,w,v)\bigr) + e^{\beta(u - \rho_0)} \tilde k\bigl(v, w, \tau(v,w,u)\bigr) < 0;$$
5. **3D Far-Opposite Triangle Inequality:** For all $\rho_0 \le u \le v \le \rho_1$ and $-1 \le \tau \le \frac{u + v - \rho_1}{2\sqrt{uv}}$ (equivalently $w \ge \rho_1$), $\tilde k(u, v, \tau) < 0$;

then summing Poisson summation for $f_2$ with the nonnegative three-point PSD sum $\sum_{x, y \in \Lambda} f_3(x - z, y - z) \ge 0$ averaged over centers $z \in \Lambda$ in any periodic packing $\Lambda$ of minimal distance $r$ yields:

$$\Delta_4 \le \frac{\rho_0^2}{128} \cdot \frac{P(0) + c_0}{Q(0)} = \frac{81}{128} \bigl(P(0) + A^{(0)}_{0,0}\bigr) < \frac{633338969}{1000000000} = 0.633338969.$$

---

## 3. Dual Verification via Two Independent Implementations

Two independent implementations verify the exact rational zero-float file `cert_36a.json` (92,099 bytes, SHA-256 `6b4593b08ac65868048d631ef1cef51e47cd57a3d04e8e9f121d3a8293de9fb6`) using distinct languages, libraries, and Layer-2 algorithms:

- **Implementation 1 (`verify.py`, `ast.Assert == 0`):** Standalone Python using exact `fractions.Fraction` arithmetic, exact integer pseudo-remainder **Sturm sequences** for Layer 2, and 256-bit **`python-flint` Arb** ball arithmetic with Degree-3 Taylor Models (`TM3`) and boundary-conforming Far coordinates $(u, v, s)$ for Layers 3-5.
- **Implementation 2 (`verify_mpfr.c` -> `verify_mpfr`):** Standalone ISO C99 using **GMP** exact `mpq_t` arithmetic, exact GMP **positive-Taylor-shift tail certification + 256-bit MPFR orthogonal-Laguerre 2nd-order bisection** for Layer 2 (independent of Sturm sequences), and zero-malloc 256-bit directed-rounding **GNU MPFR** (`MPFR_RNDD`/`MPFR_RNDU`) Degree-3 Taylor Models (`TM3`) for Layers 3-5.

| Layer | Check | Implementation 1 (`verify.py`, Arb-256) | Implementation 2 (`verify_mpfr.c`, GMP + MPFR-256) |
| :--- | :--- | :--- | :--- |
| Layer 0 | Zero-float schema, geometry, exact bound | **PASS** (`0.002s`), exact `0.633338968078 <= 0.633338969` | **PASS**, exact `0.633338968078 <= 0.633338969` |
| Layer 1 | Exact $\mathbb{Q}$ `LDL^T` PD on all 17 blocks | **PASS** (`0.006s`), `min_pivot = 1.634e-10` | **PASS**, `min_pivot = 1.634e-10` |
| Layer 2 | $Q(w) > 0$ on $[0,\infty)$, $P(z) < 0$ on $[\rho_1,\infty)$ | **PASS** (`0.080s`), Exact Sturm: `0` roots / `0` roots | **PASS**, Positive-Taylor-Shift + MPFR: `5156` / `918` cells, `min_lb = 4.685e-7` / `2.623e-2` |
| Layer 3 | 1D Pair $F_{\mathrm{pair}}(u) < 0$ on $[\rho_0, \rho_1]$ | **PASS** (`2.622s`), `1,697` cells, `max_d = 12`, `max_ub = -1.684e-7` | **PASS**, `1,693` cells, `max_d = 12`, `max_ub = -1.796e-7` |
| Layer 4 | 3D All-Short Cyclic $F_{\mathrm{short}} < 0$ | **PASS** (`276.755s`), `16,550` TM3 cells, `max_d = 22`, `max_ub = -4.742e-8` | **PASS**, `16,552` TM3 cells, `max_d = 22`, `max_ub = -4.742e-8` |
| Layer 5 | 3D Far-Opposite $\tilde k(u, v, \tau) < 0$ | **PASS** (`459.479s`), `73,660` TM3 cells, `max_d = 29`, `max_ub = -1.841e-11` | **PASS**, `73,661` TM3 cells, `max_d = 29`, `max_ub = -1.841e-11` |
| **Total** | **End-to-end single-core (core 2)** | **`738.94s`, `41,232 KB` (`40.3 MB`) peak RSS** | **`190.59s`, `10,124 KB` (`9.9 MB`) peak RSS** |

---

## 4. Adversarial Negative Controls (14 / 14 Rejected at Exact Target Layers)

Seven surgical rational mutations were tested against BOTH `verify.py --controls` and `./verify_mpfr` (via `run_mpfr_controls.py`), confirming every verification layer is individually load-bearing:

| # | Mutation | Targeted Layer | `verify.py` (Arb-256) | `verify_mpfr` (C99 GMP+MPFR-256) |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `overclaimed_bound` (bound lowered by `1e-3`) | Layer 0 | REJECTED (Layer 0) | REJECTED (Layer 0) |
| 2 | `non_psd_block_l2` ($A^{(2)}_{0,0} - 1$) | Layer 1 | REJECTED (Layer 1) | REJECTED (Layer 1) |
| 3 | `fourier_negative_tail` ($c_{35}, c_0$ shifted) | Layer 2 ($Q$) | REJECTED (Layer 2 $Q$) | REJECTED (Layer 2 $Q$) |
| 4 | `tail_positive_P` ($\Delta Q = a w^2 \ge 0$, $\Delta P(\rho_1) > 0$) | Layer 2 ($-P$) | REJECTED (Layer 2 $-P$) | REJECTED (Layer 2 $-P$) |
| 5 | `pair_violation_psd` (PSD rank-1 shift violating Pair) | Layer 3 | REJECTED (Layer 3) | REJECTED (Layer 3) |
| 6 | `short_cyclic_violation` (PSD shift keeping Pair $< 0$) | Layer 4 | REJECTED (Layer 4) | REJECTED (Layer 4) |
| 7 | `far_opposite_violation` (PSD $A^{(16)}$ shift keeping Layers 0-4 $< 0$) | Layer 5 | REJECTED (Layer 5) | REJECTED (Layer 5) |

---

## 5. Feasibility Audit: Hybrid Voronoi-Census Frontier (`0.629520189074`)

Read-only inspection of `alexlegeartis/SpherePackings` (`verifications/dim4/hybrid_crowded_core20261130`, `hybrid_volume_energy20261130`, `refinement_energy20261115`) and `Felpix-Studios/sphere-packing` (`preprints/D4`) establishes the exact structural barrier separating pure three-point SDP from `0.629520189074`:

1. **Pure 3-point SDP plateau:** Pure cyclic three-point SDP $\Delta_3^+$ in $\mathbb{R}^4$ plateaus structurally near `~0.631-0.632` (numerical zero-margin `L=16, m=9` reaches `0.63233`), leaving a `~0.002` geometric gap above `0.62952`.
2. **Multi-layer external dependency chain behind `0.629520189074`:** The `0.629520189074` claim is not a standalone three-point SDP bound; it chains four layers:
   - Base (`Felpix-Studios/sphere-packing` commit `bb97550b` -> `0.629521681653`): a large C++20 multi-shell 4D local Voronoi-cell and 124-row near-neighbor census proof (~38 minutes full replay on 2 cores).
   - Extension 1 (`refinement_energy20261115` -> `0.629520189662`): extracts five unused angular Gram credits (245 range equations, 308 interval leaves) from Felpix's frozen certificate.
   - Extensions 2-3 (`hybrid_volume_energy20261130` -> `0.629520189660` -> `hybrid_crowded_core20261130` -> `0.629520189074`): combine the pinned `refinement_energy20261115` blob with hardcoded rational volume floors (`v_0 = 7.8494`, `(v_1, v_2, v_3) = (7.7759, 7.8153, 7.7943)`) cited from an external preprint (`DOI 10.20944/preprints202606.0856.v12`, Section 8 Prop. 41 and Table 7) rather than mechanically re-proving them inside `verify.py`.
3. **Why we stay self-contained:** Re-implementing and dual-verifying a full 124-case 4D local Voronoi-cell census from scratch exceeds a single-core session, whereas shaving `1e-9` via vendored Felpix code plus unverified external PDF tables would violate our unconditional standalone certification standard. Instead, our `L=16, m=9` certificate achieves `0.633338969` completely unconditionally, beating both `[CdLS2022]` (`0.636108`) and the `alexlegeartis` 3-point benchmark (`0.633428734445`, which itself imported four external `[dLOV2014]` neighbor-count bounds).

---

## 6. Assessment Against Pre-Registered Predictions (`PREDICTIONS.md`)

`PREDICTIONS.sha256` (`ae9e0db435e51bcdb2fb75e6640e84aa63e561b72c720f77976d8e9b0073e25d`) verified intact before and after compute:

- **P1 (Decoupled-origin cyclic semi-infinite SDP under 1 core / 8 GB RAM):** Confirmed. Computed with Clarabel in `1305.5s` on core 2 (`n_vars = 811`, `5,069` cutting planes) and verified in `190.59s` (C99 MPFR, `9.9 MB` RSS) and `738.94s` (Python Arb, `40.3 MB` RSS).
- **P2 (Quantitative bounds):** Exceeded ALL THREE pre-registered targets: Primary (`< 0.636107`), Strong (`< 0.6350`), and Stretch (`< 0.6335`), achieving **`0.633338969`** with pure cyclic 3-point SDP alone.
- **P3 & P4 (Dual independent implementations & adversarial controls):** Confirmed (`14/14` planted mutations deterministically rejected at exact target layers across both implementations).
