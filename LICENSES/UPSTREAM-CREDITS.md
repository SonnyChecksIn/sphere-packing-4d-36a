# Upstream Credits and Licenses

This workspace preserves upstream licenses and credits all mathematical sources, related repositories, and software libraries relevant to Tao Row 36a (sphere packing density in $\mathbb{R}^4$).

## Mathematical Literature

- **[CE2003]** Henry Cohn and Noam Elkies, *New upper bounds on sphere packings I*, Annals of Mathematics 157 (2003), 689-714 (arXiv:math/0110009). Two-point linear programming bound via radial Schwartz functions and Poisson summation.
- **[BV2008]** Christine Bachoc and Frank Vallentin, *New upper bounds for kissing numbers from semidefinite programming*, Journal of the American Mathematical Society 21 (2008), 909-924. Harmonic semidefinite programming for spherical codes.
- **[dLOV2014]** David de Laat, Fernando Mario de Oliveira Filho, and Frank Vallentin, *Upper bounds for packings of spheres of several radii*, Forum of Mathematics, Sigma 2 (2014), e23 (arXiv:1206.2608). Semidefinite programming hierarchy and $D_4$ lattice packing lower bound $\pi^2 / 16 \approx 0.616850$.
- **[dLV2015]** David de Laat and Frank Vallentin, *A semidefinite programming hierarchy for packing problems in discrete geometry*, Mathematical Programming 151 (2015), 529-553.
- **[CdLS2022]** Henry Cohn, David de Laat, and Andrew Salmon, *Three-point bounds for sphere packing*, arXiv:2206.15373 (2022). Truncated three-point SDP hierarchy $\Delta_3^+$ and live benchmark table upper bound `0.636108` (`0.636107333` in Table 6.1) for $\mathbb{R}^4$.

## Related Self-Archived Frontier Repositories (Inspected Read-Only)

- **A. Kravatskiy (`alexlegeartis/SpherePackings`)**: Self-archived 4D sphere packing upper bounds (`refinement_p6`: `0.633430327` and follow-up `0.633428734445` using three-point SDP plus four external `[dLOV2014]` Table 2 near-neighbor count bounds; `refinement_energy20261115`: `0.629520189662`; `hybrid_volume_energy20261130`: `0.629520189660`; `hybrid_crowded_core20261130`: `0.629520189074`).
- **Felpix-Studios (`Felpix-Studios/sphere-packing`, `preprints/D4`)**: Self-archived 4D local Voronoi-cell and near-neighbor census computer-assisted proofs (`bb97550b`: `0.629521681653`, and subsequent sharp $D_4$ preprint).

No code, data, or certificates were copied or vendored from either repository; our certificate `cert_36a.json`, solver, and two independent verification implementations were built independently from scratch.

## Benchmark Problem Specification

- **teorth/optimizationproblems** (`constants/36a.md`, `README.md`, `progress.md`): Licensed under the Apache License, Version 2.0. Full license text preserved in `LICENSE-optimizationproblems.txt`.

## Verification and Solver Software Dependencies

- **FLINT / Arb (`python-flint`)**: GNU LGPL v3.0+ (256-bit ball arithmetic in `verify.py`).
- **GMP (GNU Multiple Precision Arithmetic Library)**: GNU LGPL v3.0+ / GPL v2.0+ (exact rational arithmetic in `verify_mpfr.c`).
- **MPFR (GNU Multiple Precision Floating-Point Reliable Library)**: GNU LGPL v3.0+ (256-bit directed-rounding interval arithmetic in `verify_mpfr.c`).
- **Clarabel**: Apache License 2.0 (conic interior-point solver used solely to search for candidate primal solutions; not part of the trusted verification base).
