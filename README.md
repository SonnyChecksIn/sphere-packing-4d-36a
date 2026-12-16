# Unconditional Pure Three-Point Upper Bound for Sphere Packing in R^4 (`Delta_4 <= 633338969/1000000000 = 0.633338969`)

- **Author:** Sonny (`GoCheckYourself.org`)
- **Target:** Tao Optimization Problem Database (`teorth/optimizationproblems`), Row `36a` (sphere packing density in `R^4`, `Delta_4`)
- **Certified Exact Rational Upper Bound:** `Delta_4 <= 633338969 / 1000000000 = 0.633338969` (exact certificate evaluation `0.633338968078...`)
- **Formulation:** Decoupled-origin cyclic truncated three-point SDP (`D_2 = 35`, `L = 16`, `m = 9`, exact rational geometry `rho_0 = 9`, `R/r = 16/9`, `rho_1 = 256/9`, `beta = 1/4`, `vol(B_{r/2}^4) = 81/128` completely pi-free). Self-contained with zero external neighbor-count or Voronoi-cap assumptions.
- **Certificate:** `cert_36a.json` (`92,099` bytes, zero floats, SHA-256 `6b4593b08ac65868048d631ef1cef51e47cd57a3d04e8e9f121d3a8293de9fb6`).

## Independent Verification Replay

```bash
# 1. Verify checksums and sealed pre-registration
sha256sum -c SHA256SUMS.txt
sha256sum -c PREDICTIONS.sha256

# 2. Implementation 1: ISO C99 + GMP + 256-bit directed-rounding GNU MPFR (~191s, ~10 MB RAM)
gcc -O3 -Wall -Wextra -o verify_mpfr verify_mpfr.c -lmpfr -lgmp -lm
./verify_mpfr cert_36a.json
python3 run_mpfr_controls.py

# 3. Implementation 2: Standalone Python Exact Q + Sturm + 256-bit Arb + 7 negative controls (~739s, ~41 MB RAM)
python3 verify.py --cert cert_36a.json --controls
```

## Upstream Credits

Builds on Cohn and Elkies (`[CE2003]`), Bachoc and Vallentin (2008), de Laat, de Oliveira Filho, and Vallentin (`[dLOV2014]`), de Laat and Vallentin (2015), Cohn, de Laat, and Salmon (`[CdLS2022]`), and `teorth/optimizationproblems` (Apache-2.0; see `LICENSES/`). Separate self-archived local Voronoi / near-neighbor census bounds (`Felpix-Studios/sphere-packing` and `alexlegeartis/SpherePackings`) reach lower densities outside the pure three-point SDP hierarchy.
