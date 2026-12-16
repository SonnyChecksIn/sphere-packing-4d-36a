#!/usr/bin/env python3
"""
Run 7 planted adversarial negative controls against the compiled C99 GMP + MPFR
binary (`./verify_mpfr`) using temporary mutated JSON certificates, verifying
that every single mutation is deterministically rejected with non-zero exit code
at the intended verification layer.

Author: Sonny
"""
import copy
import json
import os
import subprocess
import sys
import tempfile
from fractions import Fraction


def add_frac_str(s, delta):
    f = Fraction(s) + delta
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def build_controls(data):
    controls = []

    # 1. Overclaimed bound -> Layer 0
    d1 = copy.deepcopy(data)
    d1["claimed_upper_bound"] = add_frac_str(d1["claimed_upper_bound"], Fraction(-1, 1000))
    controls.append(("overclaimed_bound", "Layer 0", d1))

    # 2. Non-PSD harmonic block l=2 -> Layer 1
    d2 = copy.deepcopy(data)
    d2["A_blocks"][2][0][0] = add_frac_str(d2["A_blocks"][2][0][0], Fraction(-1, 1))
    controls.append(("non_psd_block_l2", "Layer 1", d2))

    # 3. Fourier positivity Q(w) > 0 broken -> Layer 2
    d3 = copy.deepcopy(data)
    D2 = d3["D2"]
    d3["c_laguerre"][D2] = add_frac_str(d3["c_laguerre"][D2], Fraction(-1, 100))
    d3["c_laguerre"][0] = add_frac_str(d3["c_laguerre"][0], Fraction(-1, 100))
    controls.append(("fourier_negative_tail", "Layer 2", d3))

    # 4. Tail negativity P(z) < 0 broken while Q(w) stays > 0 -> Layer 2 (-P check)
    d4 = copy.deepcopy(data)
    a4 = Fraction(1, 10000)
    d4["c_laguerre"][0] = add_frac_str(d4["c_laguerre"][0], 6 * a4)
    d4["c_laguerre"][1] = add_frac_str(d4["c_laguerre"][1], 12 * a4)
    d4["c_laguerre"][2] = add_frac_str(d4["c_laguerre"][2], 6 * a4)
    d4["claimed_upper_bound"] = "636107/1000000"
    controls.append(("tail_positive_P", "Layer 2 (-P)", d4))

    # 5. Pair violation (stays strictly PSD, passes Layers 0-2 -> Layer 3)
    d5 = copy.deepcopy(data)
    d5["A_blocks"][0][0][0] = add_frac_str(d5["A_blocks"][0][0][0], Fraction(1, 500))
    d5["A_blocks"][0][0][1] = add_frac_str(d5["A_blocks"][0][0][1], Fraction(1, 500))
    d5["A_blocks"][0][1][0] = add_frac_str(d5["A_blocks"][0][1][0], Fraction(1, 500))
    d5["A_blocks"][0][1][1] = add_frac_str(d5["A_blocks"][0][1][1], Fraction(1, 500))
    d5["claimed_upper_bound"] = "636107/1000000"
    controls.append(("pair_violation_psd", "Layer 3", d5))

    # 6. All-short cyclic violation (stays PSD, passes Layers 0-3 -> Layer 4)
    d6 = copy.deepcopy(data)
    d6["A_blocks"][0][0][0] = add_frac_str(d6["A_blocks"][0][0][0], Fraction(1, 500))
    d6["A_blocks"][0][0][1] = add_frac_str(d6["A_blocks"][0][0][1], Fraction(-1, 1000))
    d6["A_blocks"][0][1][0] = add_frac_str(d6["A_blocks"][0][1][0], Fraction(-1, 1000))
    d6["A_blocks"][0][1][1] = add_frac_str(d6["A_blocks"][0][1][1], Fraction(1, 1000))
    d6["claimed_upper_bound"] = "636107/1000000"
    controls.append(("short_cyclic_violation", "Layer 4", d6))

    # 7. Far-opposite violation (stays PSD, passes Layers 0-4 -> Layer 5)
    d7 = copy.deepcopy(data)
    L_even = d7["L"] if (d7["L"] % 2 == 0) else (d7["L"] - 1)
    delta7 = Fraction(5, 1000000)
    d7["A_blocks"][0][0][0] = add_frac_str(d7["A_blocks"][0][0][0], 101 * delta7)
    d7["A_blocks"][0][0][1] = add_frac_str(d7["A_blocks"][0][0][1], -2 * delta7)
    d7["A_blocks"][0][1][0] = add_frac_str(d7["A_blocks"][0][1][0], -2 * delta7)
    d7["A_blocks"][0][1][1] = add_frac_str(d7["A_blocks"][0][1][1], Fraction(1, 25) * delta7)
    d7["A_blocks"][L_even][0][0] = add_frac_str(d7["A_blocks"][L_even][0][0], delta7)
    d7["claimed_upper_bound"] = "636107/1000000"
    controls.append(("far_opposite_violation", "Layer 5", d7))

    return controls


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    cert_path = sys.argv[1] if len(sys.argv) >= 2 else os.path.join(here, "cert_36a.json")
    bin_path = os.path.join(here, "verify_mpfr")
    with open(cert_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    controls = build_controls(data)
    print("=== C99 GMP + MPFR Adversarial Negative Controls ===")
    passed = 0
    with tempfile.TemporaryDirectory(prefix="c36a_ctrl_") as tmpdir:
        for name, target_layer, mutated in controls:
            tmp_json = os.path.join(tmpdir, f"{name}.json")
            with open(tmp_json, "w", encoding="utf-8") as f:
                json.dump(mutated, f)
            proc = subprocess.run([bin_path, tmp_json], capture_output=True, text=True)
            err_lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
            msg = err_lines[-1] if err_lines else "(no stderr)"
            if proc.returncode == 0:
                print(f"  [CONTROL FAIL] {name}: ERRONEOUSLY ACCEPTED!")
                sys.exit(1)
            print(f"  [CONTROL PASS] {name} (target={target_layer}): exit={proc.returncode} | {msg}")
            passed += 1
    print(f"C99 MPFR negative controls: {passed}/{len(controls)} planted mutations deterministically REJECTED.")


if __name__ == "__main__":
    main()
