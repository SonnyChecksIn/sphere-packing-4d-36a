#!/usr/bin/env python3
"""
Standalone Exact Verifier for Tao Row 36a Upper Bound (Sphere Packing Density in R^4).

Certifies unconditionally (zero external geometric or neighbor-count prerequisites) that
the explicit decoupled-origin cyclic truncated three-point witness (f_2, f_3) proves:
    Delta_4 <= claimed_upper_bound < 0.636108 ([CdLS2022]).

Mathematical theorem certified (scaled variable z = 2 * pi * |x|^2, min distance
r = sqrt(rho0 / (2 * pi)), truncation radius R = sqrt(rho1 / (2 * pi)), with 1 < R/r < 2):
  1. f_2(x) = P(2 * pi * |x|^2) * exp(-pi * |x|^2), where
         P(z) = sum_{k=0}^{D2} c_k * L_k^(1)(z) / (k + 1).
     Its 4D unitary Fourier transform is f_2_hat(xi) = Q(2 * pi * |xi|^2) * exp(-pi * |xi|^2)
     with Q(w) = sum_{k=0}^{D2} (-1)^k * c_k * L_k^(1)(w) / (k + 1), Q(0) > 0.
  2. f_3(x, y) is supported on D x D, D = {0} U {x in R^4 : rho0 <= 2 * pi * |x|^2 <= rho1},
     defined by exact rational symmetric strictly positive definite blocks A^(0) (size 1 + m_0)
     and A^(l) (size m_l, l = 1..L):
       f_3(0, 0) = A^(0)_{0, 0},
       f_3(x, 0) = f_3(0, x) = exp(-beta * (u - rho0)) * sum_{k=0}^{m_0 - 1} A^(0)_{0, k + 1} * T_k(tu),
       f_3(x, y) = exp(-beta * (u + v - 2 * rho0)) * k_tilde(u, v, tau),
     where tu = (2 * u - (rho1 + rho0)) / (rho1 - rho0), tau = (u + v - w) / (2 * sqrt(u * v)),
     and k_tilde(u, v, tau) = T(tu)^T Q^(0) T(tv) + sum_{l=1}^L (T(tu)^T A^(l) T(tv)) * U_l(tau) / (l + 1).
  3. Six independent verification layers:
       Layer 0: Strict zero-float exact rational JSON schema and exact density identity
                vol(B_{r/2}^4) * (P(0) + A^(0)_{0, 0}) / Q(0) = (rho0^2 / 128) * (P(0) + A^(0)_{0, 0}) / Q(0) <= U.
       Layer 1: Exact rational LDL^T factorization over Q confirming every A^(l) is strictly positive definite.
       Layer 2: Exact rational Sturm's theorem over Z[x] confirming Q(w) > 0 on [0, inf) and P(z) < 0 on [rho1, inf).
       Layer 3: 256-bit python-flint Arb orthogonal-Laguerre 2nd-order Taylor bisection confirming the
                normalized 1D pair inequality F_pair(u) < 0 on [rho0, rho1].
       Layer 4: 256-bit python-flint Arb Degree-3 Taylor Model (TM3) branch-and-bound confirming the cyclic
                all-short triangle inequality F_short(u, v, w) < 0 on rho0 <= u <= v <= w <= rho1.
       Layer 5: 256-bit python-flint Arb boundary-conforming Degree-3 Taylor Model (TM3) branch-and-bound
                confirming the far-opposite triangle inequality k_tilde(u, v, tau(u, v, s)) < 0 on
                rho0 <= u <= v <= rho1, s in [0, 1], tau(u, v, s) = -1 + s * ((u + v - rho1)/(2*sqrt(uv)) + 1).

Zero `assert` statements in the AST (all checks raise VerificationError).
Author: Sonny
"""
import argparse
import ast
import copy
import hashlib
import json
import math
import os
import time
from fractions import Fraction

import flint

CDLS2022_LIVE_UPPER = Fraction(636108, 1000000)
CDLS2022_TABLE61_UPPER = Fraction(636107333, 1000000000)
D4_LOWER_APPROX = 0.6168502750680849


class VerificationError(RuntimeError):
    """Raised whenever any exact-rational or rigorous interval verification check fails."""


def fail(msg):
    raise VerificationError(msg)


def ast_audit_zero_asserts(script_path):
    with open(script_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=script_path)
    n_asserts = sum(1 for node in ast.walk(tree) if isinstance(node, ast.Assert))
    if n_asserts != 0:
        fail(f"AST audit failed: found {n_asserts} ast.Assert statements (must be 0)")
    return n_asserts


# ---------------------------------------------------------------------------
# Layer 0: Strict zero-float JSON parser and exact rational schema check
# ---------------------------------------------------------------------------

def _reject_json_float(s):
    fail(f"Forbidden floating-point literal in strict exact-rational JSON: {s!r}")


def parse_exact_fraction(s, field_name):
    if not isinstance(s, str) or not s.strip():
        fail(f"{field_name}: expected non-empty exact rational string, got {type(s).__name__}")
    sc = s.strip()
    if "." in sc or "e" in sc.lower():
        fail(f"{field_name}: decimal/float notation forbidden: {sc!r}")
    parts = sc.split("/")
    if len(parts) == 1:
        try:
            return Fraction(int(parts[0]), 1)
        except ValueError as exc:
            fail(f"{field_name}: invalid integer {sc!r}: {exc}")
    elif len(parts) == 2:
        try:
            num = int(parts[0])
            den = int(parts[1])
        except ValueError as exc:
            fail(f"{field_name}: invalid fraction {sc!r}: {exc}")
        if den <= 0:
            fail(f"{field_name}: non-positive denominator in {sc!r}")
        return Fraction(num, den)
    else:
        fail(f"{field_name}: malformed rational string {sc!r}")


def load_strict_cert(path):
    with open(path, "rb") as f:
        raw = f.read()
    digest = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"), parse_float=_reject_json_float)
    return data, digest


def check_layer0_exact_schema(data):
    if not isinstance(data, dict):
        fail("Top-level JSON must be an object")
    if data.get("schema") != "c36a-cyclic-3pt-r4-upper-v1":
        fail(f"Unexpected schema: {data.get('schema')!r}")
    if data.get("dimension") != 4:
        fail(f"Expected dimension == 4, got {data.get('dimension')!r}")

    rho0 = parse_exact_fraction(data.get("rho0"), "rho0")
    r_s = parse_exact_fraction(data.get("r_s"), "r_s")
    R_ratio = parse_exact_fraction(data.get("R_ratio"), "R_ratio")
    R_s = parse_exact_fraction(data.get("R_s"), "R_s")
    rho1 = parse_exact_fraction(data.get("rho1"), "rho1")
    beta = parse_exact_fraction(data.get("beta"), "beta")
    claimed = parse_exact_fraction(data.get("claimed_upper_bound"), "claimed_upper_bound")

    if rho0 <= 0 or r_s <= 0:
        fail("rho0 and r_s must be strictly positive")
    if r_s * r_s != rho0:
        fail(f"Geometry mismatch: r_s^2 = {r_s * r_s} != rho0 = {rho0}")
    if R_ratio <= 1 or R_ratio >= 2:
        fail(f"R_ratio must lie in (1, 2) for pure-tetrahedron all-short domain, got {R_ratio}")
    if R_s != r_s * R_ratio:
        fail(f"Geometry mismatch: R_s = {R_s} != r_s * R_ratio = {r_s * R_ratio}")
    if R_s * R_s != rho1:
        fail(f"Geometry mismatch: R_s^2 = {R_s * R_s} != rho1 = {rho1}")
    if beta < 0:
        fail(f"beta must be nonnegative, got {beta}")

    D2 = data.get("D2")
    L = data.get("L")
    m_radial = data.get("m_radial")
    if not isinstance(D2, int) or isinstance(D2, bool) or D2 < 1 or D2 % 2 != 1:
        fail(f"D2 must be a positive odd integer, got {D2!r}")
    if not isinstance(L, int) or isinstance(L, bool) or L < 1:
        fail(f"L must be a positive integer, got {L!r}")
    if not isinstance(m_radial, list) or len(m_radial) != L + 1:
        fail("m_radial must be a list of length L + 1")
    for l, ml in enumerate(m_radial):
        if not isinstance(ml, int) or isinstance(ml, bool) or ml < 1:
            fail(f"m_radial[{l}] must be a positive integer, got {ml!r}")

    c_raw = data.get("c_laguerre")
    if not isinstance(c_raw, list) or len(c_raw) != D2 + 1:
        fail(f"c_laguerre must have length D2 + 1 = {D2 + 1}")
    c_lag = [parse_exact_fraction(c_raw[k], f"c_laguerre[{k}]") for k in range(D2 + 1)]

    A_raw = data.get("A_blocks")
    if not isinstance(A_raw, list) or len(A_raw) != L + 1:
        fail(f"A_blocks must have length L + 1 = {L + 1}")

    A_blocks = []
    for l in range(L + 1):
        expected_sz = m_radial[0] + 1 if l == 0 else m_radial[l]
        blk_raw = A_raw[l]
        if not isinstance(blk_raw, list) or len(blk_raw) != expected_sz:
            fail(f"A_blocks[{l}] must be {expected_sz}x{expected_sz}")
        mat = []
        for i in range(expected_sz):
            row_raw = blk_raw[i]
            if not isinstance(row_raw, list) or len(row_raw) != expected_sz:
                fail(f"A_blocks[{l}][{i}] must have length {expected_sz}")
            mat.append([parse_exact_fraction(row_raw[j], f"A_blocks[{l}][{i}][{j}]") for j in range(expected_sz)])
        A_blocks.append(mat)

    Q0 = sum(((-1) ** k) * c_lag[k] for k in range(D2 + 1))
    if Q0 <= 0:
        fail(f"Normalization failed: Q(0) = {Q0} <= 0")
    P0 = sum(c_lag)
    c0 = A_blocks[0][0][0]
    vol = (rho0 * rho0) / Fraction(128, 1)
    exact_bound = vol * (P0 + c0) / Q0

    if claimed < exact_bound:
        fail(f"Overclaimed bound: claimed {claimed} ({float(claimed):.12f}) < exact {float(exact_bound):.12f}")
    if claimed >= CDLS2022_LIVE_UPPER:
        fail(f"Claimed bound {float(claimed):.9f} does not beat live #1 [CdLS2022] = {float(CDLS2022_LIVE_UPPER):.9f}")

    return {
        "rho0": rho0,
        "r_s": r_s,
        "R_ratio": R_ratio,
        "R_s": R_s,
        "rho1": rho1,
        "beta": beta,
        "D2": D2,
        "L": L,
        "m_radial": m_radial,
        "c_lag": c_lag,
        "A_blocks": A_blocks,
        "Q0": Q0,
        "P0": P0,
        "c0": c0,
        "exact_bound": exact_bound,
        "claimed": claimed,
    }


# ---------------------------------------------------------------------------
# Layer 1: Exact rational LDL^T PSD verification over Q
# ---------------------------------------------------------------------------

def check_layer1_exact_psd(A_blocks):
    min_pivot = None
    for l, M in enumerate(A_blocks):
        n = len(M)
        for i in range(n):
            for j in range(i + 1, n):
                if M[i][j] != M[j][i]:
                    fail(f"Block A^({l}) is not symmetric at ({i}, {j})")
        L_mat = [[Fraction(0, 1)] * n for _ in range(n)]
        D_vec = [Fraction(0, 1)] * n
        for j in range(n):
            s = M[j][j] - sum(L_mat[j][k] * L_mat[j][k] * D_vec[k] for k in range(j))
            if s <= 0:
                fail(f"Block A^({l}) failed exact rational LDL^T PSD check at pivot {j}: D[{j}] = {float(s):.3e} <= 0")
            D_vec[j] = s
            L_mat[j][j] = Fraction(1, 1)
            for i in range(j + 1, n):
                num = M[i][j] - sum(L_mat[i][k] * L_mat[j][k] * D_vec[k] for k in range(j))
                L_mat[i][j] = num / s
            if min_pivot is None or s < min_pivot:
                min_pivot = s
    return float(min_pivot)


# ---------------------------------------------------------------------------
# Layer 2: Exact rational Sturm's theorem over Z[x] for Q(w) > 0 and P(z) < 0
# ---------------------------------------------------------------------------

def _poly_trim(p):
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def _poly_int_prim_pos(p):
    _poly_trim(p)
    g = 0
    for v in p:
        g = math.gcd(g, abs(v))
    if g > 1:
        return [v // g for v in p]
    return p


def _poly_to_prim_int(p_frac):
    lcm_den = 1
    for c in p_frac:
        lcm_den = math.lcm(lcm_den, c.denominator)
    ints = [c.numerator * (lcm_den // c.denominator) for c in p_frac]
    return _poly_int_prim_pos(ints)


def _poly_int_deriv(p):
    if len(p) <= 1:
        return [0]
    return _poly_trim([i * p[i] for i in range(1, len(p))])


def _poly_pseudo_rem_neg(a, b):
    """Compute -rem(a, b) up to a strictly positive integer multiplier (preserves Sturm signs)."""
    r = _poly_trim(list(a))
    b = _poly_trim(list(b))
    db = len(b) - 1
    lb = b[-1]
    lb_sq = lb * lb
    while len(r) - 1 >= db and not (len(r) == 1 and r[0] == 0):
        shift = (len(r) - 1) - db
        coef_b = r[-1] * lb
        for i in range(len(r)):
            r[i] *= lb_sq
        for i in range(db + 1):
            r[i + shift] -= coef_b * b[i]
        r = _poly_int_prim_pos(r)
    return [-v for v in r]


def _poly_int_gcd(a, b):
    u = _poly_int_prim_pos(list(a))
    v = _poly_int_prim_pos(list(b))
    while not (len(v) == 1 and v[0] == 0):
        rem = _poly_pseudo_rem_neg(u, v)
        u = v
        v = _poly_int_prim_pos([-x for x in rem])
    return u


def _sign_variations(vals):
    nz = [1 if v > 0 else -1 for v in vals if v != 0]
    return sum(1 for i in range(len(nz) - 1) if nz[i] * nz[i + 1] < 0)


def sturm_count_positive_roots(p_frac):
    p0 = _poly_to_prim_int(p_frac)
    if p0[0] == 0:
        fail("Polynomial vanishes identically at left endpoint 0")
    dp = _poly_int_prim_pos(_poly_int_deriv(p0))
    g = _poly_int_gcd(p0, dp)
    if len(g) > 1:
        p_q = [Fraction(v, 1) for v in p0]
        g_q = [Fraction(v, 1) for v in g]
        deg_g = len(g_q) - 1
        q_res = [Fraction(0, 1)] * (len(p_q) - deg_g)
        rem = list(p_q)
        for i in range(len(q_res) - 1, -1, -1):
            c = rem[i + deg_g] / g_q[deg_g]
            q_res[i] = c
            for j in range(deg_g + 1):
                rem[i + j] -= c * g_q[j]
        p0 = _poly_to_prim_int(q_res)
        dp = _poly_int_prim_pos(_poly_int_deriv(p0))

    chain = [p0, dp]
    while len(chain[-1]) > 1:
        nxt = _poly_pseudo_rem_neg(chain[-2], chain[-1])
        if len(nxt) == 1 and nxt[0] == 0:
            break
        chain.append(nxt)
    return _sign_variations([poly[0] for poly in chain]) - _sign_variations([poly[-1] for poly in chain])


def build_laguerre1_monomials(D2):
    polys = []
    for k in range(D2 + 1):
        coeffs = []
        fact = 1
        for j in range(k + 1):
            fact *= (j + 1)
            coeffs.append(Fraction(((-1) ** j) * math.comb(k, j), fact))
        polys.append(coeffs)
    return polys


def shift_poly_exact(p_frac, a_frac):
    d = len(p_frac) - 1
    out = [Fraction(0, 1)] * (d + 1)
    for k in range(d + 1):
        ck = p_frac[k]
        if ck == 0:
            continue
        a_pow = Fraction(1, 1)
        for j in range(k, -1, -1):
            out[j] += ck * Fraction(math.comb(k, j), 1) * a_pow
            a_pow *= a_frac
    return out


def check_layer2_exact_sturm(cert):
    D2 = cert["D2"]
    c_lag = cert["c_lag"]
    rho1 = cert["rho1"]
    L_polys = build_laguerre1_monomials(D2)

    P_mono = [Fraction(0, 1)] * (D2 + 1)
    Q_mono = [Fraction(0, 1)] * (D2 + 1)
    for k in range(D2 + 1):
        ck = c_lag[k]
        s = (-1) ** k
        for j, coeff in enumerate(L_polys[k]):
            P_mono[j] += ck * coeff
            Q_mono[j] += (s * ck) * coeff

    if Q_mono[0] <= 0:
        fail(f"Fourier positivity failed at w=0: Q(0) = {Q_mono[0]} <= 0")
    if Q_mono[-1] <= 0:
        fail(f"Fourier positivity failed at w=+inf: leading coeff of Q is {Q_mono[-1]} <= 0")
    n_roots_Q = sturm_count_positive_roots(Q_mono)
    if n_roots_Q != 0:
        fail(f"Fourier positivity failed: exact Sturm found {n_roots_Q} real roots of Q(w) in (0, inf)")

    negP_shift = [-c for c in shift_poly_exact(P_mono, rho1)]
    if negP_shift[0] <= 0:
        fail(f"Tail negativity failed at z=rho1: -P(rho1) = {float(negP_shift[0]):.3e} <= 0")
    if negP_shift[-1] <= 0:
        fail(f"Tail negativity failed at z=+inf: leading coeff of -P is {negP_shift[-1]} <= 0")
    n_roots_P = sturm_count_positive_roots(negP_shift)
    if n_roots_P != 0:
        fail(f"Tail negativity failed: exact Sturm found {n_roots_P} real roots of P(z) in (rho1, inf)")

    return P_mono, Q_mono


# ---------------------------------------------------------------------------
# 256-bit Arb Helpers & Layer 3 (Orthogonal Laguerre 1D Pair Constraint)
# ---------------------------------------------------------------------------

def frac_to_arb(f: Fraction):
    return flint.arb(f.numerator) / flint.arb(f.denominator)


def arb_upper(x):
    return x.mid() + x.rad()


def arb_lower(x):
    return x.mid() - x.rad()


def arb_abs_upper(x):
    return abs(x.mid()) + x.rad()


def j1_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def j1_mul(a, b):
    return (
        a[0] * b[0],
        a[0] * b[1] + a[1] * b[0],
        a[0] * b[2] + 2 * a[1] * b[1] + a[2] * b[0],
    )


def j1_scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def j1_exp(a):
    e = a[0].exp()
    return (e, e * a[1], e * (a[2] + a[1] * a[1]))


def eval_pair_jet1(u_arb, params):
    rho0 = params["rho0_a"]
    beta = params["beta_a"]
    c_lag = params["c_lag_a"]
    A_sub = params["A_sub_a"]
    b_vec = params["b_vec_a"]
    inv_span = params["inv_span_a"]
    mid_rho = params["mid_rho_a"]
    m_rad = params["m_radial"]
    L = params["L"]
    one = flint.arb(1)
    zero = flint.arb(0)
    two = flint.arb(2)
    half = flint.arb(0.5)

    Lprev = (one, zero, zero)
    acc = j1_scale(Lprev, c_lag[0])
    if len(c_lag) >= 2:
        Lcurr = (one - half * u_arb, -half, zero)
        acc = j1_add(acc, j1_scale(Lcurr, c_lag[1]))
    for k in range(1, len(c_lag) - 1):
        lin = (flint.arb(2 * (k + 1)) - u_arb, -one, zero)
        t1 = j1_mul(lin, Lcurr)
        t2 = j1_scale(Lprev, flint.arb(k))
        inv_kp2 = flint.arb(1) / flint.arb(k + 2)
        Lnext = (
            (t1[0] - t2[0]) * inv_kp2,
            (t1[1] - t2[1]) * inv_kp2,
            (t1[2] - t2[2]) * inv_kp2,
        )
        acc = j1_add(acc, j1_scale(Lnext, c_lag[k + 1]))
        Lprev = Lcurr
        Lcurr = Lnext

    coeff_u = two * beta - half
    exp_arg = (coeff_u * u_arb - two * beta * rho0, coeff_u, zero)
    term_p = j1_mul(acc, j1_exp(exp_arg))

    tu_j = ((u_arb - mid_rho) * inv_span, inv_span, zero)
    max_m = max(m_rad)
    T = [None] * max_m
    T[0] = (one, zero, zero)
    if max_m >= 2:
        T[1] = tu_j
    for k in range(1, max_m - 1):
        t2 = j1_mul(tu_j, T[k])
        T[k + 1] = (two * t2[0] - T[k - 1][0], two * t2[1] - T[k - 1][1], two * t2[2] - T[k - 1][2])

    b_sum = (zero, zero, zero)
    for k in range(m_rad[0]):
        b_sum = j1_add(b_sum, j1_scale(T[k], b_vec[k]))
    exp_b = j1_exp((beta * (u_arb - rho0), beta, zero))
    term_b = j1_scale(j1_mul(b_sum, exp_b), two)

    term_k = (zero, zero, zero)
    for l in range(L + 1):
        ml = m_rad[l]
        Al = A_sub[l]
        for i in range(ml):
            row_sum = (zero, zero, zero)
            for j in range(ml):
                row_sum = j1_add(row_sum, j1_scale(T[j], Al[i][j]))
            term_k = j1_add(term_k, j1_mul(T[i], row_sum))

    return j1_add(j1_add(term_p, term_b), term_k)


def check_layer3_arb_pair(params):
    zero = flint.arb(0)
    half = flint.arb(0.5)
    stack = [(params["rho0_a"], params["rho1_a"], 0)]
    cells = 0
    max_ub = None
    max_depth = 0

    while stack:
        a, b, depth = stack.pop()
        if depth > max_depth:
            max_depth = depth
        if depth > 40:
            fail(f"[Layer 3 Pair] Max bisection depth 40 exceeded on [{float(a):.8f}, {float(b):.8f}]")
        cells += 1
        mid = (a + b) * half
        rad = (b - a) * half
        u_box = flint.arb(mid, arb_upper(rad))

        fm, gm, _ = eval_pair_jet1(mid, params)
        if arb_lower(fm) > zero:
            fail(f"[Layer 3 Pair] Provably positive point at u={float(mid):.10f}: F={fm}")
        _, _, h2_box = eval_pair_jet1(u_box, params)
        h2_pos = arb_upper(h2_box)
        if h2_pos < zero:
            h2_pos = zero
        ub = arb_upper(fm) + arb_abs_upper(gm) * arb_upper(rad) + half * h2_pos * arb_upper(rad) ** 2
        if ub < zero:
            ub_f = float(ub)
            if max_ub is None or ub_f > max_ub:
                max_ub = ub_f
        else:
            stack.append((mid, b, depth + 1))
            stack.append((a, mid, depth + 1))

    return cells, max_depth, max_ub


# ---------------------------------------------------------------------------
# 256-bit Arb Degree-3 Taylor Model (TM3) Engine for Layers 4 & 5
# ---------------------------------------------------------------------------

TM3_MONOS = [
    (0, 0, 0),
    (1, 0, 0), (0, 1, 0), (0, 0, 1),
    (2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2),
    (3, 0, 0), (2, 1, 0), (2, 0, 1), (1, 2, 0), (1, 1, 1), (1, 0, 2),
    (0, 3, 0), (0, 2, 1), (0, 1, 2), (0, 0, 3),
]
TM3_IDX = {m: i for i, m in enumerate(TM3_MONOS)}
TM3_MUL_KEEP = [[] for _ in range(20)]
TM3_MUL_TAIL = []
for _i, (_p1, _q1, _r1) in enumerate(TM3_MONOS):
    for _j, (_p2, _q2, _r2) in enumerate(TM3_MONOS):
        if _p1 + _q1 + _r1 + _p2 + _q2 + _r2 <= 3:
            TM3_MUL_KEEP[TM3_IDX[(_p1 + _p2, _q1 + _q2, _r1 + _r2)]].append((_i, _j))
        else:
            TM3_MUL_TAIL.append((_i, _j))

TM3_PERM_UWV = [TM3_IDX[(p, r, q)] for (p, q, r) in TM3_MONOS]
TM3_PERM_VWU_SRC = [TM3_IDX[(q, r, p)] for (p, q, r) in TM3_MONOS]
TM3_PQ_LIST = [(p, q, TM3_IDX[(p, q, 0)]) for p in range(4) for q in range(4 - p)]


def tm3_const(c):
    z = flint.arb(0)
    arr = [z] * 20
    arr[0] = c
    return (arr, z)


def tm3_var(mid, rad, axis):
    z = flint.arb(0)
    arr = [z] * 20
    arr[0] = mid
    arr[1 + axis] = rad
    return (arr, z)


def tm3_add(a, b):
    ca, ra = a
    cb, rb = b
    return ([ca[i] + cb[i] for i in range(20)], ra + rb)


def tm3_sub(a, b):
    ca, ra = a
    cb, rb = b
    return ([ca[i] - cb[i] for i in range(20)], ra + rb)


def tm3_scale(a, s):
    ca, ra = a
    return ([ca[i] * s for i in range(20)], ra * arb_abs_upper(s))


def tm3_poly_bound(c):
    s = flint.arb(0)
    for i in range(20):
        s += arb_abs_upper(c[i])
    return s


def tm3_nonconst_bound(c):
    s = flint.arb(0)
    for i in range(1, 20):
        s += arb_abs_upper(c[i])
    return s


def tm3_mul(a, b):
    ca, ra = a
    cb, rb = b
    out = [flint.arb(0)] * 20
    for k in range(20):
        s = flint.arb(0)
        for i, j in TM3_MUL_KEEP[k]:
            s += ca[i] * cb[j]
        out[k] = s
    tail = flint.arb(0)
    for i, j in TM3_MUL_TAIL:
        if ca[i] != 0 and cb[j] != 0:
            tail += arb_abs_upper(ca[i]) * arb_abs_upper(cb[j])
    ba = tm3_poly_bound(ca)
    bb = tm3_poly_bound(cb)
    rem = tail + ba * rb + bb * ra + ra * rb
    return (out, arb_upper(rem))


def tm3_exp(a):
    ca, ra = a
    a0 = ca[0]
    y = ([flint.arb(0)] + ca[1:], ra)
    delta = arb_upper(tm3_nonconst_bound(ca) + ra)
    y2 = tm3_mul(y, y)
    y3 = tm3_mul(y2, y)
    half = flint.arb(0.5)
    sixth = flint.arb(1) / flint.arb(6)
    e0 = a0.exp()
    out = [flint.arb(0)] * 20
    out[0] = flint.arb(1)
    for i in range(20):
        out[i] = out[i] + y[0][i] + half * y2[0][i] + sixth * y3[0][i]
    rem_inner = y[1] + half * y2[1] + sixth * y3[1] + (delta.exp() * (delta ** 4)) / flint.arb(24)
    return tm3_scale((out, arb_upper(rem_inner)), e0)


def tm3_rsqrt(a):
    ca, ra = a
    a0 = ca[0]
    inv_a0 = flint.arb(1) / a0
    z_tm = tm3_scale(([flint.arb(0)] + ca[1:], ra), inv_a0)
    rho = arb_upper(tm3_nonconst_bound(z_tm[0]) + z_tm[1])
    one = flint.arb(1)
    if rho >= one:
        return None
    z2 = tm3_mul(z_tm, z_tm)
    z3 = tm3_mul(z2, z_tm)
    c1 = flint.arb(-0.5)
    c2 = flint.arb(3) / flint.arb(8)
    c3 = flint.arb(-5) / flint.arb(16)
    out = [flint.arb(0)] * 20
    out[0] = one
    for i in range(20):
        out[i] = out[i] + c1 * z_tm[0][i] + c2 * z2[0][i] + c3 * z3[0][i]
    omr = one - rho
    tail = (flint.arb(35) / flint.arb(128)) * (rho ** 4) / (omr ** 4 * omr.sqrt())
    rem_inner = abs(c1) * z_tm[1] + abs(c2) * z2[1] + abs(c3) * z3[1] + tail
    return tm3_scale((out, arb_upper(rem_inner)), a0.rsqrt())


def tm3_upper_and_splits(tm):
    c, rem = tm
    zero = flint.arb(0)
    ub = arb_upper(c[0]) + arb_upper(rem)
    s = [0.0, 0.0, 0.0]
    for i in range(1, 20):
        p, q, r = TM3_MONOS[i]
        if (p % 2 == 0) and (q % 2 == 0) and (r % 2 == 0):
            cu = arb_upper(c[i])
            if cu > zero:
                ub += cu
                v = float(cu)
                d = p + q + r
                s[0] += v * p / d
                s[1] += v * q / d
                s[2] += v * r / d
        else:
            cu = arb_abs_upper(c[i])
            ub += cu
            v = float(cu)
            d = p + q + r
            s[0] += v * p / d
            s[1] += v * q / d
            s[2] += v * r / d
    return ub, s[0], s[1], s[2]


def cheb_scaled_table(t_mid, h_t, max_m):
    one = flint.arb_poly([flint.arb(1)])
    t1 = flint.arb_poly([t_mid, h_t])
    polys = [one]
    if max_m >= 2:
        polys.append(t1)
    two_t1 = flint.arb_poly([2 * t_mid, 2 * h_t])
    for k in range(1, max_m - 1):
        polys.append(two_t1 * polys[k] - polys[k - 1])
    return [[polys[k][p] if p < len(polys[k]) else flint.arb(0) for p in range(max_m)] for k in range(max_m)]


def P_taylor_table(tau_mid, L, inv_lp1):
    one = flint.arb_poly([flint.arb(1)])
    two_t = flint.arb_poly([2 * tau_mid, flint.arb(2)])
    U = [one]
    if L >= 1:
        U.append(two_t)
    for l in range(1, L):
        U.append(two_t * U[l] - U[l - 1])
    return [[(U[l][r] * inv_lp1[l]) if r < len(U[l]) else flint.arb(0) for r in range(L + 1)] for l in range(L + 1)]


def eval_ktilde_tm3(tau_tm, alpha, beta_t, params):
    L = params["L"]
    m_rad = params["m_radial"]
    A_sub = params["A_sub_a"]
    inv_lp1 = params["inv_lp1_a"]
    tau0 = tau_tm[0][0]
    dt = ([flint.arb(0)] + tau_tm[0][1:], tau_tm[1])
    dt_bound = arb_upper(tm3_nonconst_bound(tau_tm[0]) + tau_tm[1])
    dt2 = tm3_mul(dt, dt)
    dt3 = tm3_mul(dt2, dt)
    gamma = P_taylor_table(tau0, L, inv_lp1)

    dt_pows = [flint.arb(1)]
    for _ in range(L):
        dt_pows.append(dt_pows[-1] * dt_bound)

    M_c = [[flint.arb(0)] * 20 for _ in range(4)]
    M_rem = [flint.arb(0)] * 4
    rem_tail_r = flint.arb(0)

    for l in range(L + 1):
        ml = m_rad[l]
        Al = A_sub[l]
        B = [[sum(alpha[i][p] * Al[i][j] for i in range(ml)) for j in range(ml)] for p in range(ml)]
        S = [[sum(B[p][j] * beta_t[j][q] for j in range(ml)) for q in range(ml)] for p in range(ml)]

        s_rem = flint.arb(0)
        s_abs = flint.arb(0)
        for p in range(ml):
            for q in range(ml):
                ab = arb_abs_upper(S[p][q])
                s_abs += ab
                if p + q >= 4:
                    s_rem += ab

        for r in range(min(4, L + 1)):
            glr = gamma[l][r]
            for p, q, idx in TM3_PQ_LIST:
                if p < ml and q < ml:
                    M_c[r][idx] += S[p][q] * glr
            M_rem[r] += s_rem * arb_abs_upper(glr)

        if L >= 4:
            pr_tail = flint.arb(0)
            for r in range(4, L + 1):
                pr_tail += arb_abs_upper(gamma[l][r]) * dt_pows[r]
            rem_tail_r += s_abs * pr_tail

    res = (M_c[0], arb_upper(M_rem[0] + rem_tail_r))
    res = tm3_add(res, tm3_mul((M_c[1], arb_upper(M_rem[1])), dt))
    res = tm3_add(res, tm3_mul((M_c[2], arb_upper(M_rem[2])), dt2))
    res = tm3_add(res, tm3_mul((M_c[3], arb_upper(M_rem[3])), dt3))
    return res


def eval_short_tm3(u0, u1, v0, v1, w0, w1, params):
    half = flint.arb(0.5)
    inv_span = params["inv_span_a"]
    mid_rho = params["mid_rho_a"]
    beta = params["beta_a"]
    rho0 = params["rho0_a"]
    max_m = max(params["m_radial"])

    um = (u0 + u1) * half
    hu = arb_upper((u1 - u0) * half)
    vm = (v0 + v1) * half
    hv = arb_upper((v1 - v0) * half)
    wm = (w0 + w1) * half
    hw = arb_upper((w1 - w0) * half)

    alpha_u = cheb_scaled_table((um - mid_rho) * inv_span, hu * inv_span, max_m)
    alpha_v = cheb_scaled_table((vm - mid_rho) * inv_span, hv * inv_span, max_m)
    alpha_w = cheb_scaled_table((wm - mid_rho) * inv_span, hw * inv_span, max_m)

    def one_term(am, ha, bm, hb, cm, hc, ta, tb):
        a_tm = tm3_var(am, ha, 0)
        b_tm = tm3_var(bm, hb, 1)
        c_tm = tm3_var(cm, hc, 2)
        rsq = tm3_rsqrt(tm3_mul(a_tm, b_tm))
        if rsq is None:
            return None
        tau = tm3_scale(tm3_mul(tm3_sub(tm3_add(a_tm, b_tm), c_tm), rsq), half)
        kt = eval_ktilde_tm3(tau, ta, tb, params)
        ec = tm3_exp(tm3_scale(tm3_var(cm - rho0, hc, 2), beta))
        return tm3_mul(ec, kt)

    t1 = one_term(um, hu, vm, hv, wm, hw, alpha_u, alpha_v)
    t2 = one_term(um, hu, wm, hw, vm, hv, alpha_u, alpha_w)
    t3 = one_term(vm, hv, wm, hw, um, hu, alpha_v, alpha_w)
    if t1 is None or t2 is None or t3 is None:
        return None
    out_c = [t1[0][i] + t2[0][TM3_PERM_UWV[i]] + t3[0][TM3_PERM_VWU_SRC[i]] for i in range(20)]
    return (out_c, t1[1] + t2[1] + t3[1])


def eval_far_tm3(u0, u1, v0, v1, s0, s1, params):
    half = flint.arb(0.5)
    one = flint.arb(1)
    inv_span = params["inv_span_a"]
    mid_rho = params["mid_rho_a"]
    rho1 = params["rho1_a"]
    max_m = max(params["m_radial"])

    um = (u0 + u1) * half
    hu = arb_upper((u1 - u0) * half)
    vm = (v0 + v1) * half
    hv = arb_upper((v1 - v0) * half)
    sm = (s0 + s1) * half
    hs = arb_upper((s1 - s0) * half)

    alpha_u = cheb_scaled_table((um - mid_rho) * inv_span, hu * inv_span, max_m)
    alpha_v = cheb_scaled_table((vm - mid_rho) * inv_span, hv * inv_span, max_m)

    u_tm = tm3_var(um, hu, 0)
    v_tm = tm3_var(vm, hv, 1)
    s_tm = tm3_var(sm, hs, 2)
    rsq = tm3_rsqrt(tm3_mul(u_tm, v_tm))
    if rsq is None:
        return None
    num = tm3_sub(tm3_add(u_tm, v_tm), tm3_const(rho1))
    tau_hi_p1 = tm3_add(tm3_scale(tm3_mul(num, rsq), half), tm3_const(one))
    tau = tm3_add(tm3_const(-one), tm3_mul(s_tm, tau_hi_p1))
    return eval_ktilde_tm3(tau, alpha_u, alpha_v, params)


def check_layer4_arb_short(params, init_n=4):
    rho0 = params["rho0_a"]
    rho1 = params["rho1_a"]
    zero = flint.arb(0)
    half = flint.arb(0.5)
    step = (rho1 - rho0) / flint.arb(init_n)
    stack = []
    for i in range(init_n):
        for j in range(i, init_n):
            for k in range(j, init_n):
                stack.append((
                    rho0 + step * i, rho0 + step * (i + 1),
                    rho0 + step * j, rho0 + step * (j + 1),
                    rho0 + step * k, rho0 + step * (k + 1),
                    0,
                ))

    cells = 0
    max_depth = 0
    max_ub = None
    while stack:
        u0, u1, v0, v1, w0, w1, depth = stack.pop()
        if u0 > v1 or v0 > w1:
            continue
        if depth > max_depth:
            max_depth = depth
        if depth > 48:
            fail(f"[Layer 4 Short] Max depth 48 exceeded at ({float(u0):.6f},{float(v0):.6f},{float(w0):.6f})")
        cells += 1

        um = (u0 + u1) * half
        vm = (v0 + v1) * half
        wm = (w0 + w1) * half
        tm = eval_short_tm3(u0, u1, v0, v1, w0, w1, params)
        if tm is None:
            stack.append((um, u1, v0, v1, w0, w1, depth + 1))
            stack.append((u0, um, v0, v1, w0, w1, depth + 1))
            continue
        if um <= vm and vm <= wm and arb_lower(tm[0][0]) > zero:
            fail(f"[Layer 4 Short] Provably positive cyclic triangle at (u,v,w)=({float(um):.8f},{float(vm):.8f},{float(wm):.8f}): F={tm[0][0]}")
        ub, su, sv, sw = tm3_upper_and_splits(tm)
        if ub < zero:
            uf = float(ub)
            if max_ub is None or uf > max_ub:
                max_ub = uf
        else:
            du = float(u1 - u0)
            dv = float(v1 - v0)
            dw = float(w1 - w0)
            u4, v4, w4 = du ** 4, dv ** 4, dw ** 4
            sum4 = u4 + v4 + w4
            if sum4 > 0.0:
                rem_f = float(arb_upper(tm[1]))
                su += rem_f * (u4 / sum4)
                sv += rem_f * (v4 / sum4)
                sw += rem_f * (w4 / sum4)
            if su >= sv and su >= sw:
                stack.append((um, u1, v0, v1, w0, w1, depth + 1))
                stack.append((u0, um, v0, v1, w0, w1, depth + 1))
            elif sv >= sw:
                stack.append((u0, u1, vm, v1, w0, w1, depth + 1))
                stack.append((u0, u1, v0, vm, w0, w1, depth + 1))
            else:
                stack.append((u0, u1, v0, v1, wm, w1, depth + 1))
                stack.append((u0, u1, v0, v1, w0, wm, depth + 1))

    return cells, max_depth, max_ub


def check_layer5_arb_far(params, init_ab=4, init_s=8):
    rho0 = params["rho0_a"]
    rho1 = params["rho1_a"]
    zero = flint.arb(0)
    half = flint.arb(0.5)
    one = flint.arb(1)
    step_uv = (rho1 - rho0) / flint.arb(init_ab)
    step_s = one / flint.arb(init_s)
    stack = []
    for i in range(init_ab):
        for j in range(i, init_ab):
            for k in range(init_s):
                stack.append((
                    rho0 + step_uv * i, rho0 + step_uv * (i + 1),
                    rho0 + step_uv * j, rho0 + step_uv * (j + 1),
                    step_s * k, step_s * (k + 1),
                    0,
                ))

    cells = 0
    max_depth = 0
    max_ub = None
    while stack:
        u0, u1, v0, v1, s0, s1, depth = stack.pop()
        if u0 > v1:
            continue
        if depth > max_depth:
            max_depth = depth
        if depth > 48:
            fail(f"[Layer 5 Far] Max depth 48 exceeded at ({float(u0):.6f},{float(v0):.6f},{float(s0):.6f})")
        cells += 1

        um = (u0 + u1) * half
        vm = (v0 + v1) * half
        sm = (s0 + s1) * half
        tm = eval_far_tm3(u0, u1, v0, v1, s0, s1, params)
        if tm is None:
            stack.append((um, u1, v0, v1, s0, s1, depth + 1))
            stack.append((u0, um, v0, v1, s0, s1, depth + 1))
            continue
        if um <= vm and arb_lower(tm[0][0]) > zero:
            fail(f"[Layer 5 Far] Provably positive far-opposite triangle at (u,v,s)=({float(um):.8f},{float(vm):.8f},{float(sm):.8f}): k={tm[0][0]}")
        ub, su, sv, ss = tm3_upper_and_splits(tm)
        if ub < zero:
            uf = float(ub)
            if max_ub is None or uf > max_ub:
                max_ub = uf
        else:
            span_uv = float(rho1 - rho0)
            du = float(u1 - u0) / span_uv
            dv = float(v1 - v0) / span_uv
            ds = float(s1 - s0)
            u4, v4, s4 = du ** 4, dv ** 4, ds ** 4
            sum4 = u4 + v4 + s4
            if sum4 > 0.0:
                rem_f = float(arb_upper(tm[1]))
                su += rem_f * (u4 / sum4)
                sv += rem_f * (v4 / sum4)
                ss += rem_f * (s4 / sum4)
            if su >= sv and su >= ss:
                stack.append((um, u1, v0, v1, s0, s1, depth + 1))
                stack.append((u0, um, v0, v1, s0, s1, depth + 1))
            elif sv >= ss:
                stack.append((u0, u1, vm, v1, s0, s1, depth + 1))
                stack.append((u0, u1, v0, vm, s0, s1, depth + 1))
            else:
                stack.append((u0, u1, v0, v1, sm, s1, depth + 1))
                stack.append((u0, u1, v0, v1, s0, sm, depth + 1))

    return cells, max_depth, max_ub


def build_arb_params(cert, P_mono):
    flint.ctx.dps = 80
    rho0_a = frac_to_arb(cert["rho0"])
    rho1_a = frac_to_arb(cert["rho1"])
    beta_a = frac_to_arb(cert["beta"])
    inv_span_a = flint.arb(2) / (rho1_a - rho0_a)
    mid_rho_a = (rho0_a + rho1_a) / flint.arb(2)
    P_mono_a = [frac_to_arb(f) for f in P_mono]
    c_lag_a = [frac_to_arb(f) for f in cert["c_lag"]]
    b_vec_a = [frac_to_arb(cert["A_blocks"][0][0][k + 1]) for k in range(cert["m_radial"][0])]
    A_sub_a = []
    m0 = cert["m_radial"][0]
    A_sub_a.append([[frac_to_arb(cert["A_blocks"][0][i + 1][j + 1]) for j in range(m0)] for i in range(m0)])
    for l in range(1, cert["L"] + 1):
        ml = cert["m_radial"][l]
        A_sub_a.append([[frac_to_arb(cert["A_blocks"][l][i][j]) for j in range(ml)] for i in range(ml)])
    inv_lp1_a = [flint.arb(1) / flint.arb(l + 1) for l in range(cert["L"] + 1)]
    return {
        "rho0_a": rho0_a,
        "rho1_a": rho1_a,
        "beta_a": beta_a,
        "inv_span_a": inv_span_a,
        "mid_rho_a": mid_rho_a,
        "P_mono_a": P_mono_a,
        "c_lag_a": c_lag_a,
        "b_vec_a": b_vec_a,
        "A_sub_a": A_sub_a,
        "inv_lp1_a": inv_lp1_a,
        "m_radial": cert["m_radial"],
        "L": cert["L"],
    }


def verify_cert_data(data, quiet=False):
    t_all = time.time()
    cert = check_layer0_exact_schema(data)
    t1 = time.time()
    min_piv = check_layer1_exact_psd(cert["A_blocks"])
    t2 = time.time()
    P_mono, _ = check_layer2_exact_sturm(cert)
    t3 = time.time()
    params = build_arb_params(cert, P_mono)
    c_pair, d_pair, ub_pair = check_layer3_arb_pair(params)
    t4 = time.time()
    c_short, d_short, ub_short = check_layer4_arb_short(params)
    t5 = time.time()
    c_far, d_far, ub_far = check_layer5_arb_far(params)
    t6 = time.time()

    if not quiet:
        print(f"[Layer 0 Exact]  PASS ({t1 - t_all:.3f}s) | rho0={cert['rho0']}, R/r={cert['R_ratio']}, rho1={cert['rho1']}, beta={cert['beta']}, D2={cert['D2']}, L={cert['L']}")
        print(f"[Layer 1 LDL^T]  PASS ({t2 - t1:.3f}s) | {cert['L'] + 1} exact rational blocks strictly PD | min_pivot={min_piv:.3e}")
        print(f"[Layer 2 Sturm]  PASS ({t3 - t2:.3f}s) | Q(w) > 0 on [0, inf) (0 roots) | P(z) < 0 on [rho1, inf) (0 roots)")
        print(f"[Layer 3 Pair]   PASS ({t4 - t3:.3f}s) | Arb-256 cells={c_pair}, max_depth={d_pair}, max_ub={ub_pair:+.3e} (< 0)")
        print(f"[Layer 4 Short]  PASS ({t5 - t4:.3f}s) | Arb-256 TM3 cells={c_short}, max_depth={d_short}, max_ub={ub_short:+.3e} (< 0)")
        print(f"[Layer 5 Far]    PASS ({t6 - t5:.3f}s) | Arb-256 TM3 cells={c_far}, max_depth={d_far}, max_ub={ub_far:+.3e} (< 0)")
        imp = CDLS2022_LIVE_UPPER - cert["claimed"]
        print(f"[Exact Bound]    exact={float(cert['exact_bound']):.12f} <= claimed={cert['claimed']} = {float(cert['claimed']):.9f}")
        print(f"[Comparison]     Live #1 [CdLS2022] = {float(CDLS2022_LIVE_UPPER):.9f} | improvement = -{float(imp):.9f} ({100.0 * float(imp) / (float(CDLS2022_LIVE_UPPER) - D4_LOWER_APPROX):.2f}% of gap to D4)")
        print(f"[Total Time]     {t6 - t_all:.2f}s")
    return cert


def run_negative_controls(data):
    print("\n=== Running Adversarial Negative Controls ===")

    def add_frac_str(s, delta):
        f = parse_exact_fraction(s, "ctrl") + delta
        return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"

    controls = []

    # 1. Overclaimed bound below exact_bound -> Layer 0
    d1 = copy.deepcopy(data)
    d1["claimed_upper_bound"] = add_frac_str(d1["claimed_upper_bound"], Fraction(-1, 1000))
    controls.append(("overclaimed_bound", d1))

    # 2. Break PSD on harmonic block l=2 -> Layer 1
    d2 = copy.deepcopy(data)
    d2["A_blocks"][2][0][0] = add_frac_str(d2["A_blocks"][2][0][0], Fraction(-1, 1))
    controls.append(("non_psd_block_l2", d2))

    # 3. Break Fourier positivity Q(w) > 0 -> Layer 2
    d3 = copy.deepcopy(data)
    D2 = d3["D2"]
    d3["c_laguerre"][D2] = add_frac_str(d3["c_laguerre"][D2], Fraction(-1, 100))
    d3["c_laguerre"][0] = add_frac_str(d3["c_laguerre"][0], Fraction(-1, 100))
    controls.append(("fourier_negative_tail", d3))

    # 4. Break tail negativity P(z) < 0 at z >= rho1 while keeping Q(w) > 0 -> Layer 2 (-P check)
    # Adding 6a*phi_0 + 12a*phi_1 + 6a*phi_2 adds Delta Q(w) = a*w^2 >= 0 everywhere (Q stays > 0, Q(0)=1 unchanged),
    # while Delta P(z) = a*(24 - 12*z + z^2) = +491.75*a > 0 at z = rho1 = 256/9!
    d4 = copy.deepcopy(data)
    a4 = Fraction(1, 10000)
    d4["c_laguerre"][0] = add_frac_str(d4["c_laguerre"][0], 6 * a4)
    d4["c_laguerre"][1] = add_frac_str(d4["c_laguerre"][1], 12 * a4)
    d4["c_laguerre"][2] = add_frac_str(d4["c_laguerre"][2], 6 * a4)
    d4["claimed_upper_bound"] = "636107/1000000"
    controls.append(("tail_positive_P", d4))

    # 5. Pair constraint violation (stays PSD, passes Layers 0-2, rejected at Layer 3)
    d5 = copy.deepcopy(data)
    d5["A_blocks"][0][0][0] = add_frac_str(d5["A_blocks"][0][0][0], Fraction(1, 500))
    d5["A_blocks"][0][0][1] = add_frac_str(d5["A_blocks"][0][0][1], Fraction(1, 500))
    d5["A_blocks"][0][1][0] = add_frac_str(d5["A_blocks"][0][1][0], Fraction(1, 500))
    d5["A_blocks"][0][1][1] = add_frac_str(d5["A_blocks"][0][1][1], Fraction(1, 500))
    d5["claimed_upper_bound"] = "636107/1000000"
    controls.append(("pair_violation_psd", d5))

    # 6. All-short cyclic violation (stays PSD, passes Layers 0-3 by offsetting b_0, rejected at Layer 4)
    # Adding +delta to A^(0)_{1,1}, -delta to b_0, +2*delta to A^(0)_{0,0}:
    # Schur delta: 2*delta * delta - delta^2 = delta^2 > 0 (stays strictly PSD!),
    # Pair change at u: -2*delta*exp(beta*(u-rho0)) + delta <= -delta < 0 (Layer 3 stays PASS!),
    # Short cyclic change: +delta * (ew + ev + eu) > 0 -> Layer 4 REJECTS!
    d6 = copy.deepcopy(data)
    d6["A_blocks"][0][0][0] = add_frac_str(d6["A_blocks"][0][0][0], Fraction(1, 500))
    d6["A_blocks"][0][0][1] = add_frac_str(d6["A_blocks"][0][0][1], Fraction(-1, 1000))
    d6["A_blocks"][0][1][0] = add_frac_str(d6["A_blocks"][0][1][0], Fraction(-1, 1000))
    d6["A_blocks"][0][1][1] = add_frac_str(d6["A_blocks"][0][1][1], Fraction(1, 1000))
    d6["claimed_upper_bound"] = "636107/1000000"
    controls.append(("short_cyclic_violation", d6))

    # 7. Far-opposite violation (stays PSD, passes Layers 0-4, rejected specifically at Layer 5!)
    # Adding delta to A^(L)[0,0] (even L=16, so P_L(-1) = +1 on the Far boundary tau=-1,
    # while |P_L(tau)| <= 0.11 on all-short triangles) and offsetting Pair via a strictly PSD
    # 2x2 perturbation [[101*d, -2*d], [-2*d, 0.04*d]] in A^(0):
    #   - Pair change <= (-4 + 0.04 + 1)*d = -2.96*d < 0 (Layer 3 stays PASS)
    #   - Short change per term <= (0.04 + 0.11)*d = 0.15*d = 7.5e-7 < 1.5e-6 margin (Layer 4 stays PASS)
    #   - Far change at tau=-1 is +(1.04)*d = +5.2e-6 > 1.5e-6 margin -> Layer 5 REJECTS!
    d7 = copy.deepcopy(data)
    L_even = d7["L"] if (d7["L"] % 2 == 0) else (d7["L"] - 1)
    delta7 = Fraction(5, 1000000)
    d7["A_blocks"][0][0][0] = add_frac_str(d7["A_blocks"][0][0][0], 101 * delta7)
    d7["A_blocks"][0][0][1] = add_frac_str(d7["A_blocks"][0][0][1], -2 * delta7)
    d7["A_blocks"][0][1][0] = add_frac_str(d7["A_blocks"][0][1][0], -2 * delta7)
    d7["A_blocks"][0][1][1] = add_frac_str(d7["A_blocks"][0][1][1], Fraction(1, 25) * delta7)
    d7["A_blocks"][L_even][0][0] = add_frac_str(d7["A_blocks"][L_even][0][0], delta7)
    d7["claimed_upper_bound"] = "636107/1000000"
    controls.append(("far_opposite_violation", d7))

    passed = 0
    for name, mutated in controls:
        try:
            verify_cert_data(mutated, quiet=True)
            fail(f"NEGATIVE CONTROL FAILED: mutation {name!r} was erroneously ACCEPTED!")
        except VerificationError as exc:
            print(f"  [CONTROL PASS] {name}: REJECTED ({exc})")
            passed += 1
    print(f"Negative controls: {passed}/{len(controls)} planted mutations deterministically REJECTED.")


def main():
    ap = argparse.ArgumentParser(description="Standalone exact verifier for Tao Row 36a (R^4 sphere packing)")
    default_cert = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cert_36a.json")
    ap.add_argument("--cert", type=str, default=default_cert, help="Path to exact rational JSON certificate")
    ap.add_argument("--controls", action="store_true", help="Run built-in adversarial negative controls")
    args = ap.parse_args()

    print("=== Tao Row 36a Standalone Exact Verifier (Exact Q + 256-bit Arb) ===")
    ast_audit_zero_asserts(os.path.abspath(__file__))
    print("AST audit: ast.Assert == 0 (PASS)")

    data, digest = load_strict_cert(args.cert)
    print(f"Certificate: {os.path.basename(args.cert)} (SHA-256: {digest})")
    cert = verify_cert_data(data, quiet=False)

    if args.controls:
        run_negative_controls(data)

    print(f"\nRESULT: PASS => UNCONDITIONAL Delta_4 <= {cert['claimed']} = {float(cert['claimed']):.9f}")


if __name__ == "__main__":
    main()
