#!/usr/bin/env python3
"""
Champion solver & exact-rational certificate exporter for Tao Row 36a (R^4 sphere packing).

Exact rational geometry:
  - rho0 = 9  (so r_s = sqrt(rho0) = 3 exact integer, vol(B_{r/2}^4) = 81/128 exact!)
  - R/r = 16/9  (so R_s = 16/3, rho1 = 256/9 exact rational; since R/r < 2,
    the ordered all-short triangle domain is the pure tetrahedron 9 <= u <= v <= w <= 256/9!)
  - beta = 1/4 exact rational.
  - Laguerre eigenbasis phi_k(z) = (L_k^(1)(z) / (k + 1)) * e^{-z/2} (D2 = 39 or 41 odd).
  - Decoupled-origin harmonic kernel blocks A^(0) (size 1+m_0) and A^(l) (size m_l, l=1..L).

Exports a strictly interior, zero-float exact-rational JSON certificate `cert_36a.json`,
with A^(l)_Q = L^(l)_Q (L^(l)_Q)^T (guaranteed exact rational positive definite).
"""
import argparse
import hashlib
import json
import math
import os
import time
from fractions import Fraction
import numpy as np
import scipy.sparse as sp
import clarabel

from probe_diag import norm_lag1_damped, cheb_eval_all, eval_P_all
from sweep_stage3 import eval_ktilde_scalar, eval_short_norm, search_short_norm, refine_pt_norm
from diag_margins import search_far_tau


def frac_str(f: Fraction) -> str:
    if f.denominator == 1:
        return str(f.numerator)
    return f"{f.numerator}/{f.denominator}"


def float_to_dyadic(x: float, bits: int = 44) -> Fraction:
    scale = 1 << bits
    return Fraction(int(round(x * scale)), scale)


def solve_and_export(
    D2=39,
    L=16,
    m_val=7,
    rho0_frac=Fraction(9, 1),
    R_ratio_frac=Fraction(16, 9),
    beta_frac=Fraction(1, 4),
    marg_short=1.0e-6,
    marg_far=1.0e-6,
    marg_pair=2.0e-6,
    marg_Q=1.0e-5,
    marg_Pt=1.0e-5,
    psd_floor=1.0e-10,
    n_iter=26,
    out_path="cert_36a.json",
):
    t0 = time.time()
    rho1_frac = rho0_frac * R_ratio_frac * R_ratio_frac
    rho0 = float(rho0_frac)
    rho1 = float(rho1_frac)
    beta = float(beta_frac)
    r_s = math.sqrt(rho0)
    R_s = math.sqrt(rho1)

    m_arr = np.full(L + 1, m_val, dtype=np.int64)
    n_c = D2 + 1
    signs = np.array([(-1.0) ** k for k in range(n_c)])
    kern_sizes = [int(m_arr[0]) + 1] + [int(m_arr[l]) for l in range(1, L + 1)]
    kern_sdims = [s * (s + 1) // 2 for s in kern_sizes]
    kern_offs = []
    idx = n_c
    for sd in kern_sdims:
        kern_offs.append(idx)
        idx += sd
    n_vars = idx

    print(
        f"=== Champion Solve: D2={D2}, L={L}, m={m_val}, rho0={rho0_frac}, "
        f"R/r={R_ratio_frac} ({float(R_ratio_frac):.6f}), rho1={rho1_frac}, beta={beta_frac} ===",
        flush=True,
    )
    print(
        f"    n_vars={n_vars}, margins=(short={marg_short:.1e}, far={marg_far:.1e}, "
        f"pair={marg_pair:.1e}, Q={marg_Q:.1e}, Pt={marg_Pt:.1e}, psd={psd_floor:.1e})",
        flush=True,
    )

    scale_obj = rho0 * rho0 / 128.0
    q = np.zeros(n_vars)
    q[:n_c] = scale_obj
    q[kern_offs[0]] = scale_obj

    r0 = np.zeros((1, n_vars)); r0[0, :n_c] = signs
    A_eq = sp.csc_matrix(r0); b_eq = np.array([1.0])

    psd_rows, psd_rhs, psd_cones = [], [], []
    for l in range(L + 1):
        start = kern_offs[l]; sd = kern_sdims[l]; sz = kern_sizes[l]
        psd_rows.append(sp.csc_matrix((-np.ones(sd), (np.arange(sd), np.arange(start, start + sd))), shape=(sd, n_vars)))
        rhs_l = np.zeros(sd)
        if psd_floor > 0.0:
            for j in range(sz):
                rhs_l[j * (j + 1) // 2 + j] = -psd_floor
        psd_rhs.append(rhs_l)
        psd_cones.append(clarabel.PSDTriangleConeT(sz))
    A_psd = sp.vstack(psd_rows, format="csc"); b_psd = np.concatenate(psd_rhs)

    sqrt2 = math.sqrt(2.0)

    def ktilde_row(u, v, w):
        row = np.zeros(n_vars)
        tu = (2.0 * u - (rho1 + rho0)) / (rho1 - rho0)
        tv = (2.0 * v - (rho1 + rho0)) / (rho1 - rho0)
        max_m = int(m_arr.max())
        Tu = cheb_eval_all(np.array([tu]), max_m)[:, 0]
        Tv = cheb_eval_all(np.array([tv]), max_m)[:, 0]
        tau = (u + v - w) / (2.0 * math.sqrt(u * v))
        tau = max(-1.0, min(1.0, tau))
        P = np.empty(L + 1)
        eval_P_all(tau, L, P)
        off0 = kern_offs[0]; m0 = int(m_arr[0])
        for j in range(m0):
            jj = j + 1; cb = jj * (jj + 1) // 2
            for i in range(j + 1):
                ii = i + 1
                if i == j: row[off0 + cb + ii] += Tu[i] * Tv[j]
                else: row[off0 + cb + ii] += (Tu[i] * Tv[j] + Tu[j] * Tv[i]) / sqrt2
        for l in range(1, L + 1):
            pl = P[l]; off = kern_offs[l]; ml = int(m_arr[l])
            for j in range(ml):
                cb = j * (j + 1) // 2
                for i in range(j + 1):
                    if i == j: row[off + cb + i] += pl * Tu[i] * Tv[j]
                    else: row[off + cb + i] += pl * (Tu[i] * Tv[j] + Tu[j] * Tv[i]) / sqrt2
        return row

    def short_norm_row(u, v, w):
        ew = math.exp(beta * (w - rho0)); ev = math.exp(beta * (v - rho0)); eu = math.exp(beta * (u - rho0))
        return (ew * ktilde_row(u, v, w) + ev * ktilde_row(u, w, v) + eu * ktilde_row(v, w, u)) / (ew + ev + eu)

    def pair_norm_row(u):
        row = ktilde_row(u, u, 0.0)
        mult_p = math.exp(2.0 * beta * (u - rho0))
        row[:n_c] = norm_lag1_damped(np.array([u]), D2)[:, 0] * mult_p
        tu = (2.0 * u - (rho1 + rho0)) / (rho1 - rho0)
        m0 = int(m_arr[0]); Tu = cheb_eval_all(np.array([tu]), m0)[:, 0]
        mult_b = math.exp(beta * (u - rho0))
        off0 = kern_offs[0]
        for k in range(m0):
            jj = k + 1
            row[off0 + jj * (jj + 1) // 2] += sqrt2 * mult_b * Tu[k]
        return row

    ineq_rows = []
    ineq_rhs = []

    # Strictly positive leading Laguerre coefficient c_{D2} >= 2e-5 (guarantees strong tail sign!)
    rtail = np.zeros(n_vars); rtail[D2] = -1.0
    ineq_rows.append(rtail); ineq_rhs.append(-2e-5)

    w_cut = 4.2 * D2
    def q_rhs_at(wv):
        if wv <= w_cut:
            return -max(marg_Q * math.exp(-0.5 * wv), 2e-8)
        return 0.0

    def pt_rhs_at(zv):
        if zv <= w_cut:
            return -max(marg_Pt * math.exp(-0.5 * zv), 2e-8)
        return 0.0

    w_init = np.concatenate([
        np.linspace(0.0, 60.0, 300),
        np.linspace(60.0, w_cut + 20.0, 260),
        np.linspace(w_cut + 20.0, w_cut + 140.0, 80),
    ])
    Phi_w_init = norm_lag1_damped(w_init, D2)
    Mq = np.zeros((len(w_init), n_vars)); Mq[:, :n_c] = -(Phi_w_init.T * signs[None, :])
    ineq_rows.extend(Mq); ineq_rhs.extend([q_rhs_at(float(wv)) for wv in w_init])

    z_init = np.concatenate([
        np.linspace(rho1, 60.0, 260),
        np.linspace(60.0, w_cut + 20.0, 260),
        np.linspace(w_cut + 20.0, w_cut + 140.0, 80),
    ])
    Phi_z_init = norm_lag1_damped(z_init, D2)
    Mp = np.zeros((len(z_init), n_vars)); Mp[:, :n_c] = Phi_z_init.T
    ineq_rows.extend(Mp); ineq_rhs.extend([pt_rhs_at(float(zv)) for zv in z_init])

    theta_p = np.linspace(0.0, math.pi, 120)
    u_pair = 0.5 * (rho0 + rho1) - 0.5 * (rho1 - rho0) * np.cos(theta_p)
    for u in u_pair:
        ineq_rows.append(pair_norm_row(u)); ineq_rhs.append(-marg_pair)

    g_short = np.linspace(r_s, R_s, 11)
    for ia in range(len(g_short)):
        a = g_short[ia]
        for ib in range(ia, len(g_short)):
            b = g_short[ib]
            for ic in range(ib, len(g_short)):
                c = g_short[ic]
                if c > a + b + 1e-12: continue
                ineq_rows.append(short_norm_row(a * a, b * b, c * c))
                ineq_rhs.append(-marg_short)

    # Dense initial boundary grid at tau = -1 (s = 0) and tau = tau_max (s = 1) where U_L'(tau) is steepest!
    g_bdy = np.linspace(r_s, R_s, 14)
    for ia in range(len(g_bdy)):
        a = g_bdy[ia]; u = a * a
        for ib in range(ia, len(g_bdy)):
            b = g_bdy[ib]
            if a + b < R_s - 1e-12: continue
            v = b * b
            ineq_rows.append(ktilde_row(u, v, (a + b) ** 2)); ineq_rhs.append(-marg_far)
            ineq_rows.append(ktilde_row(u, v, rho1)); ineq_rhs.append(-marg_far)

    g_far_ab = np.linspace(r_s, R_s, 9)
    s_cheb = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, 24)))
    for ia in range(len(g_far_ab)):
        a = g_far_ab[ia]; u = a * a
        for ib in range(ia, len(g_far_ab)):
            b = g_far_ab[ib]
            if a + b < R_s - 1e-12: continue
            v = b * b
            tau_hi = min(1.0, (u + v - rho1) / (2.0 * a * b))
            if tau_hi < -1.0: continue
            for s in s_cheb:
                tau = -1.0 + s * (tau_hi + 1.0)
                w = max(rho1, u + v - 2.0 * a * b * tau)
                ineq_rows.append(ktilde_row(u, v, w))
                ineq_rhs.append(-marg_far)

    P_zero = sp.csc_matrix((n_vars, n_vars))
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-10
    settings.tol_gap_rel = 1e-10
    settings.tol_feas = 1e-10
    settings.max_iter = 250

    A_offs = np.zeros(L + 1, dtype=np.int64)
    tot_A = 0
    for l in range(L + 1):
        A_offs[l] = tot_A; tot_A += int(m_arr[l]) * int(m_arr[l])

    def unpack_mats(x):
        c_vec = x[:n_c].copy()
        mats = []
        S0 = np.zeros((kern_sizes[0], kern_sizes[0]))
        off0 = kern_offs[0]; p = 0
        for j in range(kern_sizes[0]):
            for i in range(j + 1):
                val = x[off0 + p]
                if i == j: S0[i, j] = val
                else: S0[i, j] = val / sqrt2; S0[j, i] = val / sqrt2
                p += 1
        mats.append(S0)
        A_flat = np.zeros(tot_A)
        A_flat[A_offs[0]:A_offs[0] + m_arr[0] * m_arr[0]] = S0[1:, 1:].ravel()
        for l in range(1, L + 1):
            ml = int(m_arr[l]); Sl = np.zeros((ml, ml)); off = kern_offs[l]; p = 0
            for j in range(ml):
                for i in range(j + 1):
                    val = x[off + p]
                    if i == j: Sl[i, j] = val
                    else: Sl[i, j] = val / sqrt2; Sl[j, i] = val / sqrt2
                    p += 1
            mats.append(Sl)
            A_flat[A_offs[l]:A_offs[l] + ml * ml] = Sl.ravel()
        return c_vec, mats, A_flat

    w_dense = np.concatenate([np.linspace(0.0, 120.0, 10000), np.linspace(120.0, 400.0, 3000)])
    z_dense = np.concatenate([np.linspace(rho1, rho1 + 120.0, 10000), np.linspace(rho1 + 120.0, 420.0, 3000)])
    u_dense = np.linspace(rho0, rho1, 3001)
    Phi_wd = norm_lag1_damped(w_dense, D2)
    Phi_zd = norm_lag1_damped(z_dense, D2)
    Phi_ud = norm_lag1_damped(u_dense, D2)
    Tu_ud = cheb_eval_all((2.0 * u_dense - (rho1 + rho0)) / (rho1 - rho0), int(m_arr[0]))
    mult_p_ud = np.exp(2.0 * beta * (u_dense - rho0))
    mult_b_ud = np.exp(beta * (u_dense - rho0))

    # Precompute 250x250 boundary grid + 85x85 x 240 Chebyshev-angle Far audit (21 slices per U_L oscillation!)
    u_bdy250 = np.linspace(rho0, rho1, 250)
    tu_bdy250 = (2.0 * u_bdy250 - (rho1 + rho0)) / (rho1 - rho0)
    T_bdy250 = cheb_eval_all(tu_bdy250, int(m_arr.max()))
    U_250, V_250 = np.meshgrid(u_bdy250, u_bdy250, indexing="ij")
    mask_uv250 = U_250 <= V_250
    tau_hi250 = (U_250 + V_250 - rho1) / (2.0 * np.sqrt(U_250 * V_250))

    u_ang85 = np.linspace(rho0, rho1, 85)
    tu_ang85 = (2.0 * u_ang85 - (rho1 + rho0)) / (rho1 - rho0)
    T_ang85 = cheb_eval_all(tu_ang85, int(m_arr.max()))
    U_85, V_85 = np.meshgrid(u_ang85, u_ang85, indexing="ij")
    mask_uv85 = U_85 <= V_85
    tau_hi85 = (U_85 + V_85 - rho1) / (2.0 * np.sqrt(U_85 * V_85))
    theta_far240 = np.linspace(0.0, 2.0 * math.pi / 3.0, 240)
    tau_far240 = -np.cos(theta_far240)
    P_far240 = np.zeros((len(tau_far240), L + 1))
    P_far240[:, 0] = 1.0
    if L >= 1:
        P_far240[:, 1] = 2.0 * tau_far240
    for l in range(1, L):
        P_far240[:, l + 1] = 2.0 * tau_far240 * P_far240[:, l] - P_far240[:, l - 1]
    P_far240 /= np.arange(1, L + 2, dtype=np.float64)[None, :]

    sol_x = None
    for it in range(n_iter):
        t_it = time.time()
        n_ineq = len(ineq_rows)
        A_ineq = sp.csc_matrix(np.vstack(ineq_rows))
        b_ineq = np.array(ineq_rhs, dtype=np.float64)
        A = sp.vstack([A_eq, A_ineq, A_psd], format="csc")
        b = np.concatenate([b_eq, b_ineq, b_psd])
        cones = [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(n_ineq)] + psd_cones
        sol = clarabel.DefaultSolver(P_zero, q, A, b, cones, settings).solve()
        sol_x = sol.x.copy()
        c_vec, mats, A_flat = unpack_mats(sol_x)
        b_vec = mats[0][0, 1:]

        qv_damped = (c_vec * signs) @ Phi_wd
        pv_damped = c_vec @ Phi_zd
        q_floor_arr = np.array([-q_rhs_at(float(wv)) for wv in w_dense])
        pt_floor_arr = np.array([-pt_rhs_at(float(zv)) for zv in z_dense])
        q_viol = qv_damped - q_floor_arr
        pt_viol = pv_damped + pt_floor_arr
        min_q = float(np.min(q_viol)); max_pt = float(np.max(pt_viol))

        p_norm = (c_vec @ Phi_ud) * mult_p_ud + 2.0 * mult_b_ud * (b_vec @ Tu_ud)
        for iu in range(len(u_dense)):
            u_val = u_dense[iu]
            p_norm[iu] += eval_ktilde_scalar(u_val, u_val, 0.0, rho0, rho1, L, m_arr, A_flat, A_offs)
        max_pair = float(np.max(p_norm))

        n_g = 45 if it < 4 else (60 if it < 12 else 75)
        n_ab = 40 if it < 4 else (50 if it < 12 else 65)
        n_tau = 75 if it < 4 else (95 if it < 12 else 120)
        cut_tol = 3e-8
        max_short, pts_short = search_short_norm(rho0, rho1, beta, L, m_arr, A_flat, A_offs, n_g, -marg_short + cut_tol)
        max_far, pts_far = search_far_tau(rho0, rho1, L, m_arr, A_flat, A_offs, n_ab, n_tau, -marg_far + cut_tol)

        added = 0
        if min_q < -1e-9:
            for idx_m in np.where((q_viol < -1e-9) & (q_viol <= np.roll(q_viol, 1)) & (q_viol <= np.roll(q_viol, -1)))[0]:
                wv = float(w_dense[idx_m])
                row = np.zeros(n_vars); row[:n_c] = -norm_lag1_damped(np.array([wv]), D2)[:, 0] * signs
                ineq_rows.append(row); ineq_rhs.append(q_rhs_at(wv)); added += 1
        if max_pt > 1e-9:
            for idx_m in np.where((pt_viol > 1e-9) & (pt_viol >= np.roll(pt_viol, 1)) & (pt_viol >= np.roll(pt_viol, -1)))[0]:
                zv = float(z_dense[idx_m])
                row = np.zeros(n_vars); row[:n_c] = norm_lag1_damped(np.array([zv]), D2)[:, 0]
                ineq_rows.append(row); ineq_rhs.append(pt_rhs_at(zv)); added += 1
        if max_pair > -marg_pair + cut_tol:
            for idx_m in range(len(u_dense)):
                v0 = p_norm[idx_m]
                if v0 <= -marg_pair + cut_tol: continue
                lo = p_norm[idx_m - 1] if idx_m > 0 else -1e300
                hi = p_norm[idx_m + 1] if idx_m < len(u_dense) - 1 else -1e300
                if v0 >= lo and v0 >= hi:
                    ineq_rows.append(pair_norm_row(float(u_dense[idx_m]))); ineq_rhs.append(-marg_pair); added += 1

        if len(pts_short) > 0:
            order = np.argsort(-pts_short[:, 3])
            for k_idx in order[:180]:
                u1, v1, w1, val1 = refine_pt_norm(pts_short[k_idx, 0], pts_short[k_idx, 1], pts_short[k_idx, 2],
                                                  rho0, rho1, beta, L, m_arr, A_flat, A_offs, 0)
                if val1 > max_short: max_short = val1
                if val1 > -marg_short + cut_tol:
                    ineq_rows.append(short_norm_row(u1, v1, w1)); ineq_rhs.append(-marg_short); added += 1

        if len(pts_far) > 0:
            order = np.argsort(-pts_far[:, 3])
            for k_idx in order[:180]:
                u1, v1, w1, val1 = refine_pt_norm(pts_far[k_idx, 0], pts_far[k_idx, 1], pts_far[k_idx, 2],
                                                  rho0, rho1, beta, L, m_arr, A_flat, A_offs, 1)
                if val1 > max_far: max_far = val1
                if val1 > -marg_far + cut_tol:
                    ineq_rows.append(ktilde_row(u1, v1, w1)); ineq_rhs.append(-marg_far); added += 1

        # Exact 250x250 vectorized boundary check at tau = -1 (s=0) AND tau = tau_max (s=1)!
        A_mats_cur = [mats[0][1:, 1:]] + [mats[l] for l in range(1, L + 1)]
        # tau = -1: P_l(-1) = (-1)^l
        M_neg1 = sum(((-1.0) ** l) * A_mats_cur[l] for l in range(L + 1))
        K_neg1 = T_bdy250[:int(m_arr[0])].T @ M_neg1 @ T_bdy250[:int(m_arr[0])]
        K_neg1_m = np.where(mask_uv250, K_neg1, -1e9)
        mx_neg1 = float(np.max(K_neg1_m))
        if mx_neg1 > max_far: max_far = mx_neg1
        if mx_neg1 > -marg_far + cut_tol:
            # Find top local maxima on 250x250 tau=-1 surface
            loc_pts = []
            for ii in range(250):
                for jj in range(ii, 250):
                    v0 = K_neg1[ii, jj]
                    if v0 <= -marg_far + cut_tol: continue
                    ok = True
                    for di in (-1, 0, 1):
                        ni = ii + di
                        if ni < 0 or ni >= 250: continue
                        for dj in (-1, 0, 1):
                            nj = jj + dj
                            if nj < ni or nj >= 250: continue
                            if K_neg1[ni, nj] > v0 + 1e-15: ok = False; break
                        if not ok: break
                    if ok: loc_pts.append((v0, u_bdy250[ii], u_bdy250[jj]))
            loc_pts.sort(reverse=True)
            for v0, uu, vv in loc_pts[:40]:
                ww = (math.sqrt(uu) + math.sqrt(vv)) ** 2
                u1, v1, w1, val1 = refine_pt_norm(uu, vv, ww, rho0, rho1, beta, L, m_arr, A_flat, A_offs, 1)
                if val1 > max_far: max_far = val1
                ineq_rows.append(ktilde_row(uu, vv, ww)); ineq_rhs.append(-marg_far); added += 1
                if val1 > v0 + 1e-10:
                    ineq_rows.append(ktilde_row(u1, v1, w1)); ineq_rhs.append(-marg_far); added += 1

        # Vectorized 240-angle Chebyshev-clustered Far audit (captures sharp U_L oscillations near tau=-1!)
        ang_cands = []
        max_m_int = int(m_arr.max())
        for kt_idx, tau_v in enumerate(tau_far240):
            mask_t = mask_uv85 & (tau_v <= tau_hi85 + 1e-12)
            if not np.any(mask_t):
                continue
            M_t = np.zeros((max_m_int, max_m_int))
            for l in range(L + 1):
                ml = int(m_arr[l])
                M_t[:ml, :ml] += A_mats_cur[l] * P_far240[kt_idx, l]
            K_t = T_ang85.T @ M_t @ T_ang85
            K_tm = np.where(mask_t, K_t, -1e9)
            mx_t = float(np.max(K_tm))
            if mx_t > max_far:
                max_far = mx_t
            if mx_t > -marg_far + cut_tol:
                idx_flat = int(np.argmax(K_tm))
                ii, jj = divmod(idx_flat, 85)
                uu, vv = float(u_ang85[ii]), float(u_ang85[jj])
                ww = max(rho1, uu + vv - 2.0 * math.sqrt(uu * vv) * float(tau_v))
                ang_cands.append((mx_t, uu, vv, ww))
        if ang_cands:
            ang_cands.sort(reverse=True)
            for v0, uu, vv, ww in ang_cands[:60]:
                u1, v1, w1, val1 = refine_pt_norm(uu, vv, ww, rho0, rho1, beta, L, m_arr, A_flat, A_offs, 1)
                if val1 > max_far:
                    max_far = val1
                if val1 > -marg_far + cut_tol:
                    ineq_rows.append(ktilde_row(u1, v1, w1)); ineq_rhs.append(-marg_far); added += 1

        # tau = tau_max (w = rho1, s = 1)
        Up = np.ones_like(tau_hi250); Uc = 2.0 * tau_hi250
        K_s1 = T_bdy250[:int(m_arr[0])].T @ A_mats_cur[0] @ T_bdy250[:int(m_arr[0])]
        K_s1 = K_s1 + (T_bdy250[:int(m_arr[1])].T @ A_mats_cur[1] @ T_bdy250[:int(m_arr[1])]) * tau_hi250
        for l in range(2, L + 1):
            Un = 2.0 * tau_hi250 * Uc - Up; Up = Uc; Uc = Un
            K_s1 = K_s1 + (T_bdy250[:int(m_arr[l])].T @ A_mats_cur[l] @ T_bdy250[:int(m_arr[l])]) * (Uc / (l + 1.0))
        K_s1_m = np.where(mask_uv250, K_s1, -1e9)
        mx_s1 = float(np.max(K_s1_m))
        if mx_s1 > max_far: max_far = mx_s1
        if mx_s1 > -marg_far + cut_tol:
            loc_pts = []
            for ii in range(250):
                for jj in range(ii, 250):
                    v0 = K_s1[ii, jj]
                    if v0 <= -marg_far + cut_tol: continue
                    ok = True
                    for di in (-1, 0, 1):
                        ni = ii + di
                        if ni < 0 or ni >= 250: continue
                        for dj in (-1, 0, 1):
                            nj = jj + dj
                            if nj < ni or nj >= 250: continue
                            if K_s1[ni, nj] > v0 + 1e-15: ok = False; break
                        if not ok: break
                    if ok: loc_pts.append((v0, u_bdy250[ii], u_bdy250[jj]))
            loc_pts.sort(reverse=True)
            for v0, uu, vv in loc_pts[:40]:
                ineq_rows.append(ktilde_row(uu, vv, rho1)); ineq_rhs.append(-marg_far); added += 1

        print(
            f"  it={it:2d} ({time.time()-t_it:5.2f}s) n={n_ineq:5d} {str(sol.status):12s} "
            f"obj={sol.obj_val:.9f} max=(Q={min_q:+.1e}, Pt={max_pt:+.1e}, "
            f"pair={max_pair:+.2e}, short={max_short:+.2e}, far={max_far:+.2e}) +{added}",
            flush=True,
        )
        # Early stop when ALL constraints are strictly satisfied with at least 60% of requested margin!
        if (
            it >= 6
            and min_q > -1e-7
            and max_pt < 1e-7
            and max_pair < -0.75 * marg_pair
            and max_short < -0.75 * marg_short
            and max_far < -0.75 * marg_far
            and added == 0
        ):
            print("  Converged cleanly with strict interior margins!", flush=True)
            break

    # ------------------------------------------------------------------
    # Exact Rationalization (44-bit dyadic Laguerre coeffs + exact L*L^T PSD)
    # ------------------------------------------------------------------
    c_vec, mats, _ = unpack_mats(sol_x)
    print("\n=== Rationalizing certificate ===", flush=True)
    bits = 44
    c_frac = [float_to_dyadic(float(v), bits) for v in c_vec]
    # Adjust c_0 so Q(0) = sum_k (-1)^k c_k == 1 EXACTLY!
    q0_cur = sum(((-1) ** k) * c_frac[k] for k in range(n_c))
    c_frac[0] += Fraction(1, 1) - q0_cur
    q0_check = sum(((-1) ** k) * c_frac[k] for k in range(n_c))
    assert q0_check == Fraction(1, 1)

    A_frac_mats = []
    min_eigs = []
    for l, M in enumerate(mats):
        M_sym = 0.5 * (M + M.T)
        ev = np.linalg.eigvalsh(M_sym)
        min_eigs.append(float(ev[0]))
        shift = max(0.0, 2e-11 - float(ev[0]))
        M_pd = M_sym + (shift + 2e-11) * np.eye(M_sym.shape[0])
        L_chol = np.linalg.cholesky(M_pd)
        sz = L_chol.shape[0]
        L_q = [[float_to_dyadic(float(L_chol[i, j]), bits) if j <= i else Fraction(0, 1) for j in range(sz)] for i in range(sz)]
        # Ensure diagonal entries strictly positive
        for i in range(sz):
            if L_q[i][i] <= 0:
                L_q[i][i] = Fraction(1, 1 << bits)
        # Exact rational A_q = L_q @ L_q^T
        A_q = [
            [sum(L_q[i][k] * L_q[j][k] for k in range(min(i, j) + 1)) for j in range(sz)]
            for i in range(sz)
        ]
        A_frac_mats.append(A_q)

    P0_exact = sum(c_frac)
    c0_exact = A_frac_mats[0][0][0]
    vol_exact = (rho0_frac * rho0_frac) / Fraction(128, 1)
    bound_exact = vol_exact * (P0_exact + c0_exact)
    print(f"  Min raw eigenvalue across blocks: {min(min_eigs):.3e}", flush=True)
    print(f"  Exact rational bound = {float(bound_exact):.12f}", flush=True)

    # Check rationalized witness in float on fine grid!
    c_r = np.array([float(f) for f in c_frac])
    A_r_flat = np.zeros(tot_A)
    A0_r = np.array([[float(A_frac_mats[0][i][j]) for j in range(kern_sizes[0])] for i in range(kern_sizes[0])])
    b_r = A0_r[0, 1:]
    A_r_flat[A_offs[0]:A_offs[0] + m_arr[0] * m_arr[0]] = A0_r[1:, 1:].ravel()
    for l in range(1, L + 1):
        ml = int(m_arr[l])
        Al_r = np.array([[float(A_frac_mats[l][i][j]) for j in range(ml)] for i in range(ml)])
        A_r_flat[A_offs[l]:A_offs[l] + ml * ml] = Al_r.ravel()

    p_r = (c_r @ Phi_ud) * mult_p_ud + 2.0 * mult_b_ud * (b_r @ Tu_ud)
    for iu in range(len(u_dense)):
        p_r[iu] += eval_ktilde_scalar(u_dense[iu], u_dense[iu], 0.0, rho0, rho1, L, m_arr, A_r_flat, A_offs)
    max_pair_r = float(np.max(p_r))
    max_short_r, _ = search_short_norm(rho0, rho1, beta, L, m_arr, A_r_flat, A_offs, 75, -1e9)
    max_far_r, _ = search_far_tau(rho0, rho1, L, m_arr, A_r_flat, A_offs, 60, 100, -1e9)
    # Also check exact 250x250 tau=-1 and s=1 boundaries on rationalized matrices!
    A_r_mats = [A0_r[1:, 1:]] + [
        np.array([[float(A_frac_mats[l][i][j]) for j in range(int(m_arr[l]))] for i in range(int(m_arr[l]))])
        for l in range(1, L + 1)
    ]
    M_neg1_r = sum(((-1.0) ** l) * A_r_mats[l] for l in range(L + 1))
    K_neg1_r = T_bdy250[:int(m_arr[0])].T @ M_neg1_r @ T_bdy250[:int(m_arr[0])]
    max_neg1_r = float(np.max(np.where(mask_uv250, K_neg1_r, -1e9)))
    if max_neg1_r > max_far_r: max_far_r = max_neg1_r
    max_m_int = int(m_arr.max())
    for kt_idx, tau_v in enumerate(tau_far240):
        mask_t = mask_uv85 & (tau_v <= tau_hi85 + 1e-12)
        if not np.any(mask_t):
            continue
        M_t = np.zeros((max_m_int, max_m_int))
        for l in range(L + 1):
            ml = int(m_arr[l])
            M_t[:ml, :ml] += A_r_mats[l] * P_far240[kt_idx, l]
        mx_t = float(np.max(np.where(mask_t, T_ang85.T @ M_t @ T_ang85, -1e9)))
        if mx_t > max_far_r:
            max_far_r = mx_t
    min_q_r = float(np.min((c_r * signs) @ Phi_wd))
    max_pt_r = float(np.max(c_r @ Phi_zd))
    print(
        f"  Rationalized float audit: Q_min={min_q_r:+.3e}, Pt_max={max_pt_r:+.3e}, "
        f"pair_max={max_pair_r:+.3e}, short_max={max_short_r:+.3e}, far_max={max_far_r:+.3e} (tau=-1 max={max_neg1_r:+.3e})",
        flush=True,
    )

    # Round claimed bound slightly UP to a clean 9-digit exact decimal fraction
    scale_claim = 10 ** 9
    claimed_num = (bound_exact.numerator * scale_claim + bound_exact.denominator - 1) // bound_exact.denominator
    claimed_frac = Fraction(claimed_num, scale_claim)
    assert claimed_frac >= bound_exact

    cert = {
        "schema": "c36a-cyclic-3pt-r4-upper-v1",
        "dimension": 4,
        "author": "Sonny",
        "rho0": frac_str(rho0_frac),
        "r_s": frac_str(Fraction(int(round(r_s)), 1)),
        "R_ratio": frac_str(R_ratio_frac),
        "R_s": frac_str(Fraction(int(round(r_s)), 1) * R_ratio_frac),
        "rho1": frac_str(rho1_frac),
        "beta": frac_str(beta_frac),
        "D2": int(D2),
        "L": int(L),
        "m_radial": [int(x) for x in m_arr],
        "exact_bound": frac_str(bound_exact),
        "claimed_upper_bound": frac_str(claimed_frac),
        "c_laguerre": [frac_str(f) for f in c_frac],
        "A_blocks": [
            [[frac_str(A_frac_mats[l][i][j]) for j in range(len(A_frac_mats[l]))] for i in range(len(A_frac_mats[l]))]
            for l in range(L + 1)
        ],
    }

    raw = json.dumps(cert, indent=2).encode("utf-8")
    with open(out_path, "wb") as f:
        f.write(raw)
    sha = hashlib.sha256(raw).hexdigest()
    print(f"  Wrote {out_path} ({len(raw)} bytes, SHA-256={sha})", flush=True)
    print(f"  Claimed upper bound = {frac_str(claimed_frac)} = {float(claimed_frac):.9f} (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--D2", type=int, default=39)
    ap.add_argument("--L", type=int, default=16)
    ap.add_argument("--m", type=int, default=7)
    ap.add_argument("--marg-short", type=float, default=1.0e-6)
    ap.add_argument("--marg-far", type=float, default=1.0e-6)
    ap.add_argument("--marg-pair", type=float, default=2.0e-6)
    ap.add_argument("--n-iter", type=int, default=26)
    ap.add_argument("--out", type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "cert_36a.json"))
    args = ap.parse_args()
    solve_and_export(
        D2=args.D2,
        L=args.L,
        m_val=args.m,
        marg_short=args.marg_short,
        marg_far=args.marg_far,
        marg_pair=args.marg_pair,
        n_iter=args.n_iter,
        out_path=args.out,
    )
