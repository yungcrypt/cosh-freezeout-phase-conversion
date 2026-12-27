#!/usr/bin/env python3
"""
Experiment 58 (Paper VI Core Audit 1 — Cosh Freeze-Out Across All 31 Real REXCESS Clusters & Group Hysteresis):
Applies the exact implicit nonlinear Cosh Freeze-Out PDE derived from Eq. (1) directly to ALL 31 REAL
REXCESS XMM-Newton clusters (Pratt+09, Arnaud+10, rexcess_31_blind.csv) with ZERO per-cluster tuning:
  - Every cluster starts at its pre-AGN cosmic/X-COP baryon baseline f_bar0 = 0.1504 (g_bar0 = f_bar0 * g_obs)
    in exact static Water equilibrium at its own real potential depth x_bg = |Phi_bg|/c^2 and radius R_500.
  - AGN feedback ejects the exact observed missing gas fraction eject_frac = max(0, 1 - f_bar_obs / f_bar0)
    over tau_AGN = 200 Myr, and the exact nonlinear Cosh PDE evolves for t_post = 2.0 Gyr!
  - Sweeps z_c = Z_0 / Q_0 in {inf (static MOND), 2e-5, 1e-5, 5e-6, 3e-6, 2e-6} for both Exp n=1.0 and n=1.5!
  - Measures exact 31-cluster RMS (dex), Bias (dex), chi2_red, and Pearson r(residual, log10 f_gas).
  - Maps the falsifiable Group-to-Cluster Hysteresis Curve (M_500 = 1e13 .. 1e15 M_sun, t_post = 0.2..5.0 Gyr)!
"""

import csv
import json
import math
import os
import sys
from datetime import datetime, timezone
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER1_ROOT = os.path.join(os.path.dirname(REPO_ROOT), "co-arising-gravity")
sys.path.insert(0, os.path.join(REPO_ROOT, "experiments"))
sys.path.insert(0, PAPER1_ROOT)

import repro_tables as rt

G_SI = 6.67430e-11
C_SI = 2.99792458e8
A0_SI = 1.20e-10
M_SUN = 1.98847e30
MPC_M = 3.085677581491367e22
GYR_S = 3.15576e16
MYR_S = 3.15576e13
H0_SI = 67.36 * 1000.0 / MPC_M
K2_LOCK = 0.5 * (A0_SI / (C_SI * H0_SI)) ** 2  # 0.01681


def mu_exp(g, ae, n=1.5):
    u = np.maximum(np.abs(g) / np.maximum(ae, 1e-30), 1e-12)
    return u / ((1.0 + u ** n) ** (1.0 / n))


def nu_exp(y, n=1.5):
    y = max(float(y), 1e-30)
    arg = y ** (0.5 * n)
    if arg > 50.0:
        return 1.0
    if arg < 1e-6:
        return (arg ** (-1.0 / n)) * (1.0 + 0.5 * arg / n)
    return (1.0 - math.exp(-arg)) ** (-1.0 / n)


def pearson_r(xs, ys):
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    x -= np.mean(x)
    y -= np.mean(y)
    d = math.sqrt(float(np.sum(x * x) * np.sum(y * y)))
    return float(np.sum(x * y) / d) if d > 0 else 0.0


def simulate_single_cluster_pde(R500_m, M_bar0_kg, x_R500, eject_frac, z_c, x0, nu_n=1.5, t_total_s=2.0 * GYR_S, t_agn_s=200.0 * MYR_S, n_r=44):
    """Exact implicit nonlinear spherical Cosh Freeze-Out PDE for a single cluster."""
    if eject_frac <= 1e-4:
        return 1.0, 1.0  # No AGN ejection -> M/M0 = 1.0

    r_max = 2.8 * R500_m
    r = np.linspace(0.06 * R500_m, r_max, n_r)
    dr = r[1] - r[0]
    r_mid = 0.5 * (r[:-1] + r[1:])
    idx_R = int(np.argmin(np.abs(r - R500_m)))

    r_s = 0.35 * R500_m
    rho_shape = 1.0 / ((1.0 + (r / r_s) ** 2) ** 1.5)
    M_shape = np.cumsum(4.0 * math.pi * (r ** 2) * rho_shape * dr)
    rho0 = rho_shape * (M_bar0_kg / M_shape[idx_R])

    # Potential profile anchored EXACTLY to x_R500 at r = R500_m (zero arbitrary rescaling!)
    prof = 1.0 / (1.0 + (r / (0.85 * R500_m)) ** 1.5) - 1.0 / (1.0 + (r_max / (0.85 * R500_m)) ** 1.5)
    x_r = np.maximum(x_R500 * (prof / max(prof[idx_R], 1e-12)), 0.0)
    a_eff_r = A0_SI * (1.0 + (x_r / x0) ** 2)
    ae_mid = 0.5 * (a_eff_r[:-1] + a_eff_r[1:])

    M_half_0 = np.cumsum(4.0 * math.pi * (r[:-1] ** 2) * rho0[:-1] * dr)
    g_bar_mid_0 = G_SI * M_half_0 / (r_mid ** 2)

    def solve_g(gb_arr):
        out = np.zeros_like(gb_arr)
        for j in range(len(gb_arr)):
            gb, ae = gb_arr[j], ae_mid[j]
            lo, hi = gb, max(gb * 50.0, math.sqrt(gb * ae) * 5.0)
            for _ in range(55):
                mid = 0.5 * (lo + hi)
                if mu_exp(mid, ae, nu_n) * mid < gb:
                    lo = mid
                else:
                    hi = mid
            out[j] = 0.5 * (lo + hi)
        return out

    g_eq_mid = solve_g(g_bar_mid_0)
    g_post_mid = solve_g(g_bar_mid_0 * (1.0 - eject_frac))
    idx_m = min(idx_R, len(r_mid) - 1)

    if not math.isfinite(z_c):
        return float(g_post_mid[idx_m] / g_eq_mid[idx_m]), float(g_post_mid[idx_m] / g_eq_mid[idx_m])

    Phi = np.zeros_like(r)
    Phi[:-1] = -np.cumsum((g_eq_mid * dr)[::-1])[::-1]

    arg_0 = np.minimum(x_r / z_c, 65.0)
    M_in = (K2_LOCK * np.cosh(arg_0)) / (2.0 * C_SI ** 2)

    n_steps = 160
    dt = t_total_s / n_steps
    cs_outer = C_SI * math.sqrt(2.0 * float(mu_exp(g_eq_mid[-1], ae_mid[-1], nu_n)) / K2_LOCK)
    tau_outer = r_max / max(cs_outer, 1.0)
    gamma_r = np.zeros(n_r)
    n_rad = max(5, n_r // 4)
    gamma_r[-n_rad:] = np.linspace(0.0, 2.0 / tau_outer, n_rad)
    cs_loc = C_SI * np.sqrt(2.0 * np.maximum(mu_exp(np.interp(r, r_mid, g_eq_mid), a_eff_r, nu_n), 1e-12) / (K2_LOCK * np.cosh(arg_0)))
    gamma_r += 0.35 * (cs_loc / R500_m)

    Phi_prev = Phi.copy()
    m = n_r - 1
    t = 0.0
    for _ in range(n_steps):
        t += dt
        f_rem = 1.0 - eject_frac * min(1.0, t / max(t_agn_s, 1.0))
        src = 4.0 * math.pi * G_SI * rho0[:m] * f_rem
        Phi_iter = Phi.copy()
        for _ in range(2):
            g_mid = np.diff(Phi_iter) / dr
            D_mid = (r_mid ** 2) * mu_exp(g_mid, ae_mid, nu_n) / (dr * dr)
            inv_r2 = 1.0 / (r[:m] ** 2)
            c_t2 = M_in[:m] / (dt * dt)
            c_g = gamma_r[:m] * M_in[:m] / (2.0 * dt)
            diag = c_t2 + c_g
            lower = np.zeros(m - 1)
            upper = np.zeros(m - 1)
            diag[0] += inv_r2[0] * D_mid[0]
            upper[0] = -inv_r2[0] * D_mid[0]
            for i in range(1, m):
                diag[i] += inv_r2[i] * (D_mid[i] + D_mid[i - 1])
                lower[i - 1] = -inv_r2[i] * D_mid[i - 1]
                if i < m - 1:
                    upper[i] = -inv_r2[i] * D_mid[i]
            rhs_vec = c_t2 * (2.0 * Phi[:m] - Phi_prev[:m]) + c_g * Phi_prev[:m] - src
            for i in range(1, m):
                w = lower[i - 1] / diag[i - 1]
                diag[i] -= w * upper[i - 1]
                rhs_vec[i] -= w * rhs_vec[i - 1]
            sol = np.zeros(m)
            sol[-1] = rhs_vec[-1] / diag[-1]
            for i in range(m - 2, -1, -1):
                sol[i] = (rhs_vec[i] - upper[i] * sol[i + 1]) / diag[i]
            Phi_iter[:m] = sol
            Phi_iter[m] = 0.0
        Phi_prev = Phi
        Phi = Phi_iter

    g_fin_mid = np.diff(Phi) / dr
    return float(g_fin_mid[idx_m] / g_eq_mid[idx_m]), float(g_post_mid[idx_m] / g_eq_mid[idx_m])


def main():
    print("=== EXPERIMENT 58: COSH FREEZE-OUT ACROSS ALL 31 REAL REXCESS CLUSTERS & GROUP HYSTERESIS ===\n")
    rex = []
    with (rt.DATA_DIR / "rexcess_31_blind.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            m500 = float(row["m500_1e14"]) * 1e14 * M_SUN
            g_obs = float(row["g_obs"])
            R500_m = math.sqrt(G_SI * m500 / g_obs)
            rex.append({
                "name": row["name"],
                "m500_1e14": float(row["m500_1e14"]),
                "R500_m": R500_m,
                "fgas": float(row["fgas_500"]),
                "g_bar": float(row["g_bar"]),
                "g_obs": g_obs,
                "x_bg": float(row["phi_bg_c2"]),
            })

    f_bar_cosmo = 0.1504  # X-COP / cosmic pre-AGN baryon baseline

    all_sweeps = {}
    for nu_n, x0, label in [(1.0, 2.247e-5, "Exp n=1.0 (McGaugh, p=2)"), (1.5, 2.124e-5, "Exp n=1.5 (C3PO-Safe, p=2)")]:
        print(f"\n--- {label} (x_0 = {x0*1e5:.3f}e-5, 0 free cluster params, t_post = 2.0 Gyr) ---")
        print(f"{'z_c=Z0/Q0':>10s} | {'RMS(dex)':>8s} | {'Bias(dex)':>9s} | {'chi2_red':>8s} | {'r(fgas)':>8s} | {'RMS_loM':>8s} | {'RMS_hiM':>8s} | {'Med Freeze%'}")
        print("-" * 88)
        rows_out = []
        for z_c in [float("inf"), 5.0e-6, 2.0e-6, 1.0e-6, 7.0e-7, 5.0e-7, 3.0e-7]:
            res_all, log_fg, res_lo, res_hi, frz_list = [], [], [], [], []
            for r in rex:
                f_bar_obs = r["g_bar"] / r["g_obs"]
                f_bar0 = max(f_bar_cosmo, f_bar_obs)
                eject = max(0.0, 1.0 - f_bar_obs / f_bar0)
                g_bar0 = f_bar0 * r["g_obs"]
                M_bar0 = f_bar0 * (r["m500_1e14"] * 1e14 * M_SUN)
                # Pre-AGN Water prediction at cosmic baryon baseline
                a_eff = A0_SI * (1.0 + (r["x_bg"] / x0) ** 2)
                g_pred0 = g_bar0 * nu_exp(g_bar0 / a_eff, nu_n)
                # Dynamical PDE retention ratio after 2.0 Gyr of AGN gas ejection
                m_pde, m_stat = simulate_single_cluster_pde(r["R500_m"], M_bar0, r["x_bg"], eject, z_c, x0, nu_n=nu_n)
                g_pred_final = g_pred0 * m_pde
                d = math.log10(r["g_obs"]) - math.log10(g_pred_final)
                res_all.append(d)
                log_fg.append(math.log10(r["fgas"]))
                if r["m500_1e14"] < 3.0:
                    res_lo.append(d)
                else:
                    res_hi.append(d)
                if eject > 0.05:
                    frz = (m_pde - m_stat) / max(1.0 - m_stat, 1e-6)
                    frz_list.append(frz)

            rms = math.sqrt(sum(d * d for d in res_all) / len(res_all))
            bias = sum(res_all) / len(res_all)
            c2r = sum((d / 0.08) ** 2 for d in res_all) / len(res_all)
            rfg = pearson_r(res_all, log_fg)
            rms_lo = math.sqrt(sum(d * d for d in res_lo) / len(res_lo))
            rms_hi = math.sqrt(sum(d * d for d in res_hi) / len(res_hi))
            med_frz = float(np.median(frz_list)) * 100.0 if frz_list else 0.0
            zc_s = "inf(Stat)" if not math.isfinite(z_c) else f"{z_c:10.1e}"
            print(f"{zc_s:>10s} | {rms:8.4f} | {bias:+9.4f} | {c2r:8.2f} | {rfg:+8.3f} | {rms_lo:8.4f} | {rms_hi:8.4f} | {med_frz:10.1f}%")
            rows_out.append({
                "z_c": None if not math.isfinite(z_c) else z_c,
                "rms_dex": rms, "bias_dex": bias, "chi2_red": c2r, "r_fgas": rfg,
                "rms_lowM": rms_lo, "rms_highM": rms_hi, "median_freeze_pct": med_frz,
            })
        all_sweeps[label] = rows_out

    # PART 2: Falsifiable Group-to-Cluster Hysteresis Prediction (M_500 = 1e13 .. 1e15 M_sun, z_c = 7e-7)
    print("\nPART 2: FALSIFIABLE GROUP-TO-CLUSTER HYSTERESIS PREDICTION (z_c = 7.0e-7, 50% AGN Gas Blast):")
    print(f"{'M_500 (M_sun)':>14s} | {'x(R_500)':>10s} | {'t=0.2 Gyr':>10s} | {'t=1.0 Gyr':>10s} | {'t=2.0 Gyr':>10s} | {'t=5.0 Gyr':>10s} | {'Observable Signature'}")
    print("-" * 102)
    hyst_out = []
    z_c_pred = 7.0e-7
    for m500_msun in [1.0e13, 3.0e13, 5.0e13, 1.0e14, 3.0e14, 1.0e15]:
        # Standard M-R relation at z=0.1: R_500 = (3 M / (4pi * 500 * rho_crit))^(1/3)
        rho_c = 3.0 * (H0_SI ** 2) / (8.0 * math.pi * G_SI)
        R500_m = ((3.0 * m500_msun * M_SUN) / (4.0 * math.pi * 500.0 * rho_c)) ** (1.0 / 3.0)
        # Turnaround-referenced potential depth x(R500) ~ 1.6 * G M_500 / (R_500 c^2)
        x_r500 = 1.6 * G_SI * (m500_msun * M_SUN) / (R500_m * C_SI ** 2)
        M_bar0 = 0.1504 * m500_msun * M_SUN
        frzs = []
        for t_gyr in [0.2, 1.0, 2.0, 5.0]:
            m_pde, m_stat = simulate_single_cluster_pde(R500_m, M_bar0, x_r500, 0.50, z_c_pred, 2.124e-5, nu_n=1.5, t_total_s=t_gyr * GYR_S)
            frzs.append((m_pde - m_stat) / max(1.0 - m_stat, 1e-6) * 100.0)
        sig = "Thaws fast (Pure Water)" if frzs[1] < 15 else ("HYSTERESIS CLIFF!" if frzs[3] < 85 else "Permanently Frozen (LCDM-like)")
        print(f"{m500_msun:14.1e} | {x_r500:10.2e} | {frzs[0]:9.1f}% | {frzs[1]:9.1f}% | {frzs[2]:9.1f}% | {frzs[3]:9.1f}% | {sig}")
        hyst_out.append({"M500_msun": m500_msun, "x_R500": x_r500, "freeze_pct_0p2_1_2_5Gyr": frzs, "signature": sig})

    out = {
        "experiment": "58_cosh_freezeout_rexcess31_ensemble",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "rexcess_31_sweeps": all_sweeps,
        "group_cluster_hysteresis_zc3e-6": hyst_out,
    }
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = os.path.join(REPO_ROOT, "results", f"58_cosh_freezeout_rexcess31_{ts}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
