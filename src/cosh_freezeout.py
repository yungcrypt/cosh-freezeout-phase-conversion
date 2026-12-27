"""Core Physics & Real-Time Implicit Nonlinear PDE Solvers for Paper VI:
Cosh Freeze-Out and Dynamical Phase Conversion in Relativistic Aether-Scalar-Tensor Gravity.

Implements:
  1. Covariant Cosh/Exp potential background & sub-parsec condensate clock scale Lambda_Q = Q_0 / (H_0/c):
       K(Q) = 2 * K_2 * Z_0^2 * [cosh((Q - Q_0) / Z_0) - 1],   z_c = Z_0 / Q_0.
  2. Analytical relaxation / freeze-out timescale tau_WW(R, x, g_bar, z_c, K_2).
  3. Unconditionally stable implicit 1D spherical nonlinear PDE solver for AGN gas ejection.
  4. Unconditionally stable implicit 2D Cartesian nonlinear PDE solver for Bullet-type ram-pressure stripping.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

# Physical constants (SI)
G_SI = 6.67430e-11
C_SI = 2.99792458e8
A0_SI = 1.20e-10
M_SUN = 1.98847e30
MPC_M = 3.085677581491367e22
KPC_M = MPC_M * 1.0e-3
PC_M = MPC_M * 1.0e-6
GYR_S = 3.15576e16
MYR_S = 3.15576e13
YR_S = 3.15576e7

H0_KMS_MPC = 67.36
H0_SI = H0_KMS_MPC * 1000.0 / MPC_M
K2_CANONICAL = 0.5 * (A0_SI / (C_SI * H0_SI)) ** 2  # 0.016808
X0_DEFAULT = 2.124e-5
ZC_DEFAULT = 5.0e-7
ZC_UNIFIED = 3.145e-7
KAPPA_UNIFIED = 1.0 / K2_CANONICAL  # 59.495


def mu_exp(g_mag, a_eff, n: float = 1.5):
    """Inverse MOND interpolating function mu(u) matching generalized exponential nu_n(y)."""
    u = np.maximum(np.abs(g_mag) / np.maximum(a_eff, 1e-30), 1e-12)
    return u / ((1.0 + u ** n) ** (1.0 / n))


def mu_boltz(g_mag, a_eff):
    """Zero-exponent Boltzmann/Debye interpolating function mu(u) = 1 - exp(-u).

    Corresponds to the closed-form covariant kinetic Lagrangian
      F(X) = X - 2 + 2*(1 + sqrt(X))*exp(-sqrt(X)),   X = |grad phi|^2 / a_eff^2.
    """
    u = np.maximum(np.abs(g_mag) / np.maximum(a_eff, 1e-30), 1e-12)
    return -np.expm1(-np.minimum(u, 60.0))


def nu_boltz(y: float) -> float:
    """Exact inverse of y = u * (1 - exp(-u)), returning nu(y) = u / y."""
    y_val = max(float(y), 1e-30)
    if y_val > 50.0:
        return 1.0
    if y_val < 1e-10:
        return 1.0 / math.sqrt(y_val)
    lo = max(y_val, math.sqrt(y_val)) * 0.5
    hi = max(y_val, math.sqrt(y_val)) * 2.5
    while lo * (1.0 - math.exp(-lo)) > y_val:
        lo *= 0.5
    while hi * (1.0 - math.exp(-min(hi, 60.0))) < y_val:
        hi *= 2.0
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if mid * (1.0 - math.exp(-min(mid, 60.0))) < y_val:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) / y_val


def a_eff_unified(x_pot, z_c: float = ZC_UNIFIED, K2: float = K2_CANONICAL, bounded: bool = True):
    """Unified Inertia Law collapsing (x_0, z_c, kappa) into ONE single Q-sector scale z_c:
      Z_t(Q) = K''(Q) / (2 K_2) = cosh(x / z_c),
      u(Q)   = K_2^2 * (ln Z_t)^2,
      a_eff  = a_0 * (1 + u) / (1 + K_2 * u)   [bounded, derived kappa = 1/K_2 = 59.5]
            or a_0 * (1 + u)                    [unbounded, derived x_0 = z_c / K_2].
    """
    ax = np.abs(x_pot) / z_c
    ln_c = np.where(ax > 30.0, ax - math.log(2.0), np.log(np.cosh(np.minimum(ax, 30.0))))
    u = (K2 * ln_c) ** 2
    if bounded:
        return A0_SI * (1.0 + u) / (1.0 + K2 * u)
    return A0_SI * (1.0 + u)


def nu_exp(y: float, n: float = 1.5) -> float:
    """Generalized exponential MOND boost nu_n(y) = [1 - exp(-y^(n/2))]^(-1/n)."""
    y_val = max(float(y), 1e-30)
    arg = y_val ** (0.5 * n)
    if arg > 50.0:
        return 1.0
    if arg < 1e-6:
        return (arg ** (-1.0 / n)) * (1.0 + 0.5 * arg / n)
    return (1.0 - math.exp(-arg)) ** (-1.0 / n)


def solve_cosh_u0(K2: float, z_c: float, Om_Q: float, Lambda_Q: float = 1.0e10) -> float:
    """Solve exact FLRW u0 = sinh(Delta Q_0 / Z_0) reproducing Omega_Q(z=0) = Om_Q."""
    if z_c <= 0.0 or K2 <= 0.0 or Lambda_Q <= 0.0:
        raise ValueError("K2, z_c, and Lambda_Q must be strictly positive.")
    Q0 = float(Lambda_Q)
    Z0 = z_c * Q0

    def om(u0: float) -> float:
        dQ = Z0 * math.asinh(u0)
        Kp = 2.0 * K2 * Z0 * u0
        Kv = 2.0 * K2 * Z0 * Z0 * (math.sqrt(1.0 + u0 * u0) - 1.0)
        return ((Q0 + dQ) * Kp - Kv) / 6.0

    lo, hi = 0.0, 1.0e-22
    while om(hi) < Om_Q:
        hi *= 10.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if om(mid) < Om_Q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def cosh_w_and_cad2(a: float, u0: float, z_c: float) -> tuple[float, float]:
    """Return exact covariant Cosh/Exp (w_Q(a), c_ad^2(a)) at scale factor a."""
    u = u0 / (a ** 3)
    if u > 1e8:
        dQ_over_Q0 = z_c * math.log(2.0 * u)
        tanh_u = 1.0
        w_Q = z_c / (1.0 + dQ_over_Q0 - z_c)
    elif u < 1e-6:
        dQ_over_Q0 = z_c * u
        tanh_u = u
        w_Q = 0.5 * z_c * u
    else:
        dQ_over_Q0 = z_c * math.asinh(u)
        c_u = math.sqrt(1.0 + u * u)
        tanh_u = u / c_u
        w_Q = (z_c * (c_u - 1.0)) / ((1.0 + dQ_over_Q0) * u - z_c * (c_u - 1.0))
    cad2 = (z_c / (1.0 + dQ_over_Q0)) * tanh_u
    return w_Q, cad2


def relaxation_timescale_yr(
    R_m: float,
    x_pot: float,
    g_bar: float,
    z_c: float = ZC_DEFAULT,
    K2: float = K2_CANONICAL,
    x0: float = X0_DEFAULT,
    use_boltz_unified: bool = False,
) -> float:
    """Analytical scalar relaxation / freeze-out timescale tau_WW (in years) directly from Eq. (1).

    Crucial invariance property: tau_WW depends ONLY on the dimensionless ratio z_c = Z_0 / Q_0
    (and is strictly independent of Lambda_Q = Q_0 c / H_0) because delta_Q_halo / Z_0 = x / z_c.
    """
    if use_boltz_unified:
        a_eff = float(a_eff_unified(x_pot, z_c=z_c, K2=K2, bounded=True))
        y = max(g_bar / a_eff, 1e-30)
        mu_eff = min(1.0, 1.0 / max(nu_boltz(y), 1.0))
    else:
        a_eff = A0_SI * (1.0 + (x_pot / x0) ** 2)
        y = max(g_bar / a_eff, 1e-30)
        mu_eff = min(1.0, math.sqrt(y) / ((1.0 + y ** 0.75) ** (2.0 / 3.0)))
    arg = x_pot / z_c
    if arg > 100.0:
        log10_cosh = arg / math.log(10.0) - math.log10(2.0)
        log10_tau_yr = math.log10(R_m / C_SI / YR_S) + 0.5 * (math.log10(K2 / max(mu_eff, 1e-30)) + log10_cosh)
        return 10.0 ** min(log10_tau_yr, 30.0)
    kpp_half = K2 * math.cosh(arg)
    c_s = C_SI * math.sqrt(mu_eff / max(kpp_half, 1e-30))
    return (R_m / max(c_s, 1e-30)) / YR_S


def simulate_spherical_agn_ejection(
    R_char_m: float,
    M_bar0_kg: float,
    x_at_R: float,
    eject_frac: float = 0.50,
    z_c: float = ZC_DEFAULT,
    x0: float = X0_DEFAULT,
    nu_n: float = 1.5,
    K2: float = K2_CANONICAL,
    t_total_s: float = 2.0 * GYR_S,
    t_agn_s: float = 200.0 * MYR_S,
    n_r: int = 48,
    n_steps: int = 180,
    use_boltz_unified: bool = False,
) -> dict:
    """Solve exact 1D spherical implicit nonlinear Cosh Freeze-Out PDE during gas ejection."""
    r_max = 2.8 * R_char_m
    r = np.linspace(0.06 * R_char_m, r_max, n_r)
    dr = r[1] - r[0]
    r_mid = 0.5 * (r[:-1] + r[1:])
    idx_R = int(np.argmin(np.abs(r - R_char_m)))
    idx_m = min(idx_R, len(r_mid) - 1)

    r_s = 0.35 * R_char_m
    rho_shape = 1.0 / ((1.0 + (r / r_s) ** 2) ** 1.5)
    M_shape = np.cumsum(4.0 * math.pi * (r ** 2) * rho_shape * dr)
    rho0 = rho_shape * (M_bar0_kg / M_shape[idx_R])

    prof = 1.0 / (1.0 + (r / (0.85 * R_char_m)) ** 1.5) - 1.0 / (1.0 + (r_max / (0.85 * R_char_m)) ** 1.5)
    x_r = np.maximum(x_at_R * (prof / max(prof[idx_R], 1e-12)), 0.0)
    if use_boltz_unified:
        z_eff = z_c if math.isfinite(z_c) else ZC_UNIFIED
        a_eff_r = a_eff_unified(x_r, z_c=z_eff, K2=K2, bounded=True)
        mu_fn = lambda gm, ae: mu_boltz(gm, ae)
    else:
        a_eff_r = A0_SI * (1.0 + (x_r / x0) ** 2)
        mu_fn = lambda gm, ae: mu_exp(gm, ae, nu_n)
    ae_mid = 0.5 * (a_eff_r[:-1] + a_eff_r[1:])

    M_half_0 = np.cumsum(4.0 * math.pi * (r[:-1] ** 2) * rho0[:-1] * dr)
    g_bar_mid_0 = G_SI * M_half_0 / (r_mid ** 2)

    def solve_static_g(gb_arr):
        out = np.zeros_like(gb_arr)
        for j in range(len(gb_arr)):
            gb, ae = gb_arr[j], ae_mid[j]
            lo, hi = gb, max(gb * 50.0, math.sqrt(gb * ae) * 5.0)
            for _ in range(55):
                mid = 0.5 * (lo + hi)
                if float(mu_fn(mid, ae)) * mid < gb:
                    lo = mid
                else:
                    hi = mid
            out[j] = 0.5 * (lo + hi)
        return out

    g_eq_mid = solve_static_g(g_bar_mid_0)
    g_post_mid = solve_static_g(g_bar_mid_0 * (1.0 - eject_frac))
    m_stat = float(g_post_mid[idx_m] / g_eq_mid[idx_m])

    if eject_frac <= 1e-6:
        return {"mass_ratio_PDE": 1.0, "mass_ratio_static": 1.0, "freeze_fraction": 1.0}
    if not math.isfinite(z_c):
        return {"mass_ratio_PDE": m_stat, "mass_ratio_static": m_stat, "freeze_fraction": 0.0}

    Phi = np.zeros_like(r)
    Phi[:-1] = -np.cumsum((g_eq_mid * dr)[::-1])[::-1]

    arg_0 = np.minimum(x_r / z_c, 65.0)
    M_in = (K2 * np.cosh(arg_0)) / (2.0 * C_SI ** 2)

    dt = t_total_s / n_steps
    cs_outer = C_SI * math.sqrt(2.0 * float(mu_fn(g_eq_mid[-1], ae_mid[-1])) / K2)
    tau_outer = r_max / max(cs_outer, 1.0)
    gamma_r = np.zeros(n_r)
    n_rad = max(5, n_r // 4)
    gamma_r[-n_rad:] = np.linspace(0.0, 2.0 / tau_outer, n_rad)
    cs_loc = C_SI * np.sqrt(2.0 * np.maximum(mu_fn(np.interp(r, r_mid, g_eq_mid), a_eff_r), 1e-12) / (K2 * np.cosh(arg_0)))
    gamma_r += 0.35 * (cs_loc / R_char_m)

    Phi_prev = Phi.copy()
    m = n_r - 1
    t = 0.0
    for _ in range(n_steps):
        t += dt
        f_rem = 1.0 - eject_frac * min(1.0, t / max(t_agn_s, 1.0)) if t_agn_s > 0 else (1.0 - eject_frac)
        src = 4.0 * math.pi * G_SI * rho0[:m] * f_rem
        Phi_iter = Phi.copy()
        for _ in range(2):
            g_mid = np.diff(Phi_iter) / dr
            D_mid = (r_mid ** 2) * mu_fn(g_mid, ae_mid) / (dr * dr)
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
    m_pde = float(g_fin_mid[idx_m] / g_eq_mid[idx_m])
    frz = (m_pde - m_stat) / max(1.0 - m_stat, 1e-12)
    return {"mass_ratio_PDE": m_pde, "mass_ratio_static": m_stat, "freeze_fraction": float(frz)}


def build_2d_div_matrix(D_x: np.ndarray, D_y: np.ndarray, dx: float) -> csr_matrix:
    """Build exact 2D finite-volume symmetric matrix L representing -div(D grad Phi) with Dirichlet Phi=0."""
    N = D_x.shape[0]
    ni = N - 2
    n_tot = ni * ni
    inv_dx2 = 1.0 / (dx * dx)

    iy, ix = np.mgrid[1:N - 1, 1:N - 1]
    idx_f = ((iy - 1) * ni + (ix - 1)).ravel()

    dE = D_x[1:N - 1, 1:N - 1] * inv_dx2
    dW = D_x[1:N - 1, 0:N - 2] * inv_dx2
    dN = D_y[1:N - 1, 1:N - 1] * inv_dx2
    dS = D_y[0:N - 2, 1:N - 1] * inv_dx2

    rows = [idx_f]
    cols = [idx_f]
    vals = [(dE + dW + dN + dS).ravel()]

    mE = (ix < N - 2).ravel()
    rows.append(idx_f[mE]); cols.append(idx_f[mE] + 1); vals.append(-dE.ravel()[mE])
    mW = (ix > 1).ravel()
    rows.append(idx_f[mW]); cols.append(idx_f[mW] - 1); vals.append(-dW.ravel()[mW])
    mN = (iy < N - 2).ravel()
    rows.append(idx_f[mN]); cols.append(idx_f[mN] + ni); vals.append(-dN.ravel()[mN])
    mS = (iy > 1).ravel()
    rows.append(idx_f[mS]); cols.append(idx_f[mS] - ni); vals.append(-dS.ravel()[mS])

    return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_tot, n_tot))


def simulate_2d_ram_pressure_stripping(
    x_core: float = 2.0e-4,
    z_c: float = ZC_DEFAULT,
    L_mpc: float = 2.4,
    N: int = 50,
    t_total_myr: float = 150.0,
    strip_kpc: float = 150.0,
    n_steps: int = 24,
    use_boltz_unified: bool = False,
) -> dict:
    """Solve exact 2D implicit nonlinear Cosh Freeze-Out PDE for Bullet-type ram-pressure gas stripping."""
    L_m = L_mpc * MPC_M
    coords = np.linspace(-0.5 * L_m, 0.5 * L_m, N)
    dx = coords[1] - coords[0]
    Y, X = np.meshgrid(coords, coords, indexing="ij")
    R_grid = np.hypot(X, Y)

    r_c = 220.0 * KPC_M
    x_2d = x_core / ((1.0 + (R_grid / r_c) ** 2) ** 0.75)
    x_2d = np.maximum(x_2d - x_2d[0, N // 2], 0.0)
    if use_boltz_unified:
        z_eff = z_c if math.isfinite(z_c) else ZC_UNIFIED
        ae_2d = a_eff_unified(x_2d, z_c=z_eff, K2=K2_CANONICAL, bounded=True)
        mu_fn = lambda gm, ae: mu_boltz(gm, ae)
    else:
        ae_2d = A0_SI * (1.0 + (x_2d / X0_DEFAULT) ** 2)
        mu_fn = lambda gm, ae: mu_exp(gm, ae, 1.5)

    sig_g = 140.0 * KPC_M
    sig_s = 100.0 * KPC_M
    amp_tot = 4.0 * math.pi * G_SI * 2.5e-24

    def baryon_src(x_gas_m: float):
        rho_gas = 0.85 * np.exp(-0.5 * (((X - x_gas_m) ** 2 + Y ** 2) / (sig_g ** 2)))
        rho_gal = 0.15 * np.exp(-0.5 * ((X ** 2 + Y ** 2) / (sig_s ** 2)))
        return amp_tot * (rho_gas + rho_gal)

    def solve_static(src):
        ni = N - 2
        Phi_s = np.zeros((N, N), dtype=float)
        D_x = np.full((N, N - 1), 0.5)
        D_y = np.full((N - 1, N), 0.5)
        rhs = -src[1:-1, 1:-1].ravel()
        for _ in range(16):
            L = build_2d_div_matrix(D_x, D_y, dx)
            Phi_s[1:-1, 1:-1] = spsolve(L, rhs).reshape((ni, ni))
            gx = np.diff(Phi_s, axis=1) / dx
            gy = np.diff(Phi_s, axis=0) / dx
            gy_on_x = 0.5 * (np.pad(gy, ((0, 1), (0, 0)))[:, :-1] + np.pad(gy, ((1, 0), (0, 0)))[:, 1:])
            gx_on_y = 0.5 * (np.pad(gx, ((0, 0), (0, 1)))[:-1, :] + np.pad(gx, ((0, 0), (1, 0)))[1:, :])
            Dx_new = mu_fn(np.hypot(gx, gy_on_x) + 1e-13, 0.5 * (ae_2d[:, :-1] + ae_2d[:, 1:]))
            Dy_new = mu_fn(np.hypot(gx_on_y, gy) + 1e-13, 0.5 * (ae_2d[:-1, :] + ae_2d[1:, :]))
            D_x = 0.5 * D_x + 0.5 * Dx_new
            D_y = 0.5 * D_y + 0.5 * Dy_new
        return Phi_s

    Phi = solve_static(baryon_src(0.0))
    if not math.isfinite(z_c):
        Phi_fin = solve_static(baryon_src(-strip_kpc * KPC_M))
    else:
        arg_0 = np.minimum(x_2d / z_c, 65.0)
        M_in = (K2_CANONICAL * np.cosh(arg_0)) / (2.0 * C_SI ** 2)
        dt = (t_total_myr * MYR_S) / n_steps
        Phi_prev = Phi.copy()
        ni = N - 2
        m_int = M_in[1:-1, 1:-1].ravel()
        cs_loc = C_SI * np.sqrt(0.6 / (K2_CANONICAL * np.cosh(arg_0[1:-1, 1:-1].ravel())))
        gamma_int = 0.30 * cs_loc / r_c
        c_t2 = m_int / (dt * dt)
        c_g = gamma_int * m_int / (2.0 * dt)
        diag_t = csr_matrix((c_t2 + c_g, (np.arange(ni * ni), np.arange(ni * ni))), shape=(ni * ni, ni * ni))

        for step in range(1, n_steps + 1):
            x_gas_now = -(strip_kpc * KPC_M) * (step / n_steps)
            src_now = baryon_src(x_gas_now)[1:-1, 1:-1].ravel()
            gx = np.diff(Phi, axis=1) / dx
            gy = np.diff(Phi, axis=0) / dx
            gy_on_x = 0.5 * (np.pad(gy, ((0, 1), (0, 0)))[:, :-1] + np.pad(gy, ((1, 0), (0, 0)))[:, 1:])
            gx_on_y = 0.5 * (np.pad(gx, ((0, 0), (0, 1)))[:-1, :] + np.pad(gx, ((0, 0), (1, 0)))[1:, :])
            D_x = mu_fn(np.hypot(gx, gy_on_x), 0.5 * (ae_2d[:, :-1] + ae_2d[:, 1:]))
            D_y = mu_fn(np.hypot(gx_on_y, gy), 0.5 * (ae_2d[:-1, :] + ae_2d[1:, :]))
            L = build_2d_div_matrix(D_x, D_y, dx)
            rhs_vec = c_t2 * (2.0 * Phi[1:-1, 1:-1].ravel() - Phi_prev[1:-1, 1:-1].ravel()) + c_g * Phi_prev[1:-1, 1:-1].ravel() - src_now
            Phi_new = np.zeros_like(Phi)
            Phi_new[1:-1, 1:-1] = spsolve(diag_t + L, rhs_vec).reshape((ni, ni))
            Phi_prev = Phi
            Phi = Phi_new
        Phi_fin = Phi

    lap = (Phi_fin[2:, 1:-1] + Phi_fin[:-2, 1:-1] + Phi_fin[1:-1, 2:] + Phi_fin[1:-1, :-2] - 4.0 * Phi_fin[1:-1, 1:-1]) / (dx * dx)
    kappa_axis = lap[lap.shape[0] // 2, :]
    x_axis_kpc = coords[1:-1] / KPC_M
    ip = int(np.argmax(kappa_axis))
    if 0 < ip < len(kappa_axis) - 1:
        y0, y1, y2 = kappa_axis[ip - 1], kappa_axis[ip], kappa_axis[ip + 1]
        shift = 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2)
        x_lens_kpc = float(x_axis_kpc[ip] + shift * (dx / KPC_M))
    else:
        x_lens_kpc = float(x_axis_kpc[ip])

    return {
        "x_lens_peak_kpc": x_lens_kpc,
        "gal_lens_offset_kpc": abs(x_lens_kpc),
        "gas_lens_separation_kpc": abs(x_lens_kpc + strip_kpc),
    }
