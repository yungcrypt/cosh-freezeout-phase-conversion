"""Automated unit test suite for Paper VI (Cosh Freeze-Out & Dynamical Phase Conversion)."""

import math
import unittest

from cosh_freezeout import (
    A0_SI,
    GYR_S,
    K2_CANONICAL,
    KPC_M,
    MPC_M,
    MYR_S,
    M_SUN,
    ZC_DEFAULT,
    ZC_UNIFIED,
    a_eff_unified,
    cosh_w_and_cad2,
    mu_boltz,
    mu_exp,
    nu_boltz,
    nu_exp,
    relaxation_timescale_yr,
    simulate_2d_ram_pressure_stripping,
    simulate_spherical_agn_ejection,
    solve_cosh_u0,
)


class TestCoshFreezeOut(unittest.TestCase):
    def test_01_mu_and_nu_asymptotic_limits(self):
        """Verify deep-MOND and Newtonian asymptotic limits of mu_exp and nu_exp."""
        self.assertAlmostEqual(nu_exp(1000.0, 1.5), 1.0, places=9)
        self.assertAlmostEqual(float(mu_exp(1e5 * A0_SI, A0_SI, 1.5)), 1.0, places=6)
        self.assertLess(float(mu_exp(1e-4 * A0_SI, A0_SI, 1.5)), 1e-3)

    def test_02_subparsec_clock_protects_lyman_alpha_and_radiation_era(self):
        """At Lambda_Q = 1e10 (l_Q ~ 0.45 pc) and z_c = 5e-7, c_ad^2(z=4.2) < 1e-15 while w_Q(z=1e6) <= 5e-7."""
        Om_Q = 0.1200 / (0.6736 ** 2)
        u0 = solve_cosh_u0(K2_CANONICAL, ZC_DEFAULT, Om_Q, Lambda_Q=1.0e10)
        w4, cad4 = cosh_w_and_cad2(1.0 / 5.2, u0, ZC_DEFAULT)
        w_rad, cad_rad = cosh_w_and_cad2(1.0e-6, u0, ZC_DEFAULT)
        self.assertLess(cad4, 1.0e-15)
        self.assertLess(w4, 1.0e-15)
        self.assertLessEqual(w_rad, 5.01e-7)
        self.assertLessEqual(cad_rad, 5.01e-7)

    def test_03_hubble_clock_violates_lyman_alpha_sound_speed(self):
        """At naive Lambda_Q = 1 (Q_0 = H_0/c), c_ad^2(z=4.2) saturates at z_c = 5e-7 (> 1e-9 Lya ceiling)."""
        Om_Q = 0.1200 / (0.6736 ** 2)
        u0 = solve_cosh_u0(K2_CANONICAL, ZC_DEFAULT, Om_Q, Lambda_Q=1.0)
        _, cad4 = cosh_w_and_cad2(1.0 / 5.2, u0, ZC_DEFAULT)
        self.assertGreater(cad4, 4.9e-7)

    def test_04_exponential_timescale_separation_spiral_vs_cluster(self):
        """At z_c = 5e-7, spiral relaxation is < 0.05 Myr while cluster relaxation exceeds 100 Gyr."""
        tau_spiral = relaxation_timescale_yr(10.0 * KPC_M, 1.5e-6, 5.0e-11, z_c=ZC_DEFAULT)
        tau_cluster = relaxation_timescale_yr(0.85 * MPC_M, 1.5e-5, 2.0e-11, z_c=ZC_DEFAULT)
        self.assertLess(tau_spiral, 5.0e4)
        self.assertGreater(tau_cluster, 1.0e11)

    def test_05_discrete_equilibrium_zero_ejection_invariance(self):
        """Zero gas ejection preserves M/M_0 = 1.000000 identically."""
        res = simulate_spherical_agn_ejection(0.85 * MPC_M, 2.5e13 * M_SUN, 2.0e-5, eject_frac=0.0)
        self.assertAlmostEqual(res["mass_ratio_PDE"], 1.0, places=9)

    def test_06_spiral_galaxy_relaxes_to_pure_water_rar(self):
        """Spiral galaxy (x = 6e-7) relaxes to 0% frozen (pure static Water RAR) within 10 Myr."""
        res = simulate_spherical_agn_ejection(
            10.0 * KPC_M, 5.0e10 * M_SUN, 6.0e-7,
            eject_frac=0.50, z_c=ZC_DEFAULT, t_total_s=10.0 * MYR_S, t_agn_s=2.0 * MYR_S,
        )
        self.assertLess(abs(res["freeze_fraction"]), 0.03)
        self.assertAlmostEqual(res["mass_ratio_PDE"], res["mass_ratio_static"], delta=0.015)

    def test_07_cluster_agn_ejection_freezes_potential_for_2gyr(self):
        """Low-mass cluster (x = 1.5e-5) retains > 95% frozen potential 2.0 Gyr after 50% AGN gas ejection."""
        res = simulate_spherical_agn_ejection(
            0.85 * MPC_M, 2.5e13 * M_SUN, 1.5e-5,
            eject_frac=0.50, z_c=ZC_DEFAULT, t_total_s=2.0 * GYR_S, t_agn_s=200.0 * MYR_S,
        )
        self.assertGreater(res["freeze_fraction"], 0.95)

    def test_08_static_limit_zc_inf_recovers_instantaneous_mond(self):
        """Setting z_c = inf recovers exact static post-ejection MOND (0% freeze)."""
        res = simulate_spherical_agn_ejection(
            0.85 * MPC_M, 2.5e13 * M_SUN, 2.0e-5, eject_frac=0.50, z_c=float("inf"),
        )
        self.assertAlmostEqual(res["freeze_fraction"], 0.0, places=9)

    def test_09_2d_bullet_ram_pressure_stripping_locks_onto_galaxies(self):
        """2D Bullet stripping keeps lensing peak within < 5 kpc of galaxies while static MOND lags > 45 kpc (>3x Clowe+06 bound)."""
        r_stat = simulate_2d_ram_pressure_stripping(x_core=2.0e-4, z_c=float("inf"), N=55, n_steps=20)
        r_cosh = simulate_2d_ram_pressure_stripping(x_core=2.0e-4, z_c=3.0e-6, N=55, n_steps=20)
        self.assertGreater(r_stat["gal_lens_offset_kpc"], 45.0)
        self.assertLess(r_cosh["gal_lens_offset_kpc"], 5.0)
        self.assertGreater(r_cosh["gas_lens_separation_kpc"], 145.0)

    def test_10_2d_shallow_dwarf_merger_tracks_stripped_gas(self):
        """In a shallow dwarf well (x = 1.5e-6), 2D stripping shows no freeze-out and tracks stripped gas."""
        r_dw = simulate_2d_ram_pressure_stripping(x_core=1.5e-6, z_c=3.0e-6, N=38, n_steps=16)
        self.assertGreater(r_dw["gal_lens_offset_kpc"], 80.0)

    def test_11_unified_2scale_spiral_relaxes_and_cluster_freezes(self):
        """Minimal 2-scale action (mu_boltz + Unified Inertia z_c=3.145e-7) gives 0% spiral freeze, >98% cluster freeze, and kappa=1/K_2."""
        self.assertAlmostEqual(float(a_eff_unified(1.0, z_c=ZC_UNIFIED)) / A0_SI, 1.0 / K2_CANONICAL, delta=0.05)
        self.assertAlmostEqual(nu_boltz(1000.0), 1.0, places=9)
        self.assertGreater(float(mu_boltz(0.5 * A0_SI, A0_SI)), 0.35)
        sp = simulate_spherical_agn_ejection(
            10.0 * KPC_M, 5.0e10 * M_SUN, 6.0e-7,
            eject_frac=0.50, z_c=ZC_UNIFIED, t_total_s=10.0 * MYR_S, t_agn_s=2.0 * MYR_S,
            use_boltz_unified=True,
        )
        cl = simulate_spherical_agn_ejection(
            0.85 * MPC_M, 2.5e13 * M_SUN, 1.5e-5,
            eject_frac=0.50, z_c=ZC_UNIFIED, t_total_s=2.0 * GYR_S, t_agn_s=200.0 * MYR_S,
            use_boltz_unified=True,
        )
        self.assertLess(abs(sp["freeze_fraction"]), 0.03)
        self.assertGreater(cl["freeze_fraction"], 0.98)

    def test_12_unified_2scale_2d_bullet_locks_and_dwarf_tracks_gas(self):
        """Native 2D PDE under 2-scale action at single z_c=3.145e-7 locks Bullet (<6 kpc) and drags dwarf (>100 kpc)."""
        r_bul = simulate_2d_ram_pressure_stripping(x_core=2.0e-4, z_c=ZC_UNIFIED, N=54, n_steps=20, use_boltz_unified=True)
        r_dw = simulate_2d_ram_pressure_stripping(x_core=1.5e-6, z_c=ZC_UNIFIED, N=44, n_steps=16, use_boltz_unified=True)
        self.assertLess(r_bul["gal_lens_offset_kpc"], 6.0)
        self.assertGreater(r_bul["gas_lens_separation_kpc"], 144.0)
        self.assertGreater(r_dw["gal_lens_offset_kpc"], 100.0)


if __name__ == "__main__":
    unittest.main()
