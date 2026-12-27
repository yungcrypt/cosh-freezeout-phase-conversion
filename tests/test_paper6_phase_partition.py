"""Automated unit test suite for Paper VI's Complementary Water-Wind Phase Partition
and Moving-Merger / Cluster-Assembly Failure Audits (Items 2, 20, 21, 22)."""

import math
import unittest
import numpy as np

from cosh_freezeout import K2_CANONICAL, ZC_DEFAULT, solve_cosh_u0
from phase_partition import (
    OMEGA_Q,
    a_eff_attenuating,
    c_eff2_wind,
    evaluate_clash_13bins_complementary,
    run_conservative_cluster_assembly_diagnostic,
    run_moving_bullet_static_freezeout_diagnostic,
    run_multistream_vlasov_bullet_merger,
    run_single_stream_euler_collision_diagnostic,
    run_spherical_nbody_collapse_dichotomy,
    x0_from_cmax,
)


class TestPaper6PhasePartition(unittest.TestCase):
    def test_01_eq7_u0_exact_factor_consistency(self):
        """Verify exact FLRW u_0 = 3 Omega_Q / (K_2 z_c Lambda_Q^2) (~9.42e7 at Lambda_Q=1, zero factor-of-2 mismatch)."""
        Om_Q = 0.1200 / (0.6736 ** 2)
        u0_num = solve_cosh_u0(K2_CANONICAL, ZC_DEFAULT, Om_Q, Lambda_Q=1.0)
        u0_ana = 3.0 * Om_Q / (K2_CANONICAL * ZC_DEFAULT)
        self.assertAlmostEqual(u0_num / u0_ana, 1.0, delta=0.01)

    def test_02_static_aether_freezeout_fails_moving_bullet_merger(self):
        """Item 2 diagnostic: fixed-Aether Cosh Freeze-Out stalls > 300 kpc behind 3000 km/s moving galaxies."""
        r_un = run_moving_bullet_static_freezeout_diagnostic(3000.0, boosted_ic=False)
        r_bo = run_moving_bullet_static_freezeout_diagnostic(3000.0, boosted_ic=True)
        self.assertLess(r_un["offset_from_gal_kpc"], -400.0)
        self.assertLess(r_bo["offset_from_gal_kpc"], -300.0)
        self.assertGreater(r_bo["max_amp_ratio"], 2.0)

    def test_03_static_aether_freezeout_fails_cluster_assembly(self):
        """Item 20 diagnostic: conservative d/dt[sinh(x/z_c)] freezes clusters prematurely below 75% equilibrium."""
        r = run_conservative_cluster_assembly_diagnostic(z_c=3.15e-7)
        self.assertLess(r["eq_fraction"], 0.60)

    def test_04_single_stream_euler_advection_shocks_in_headon_bullet(self):
        """Single-stream covariant Euler-Cosh fluid forms a shock near x ~ -50 kpc with near-zero velocity at galaxies."""
        r = run_single_stream_euler_collision_diagnostic()
        self.assertLess(r["x_shock_peak_kpc"], 0.0)
        self.assertGreater(r["shock_peak_rho_over_crit"], 3.0e4)
        self.assertLess(r["v_at_gal_pos_kms"], 50.0)

    def test_05_multistream_vlasov_wind_passes_headon_moving_bullet(self):
        """Complementary multi-stream Vlasov Wind (c_max=650 km/s, rho_max=1000 rc) crosses cleanly (< 5 kpc offset, >90% crossing)."""
        r = run_multistream_vlasov_bullet_merger(c_max_kms=650.0, rho_max_rc=1000.0, n=6)
        self.assertLess(abs(r["offset_from_gal_kpc"]), 5.0)
        self.assertGreater(r["frac_sub_crossing_gt100kpc"], 0.90)

    def test_06_live_spherical_collapse_cluster_assembles_spiral_suppressed(self):
        """Live self-gravitating collapse retains > 85% CDM cluster mass while suppressing spiral Wind below 5% inside 20 kpc."""
        cl_cdm = run_spherical_nbody_collapse_dichotomy(3.0e14, 2000.0, 1000.0, False)
        cl_bar = run_spherical_nbody_collapse_dichotomy(3.0e14, 2000.0, 1000.0, True, c_max_kms=600.0, rho_max_rc=1000.0, n=6)
        sp_cdm = run_spherical_nbody_collapse_dichotomy(5.0e11, 120.0, 20.0, False)
        sp_bar = run_spherical_nbody_collapse_dichotomy(5.0e11, 120.0, 20.0, True, c_max_kms=600.0, rho_max_rc=1000.0, n=6)
        self.assertGreater(cl_bar["M_frac_in_probe"] / cl_cdm["M_frac_in_probe"], 0.85)
        self.assertLess(sp_bar["M_frac_in_probe"] / sp_cdm["M_frac_in_probe"], 0.05)

    def test_07_lyman_alpha_linear_and_nonlinear_filaments_cold(self):
        """At c_max=600-700 km/s, rho_max=1000 rc, n=6: linear c_ad^2(4.2) < 1e-12 and delta=5 filament < 1e-8."""
        rho_bg = OMEGA_Q * ((1.0 + 4.2) ** 3)
        rho_fil = 6.0 * rho_bg
        self.assertLess(c_eff2_wind(rho_bg, 650.0, 1000.0, 6), 1.0e-12)
        self.assertLess(c_eff2_wind(rho_fil, 650.0, 1000.0, 6), 1.0e-8)

    def test_08_complementary_water_attenuation_clears_clash_without_turnaround_cut(self):
        """Complementary s=-1 Water a_eff(x) = a_0/[1+(x/x_0)^2] improves 13-bin CLASH over NFW with zero 2 R_200 cut."""
        R_mpc = np.array([0.0381, 0.0714, 0.1047, 0.1537, 0.2256, 0.3312, 0.4861, 0.7135, 1.0473, 1.5372, 2.2562, 3.3117, 4.8609])
        sig_obs = np.array([333.83, 233.37, 213.69, 161.39, 132.83, 77.066, 50.490, 32.684, 22.942, 13.702, 8.799, 5.148, 3.749])
        sig_err = np.array([23.908, 15.797, 13.791, 13.107, 10.728, 6.4130, 4.5280, 3.3206, 2.6601, 2.0940, 1.874, 1.825, 2.142])
        res = evaluate_clash_13bins_complementary(R_mpc, sig_obs, sig_err, c_max_kms=650.0)
        self.assertLess(res["chi2_comp"], res["chi2_nfw"])
        self.assertLess(res["chi2_comp"], 14.0)
        self.assertLess(res["boost_core"], 1.03)
        self.assertGreater(a_eff_attenuating(1e-7, 650.0) / a_eff_attenuating(0.0, 650.0), 0.999)
        self.assertAlmostEqual(x0_from_cmax(650.0), ((650e3) / 2.99792458e8) ** 2, places=12)


if __name__ == "__main__":
    unittest.main()
