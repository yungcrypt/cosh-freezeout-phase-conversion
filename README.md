# Hyperbolic Freeze-Out and Dynamical Phase Conversion in Relativistic AeST Gravity (Paper VI)

**Author:** Peyton Randolph Barrett (`p@eftc.us`, *Independent Theoretical Physics Research*)

Companion simulation, PDE solver, and verification repository for **Paper VI**: *Hyperbolic Freeze-Out and Dynamical Phase Conversion in Relativistic Aether–Scalar–Tensor Gravity: Resolving AGN-Depleted Cluster Scaling, Ram-Pressure Stripping, and Galactic Halo Double-Counting*.

## Core Findings
- **Exponential Relaxation Horizon (`src/cosh_freezeout.py`):** Derives the exact nonlinear time-dependent scalar Euler–Lagrange PDE from the UV-stabilized hyperbolic AeST potential $\mathcal{K}(Q) = 2\mathcal{K}_2\mathcal{Z}_0^2[\cosh((Q-Q_0)/\mathcal{Z}_0)-1]$. At canonical stiffness $\mathcal{K}_2 = 0.01681$ and $z_c \equiv \mathcal{Z}_0/Q_0 = 5.0\times 10^{-7}$, scalar temporal inertia $\mathcal{K}''(Q) = 2\mathcal{K}_2\cosh(x/z_c)$ yields fast relaxation in SPARC spirals ($\tau_{\rm WW} = 19.2\;\mathrm{kyr}$, `0.0%` frozen potential, zero galactic double-counting) and $>10^3\;\mathrm{Gyr}$ freeze-out in clusters.
- **31 Blind REXCESS Clusters (`experiments/02_rexcess31_agn_depletion_resolution.py`):** Eliminates the AGN gas-depletion correlation ($r = -0.815 \to -0.007$), dropping $\chi^2_{\rm red}$ from `2.18 -> 0.95` (wide-binary-safe $\nu_{1.5}$) and `1.52 -> 0.50` (McGaugh $\nu_1$) with zero per-cluster tuning, while predicting an eROSITA/Euclid group-scale AGN hysteresis cliff at $M_{500} \approx (3\text{--}8)\times 10^{13}\,M_\odot$.
- **2D Real-Time Bullet Cluster Stripping (`experiments/03_2d_bullet_ram_pressure_stripping.py`):** Implicit 2D nonlinear PDE locks the weak-lensing convergence peak to `+0.87 kpc` on the collisionless galaxies after `-150 kpc` ram-pressure gas stripping (`150 Myr`), vs. `-72.7 kpc` in static MOND and `-117.1 kpc` in shallow dwarf mergers.
- **Sub-Parsec Clock Unification (`experiments/04_subparsec_clock_boltzmann_lya_unification.py`):** Full relativistic Boltzmann Lyman-$\alpha$ audit ($z = 4.2$, $k \le 15\,h\,\mathrm{Mpc}^{-1}$) proves that sub-parsec condensate clock normalization $\Lambda_Q \equiv Q_0 c/H_0 \ge 10^{10}$ ($\ell_Q \le 0.45\;\mathrm{pc}$) leaves halo freeze-out invariant while suppressing $c_{\rm ad}^2(z=4.2)$ to $6.6\times 10^{-17}$ ($T^2(5\,h\,\mathrm{Mpc}^{-1}) = 0.985$).

## Quick Start & Automated Verification (`10/10` Tests)
```bash
./scripts/run.sh --test
./scripts/run.sh scripts/generate_paper6_figures.py
```
