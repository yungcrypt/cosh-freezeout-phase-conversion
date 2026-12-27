# Why Don't Black-Hole Eruptions Erase Modified-Gravity Cluster Halos — And Why Don't Dark Condensates Double-Count Spiral Galaxies?

For twenty years, relativistic modified-gravity theories (like Bekenstein's TeVeS and Skordis & Złośnik's Aether–Scalar–Tensor theory, AeST) have faced a brutal three-way catch-22 between **galaxies**, **galaxy clusters**, and **the early universe**:

1. **In the early universe (CMB & Lyman-$\alpha$ forest):** The scalar field's temporal condensate ($Q = A^\mu\nabla_\mu\phi$) has to act like razor-cold, collisionless dust ($c_{\rm ad}^2 \lesssim 10^{-9}$) so small-scale hydrogen clouds at $z \approx 4$ survive.
2. **In spiral galaxies:** If that cold condensate *also* stayed trapped inside shallow disk galaxies while spatial MOND gravity acted on the stars and gas, it would **double-count** every rotation curve in the SPARC catalog.
3. **In galaxy clusters (REXCESS & the Bullet Cluster):** When a supermassive black hole (AGN) blasts 40–50% of the X-ray gas out of a low-mass cluster — or when ram pressure strips 85% of the gas backward in the Bullet Cluster — any *instantaneous* baryon-only gravity law loses mass right along with the gas, creating a glaring $r = -0.82$ residual against measured gas fractions.

In our new paper (**Paper VI**), we derived the exact nonlinear time-dependent wave-relaxation PDE directly from the covariant AeST action — without adding a single new field — and uncovered an exponential phase transition hiding in plain sight: **Hyperbolic Freeze-Out**.

---

## 1. One Hyperbolic Potential, Eight Orders of Magnitude in Relaxation Time

To keep the early universe stable, AeST uses a hyperbolic cosine potential:
$$\mathcal{K}(Q) = 2\mathcal{K}_2\mathcal{Z}_0^2\!\left[\cosh\!\left(\frac{Q - Q_0}{\mathcal{Z}_0}\right) - 1\right].$$

When you take the second derivative to find the scalar field's **effective temporal inertia** inside a gravitational well of dimensionless depth $x = |\Phi|/c^2$, you get an exponential wall:
$$\mathcal{K}''(Q) = 2\mathcal{K}_2\cosh\!\left(\frac{x}{z_c}\right), \qquad z_c \equiv \frac{\mathcal{Z}_0}{Q_0}.$$

At $z_c = 5.0\times 10^{-7}$ and canonical stiffness $\mathcal{K}_2 = \frac{1}{2}(a_0/cH_0)^2 = 0.01681$:
- **Solar Wide Binaries ($x = 3\times 10^{-7}$):** $\tau_{\rm WW} < 1\;\mathrm{yr}$.
- **SPARC Spiral Galaxies ($x = 1.5\times 10^{-6}$):** $\tau_{\rm WW} = 19{,}200\;\mathrm{yr}$ — **10,000× faster** than a galaxy's orbital time! Any transient condensate excess radiates away almost instantly, leaving a **100% pure static baryonic RAR (`0.0%` frozen, zero double-counting)**.
- **Galaxy Clusters ($x \ge 1.5\times 10^{-5}$):** $x/z_c \ge 30 \implies \cosh(x/z_c) > 10^{12} \implies \tau_{\rm WW} > 1{,}500\;\mathrm{Gyr}$ ($>100\times$ the age of the universe!).

---

## 2. Curing All 31 REXCESS Clusters & 2D Bullet Stripping With Zero Per-Cluster Tuning

We built unconditionally stable implicit 1D spherical and 2D Cartesian nonlinear PDE solvers and tested both regimes directly:
- **31 Blind REXCESS X-Ray Clusters:** Evolving a $200\;\mathrm{Myr}$ AGN gas outflow for $2.0\;\mathrm{Gyr}$ collapses the gas-depletion correlation from **$r = -0.815$ down to $r = -0.007$**, cutting $\chi^2_{\rm red}$ in half (`2.18 -> 0.95` under the wide-binary-safe $\nu_{1.5}$ transition; `1.52 -> 0.50` under McGaugh RAR).
- **2D Real-Time Bullet Cluster Stripping:** Stripping 85% of the X-ray gas `-150 kpc` over `150 Myr` drags static zero-inertia MOND back to `-72.7 kpc` (falsified), whereas **Hyperbolic Freeze-Out locks the 2D weak-lensing peak at `+0.87 kpc` right on the collisionless galaxies** — while automatically turning *off* in a shallow dwarf-galaxy collision (`-117.1 kpc`).

---

## 3. The Sub-Parsec Clock Theorem & A Sharp eROSITA/Euclid Prediction

Feeding the exact time-dependent hyperbolic sound speed $c_{\rm ad}^2(a)$ into our relativistic Boltzmann Lyman-$\alpha$ solver ($z = 4.2$, $k \le 15\,h\,\mathrm{Mpc}^{-1}$) revealed a clean symmetry: halo freeze-out is strictly invariant under $Q_0$, whereas cosmological saturation scales as $\Lambda_Q^{-2}$ ($\Lambda_Q \equiv Q_0 c/H_0$). Setting a sub-parsec condensate clock ($\Lambda_Q \ge 10^{10}$, wavelength $\ell_Q \le 0.45\;\mathrm{pc}$) suppresses $c_{\rm ad}^2(z=4.2)$ to $6.6\times 10^{-17}$ and passes Lyman-$\alpha$ cleanly ($T^2(5\,h\,\mathrm{Mpc}^{-1}) = 0.985$).

Best of all, Hyperbolic Freeze-Out makes a razor-sharp prediction that **neither $\Lambda$CDM nor static MOND makes**: right at the galaxy-group cliff $M_{500} \approx (3\text{--}8)\times 10^{13}\,M_\odot$, recently AGN-blasted groups ($<0.5\;\mathrm{Gyr}$) stay frozen at high lensing mass while anciently depleted groups ($>3\;\mathrm{Gyr}$) thaw — an age-correlated bifurcation directly testable with **eROSITA + Euclid** group weak lensing.
