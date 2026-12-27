# Complementary Water–Wind Phase Partition and Moving-Merger Audits (Paper VI)

**Author:** Peyton Randolph Barrett (`p@eftc.us`) — *Independent Theoretical Physics Research*

Standalone reproduction repository and Physical Review D manuscript for **Paper VI**:
*From Static Freeze-Out Obstructions to Complementary Phase Partition: Multi-Stream Collisionless Condensates and Attenuating Modified Gravity Across Moving Cluster Mergers, Cluster Lensing, and Spiral Galaxies*.

## Summary of Results
1. **Honest Obstruction Audits of Single-Field AeST Shortcuts:**
   - **Static-Aether Cosh Freeze-Out FAILS Moving Mergers & Assembly:** When subcluster galaxies actually move at $3000\;\mathrm{km\,s^{-1}}$, fixed-Aether freeze-out stalls `-460.2 kpc` behind (unboosted) or `-355.2 kpc` behind with `2.97×` distortion (boosted), and conservative Noether evolution freezes assembling clusters prematurely at `45.5–67.0%` of equilibrium.
   - **Single-Stream Covariant Aether Advection Shocks in Head-On Mergers:** Restoring $\vec{v}_A = -(c/Q_0)\nabla\varphi$ fixes free-flight translation (`-0.1 kpc`) and cluster assembly, yet fails head-on 10:1 Bullet collisions via a `5×` density shock at `x = -51.1 kpc` (`0%` crossing).
   - **FLRW Clock Correction:** Corrected the factor-of-2 typo in Eq. (2) ($u_0 \simeq 3\Omega_Q / (\mathcal{K}_2 z_c \Lambda_Q^2)$).
2. **Verified Complementary *Water–Wind* Phase Partition:**
   - Multi-stream collisionless *Wind* ($m_\chi \gg 10^{-19}\;\mathrm{eV}$, $\sigma/m \approx 0$) with bounded latent-enthalpy barrier $\Phi_{\rm rep}(\rho_W) = c_{\max}^2 u^6/(1+u^6)$ ($c_{\max} \approx 600\text{--}700\;\mathrm{km\,s^{-1}}$, $\rho_{\max} = 1000\,\rho_{\rm crit}$) paired with attenuating ($s = -1$) Boltzmann *Water* $a_{\rm eff}(x) = a_0[1+(x/x_0)^2]^{-1}$ sharing $x_0 \equiv c_{\max}^2/c^2$:
     - **Head-On 10:1 Moving Bullet N-Body Merger (`12,000` particles, `3000 km/s`):** `-0.20 kpc` offset, `95.5%` crossing!
     - **Live Self-Gravitating Spherical Collapse:** Clusters retain `91.6–97.6%` of CDM mass; spirals retain `0.0%` *Wind* inside `< 20 kpc`!
     - **13-Bin Umetsu+16 CLASH Lensing (ZERO $2 R_{200}$ cut!):** `χ²(13) = 11.96` (`0.0456 dex`, improving on pure NFW `17.77` and un-attenuated `914.91`)!
     - **83 SPARC Spirals:** `0.1261 dex` (zero double-counting)!
     - **Lyman-$\alpha$ (`z = 4.2`):** linear $c_{\rm ad}^2 = 6.3\times 10^{-14}$ and nonlinear $\delta = 5$ filament $c_{\rm eff}^2 = 2.9\times 10^{-9}$.

## Reproduction
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 scripts/generate_paper6_figures.py
```
