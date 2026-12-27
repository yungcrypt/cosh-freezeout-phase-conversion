#!/usr/bin/env python3
"""Pure-Python PDF 1.4 vector figure generator for upgraded Paper VI:
Complementary Water-Wind Phase Partition and Moving-Merger / Assembly Audits.

Generates three publication-grade vector PDF figures inside paper/:
  1. fig1_cosh_horizon_and_lya_clock.pdf   (Moving Bullet offsets + Live N-Body Collapse Dichotomy)
  2. fig2_rexcess31_agn_resolution_and_hysteresis.pdf  (13-Bin CLASH Weak Lensing + Complementary Partition Curve)
  3. fig3_2d_bullet_ram_pressure_stripping.pdf         (Lyman-alpha Linear/Filament Coldness + 83 SPARC RMS)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
sys.path.insert(0, str(ROOT / "src"))

from phase_partition import (
    OMEGA_Q,
    a_eff_attenuating,
    c_eff2_wind,
    evaluate_clash_13bins_complementary,
    x0_from_cmax,
)


def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class PDFCanvas:
    def __init__(self, width: float, height: float) -> None:
        self.w = width
        self.h = height
        self.ops: list[str] = []

    def color_stroke(self, r: float, g: float, b: float) -> None:
        self.ops.append(f"{r:.3f} {g:.3f} {b:.3f} RG")

    def color_fill(self, r: float, g: float, b: float) -> None:
        self.ops.append(f"{r:.3f} {g:.3f} {b:.3f} rg")

    def linewidth(self, lw: float) -> None:
        self.ops.append(f"{lw:.2f} w")

    def dash(self, pattern: str = "") -> None:
        self.ops.append(f"[{pattern}] 0 d")

    def line(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.ops.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")

    def polyline(self, pts: list[tuple[float, float]]) -> None:
        if len(pts) < 2:
            return
        cmd = [f"{pts[0][0]:.2f} {pts[0][1]:.2f} m"]
        for x, y in pts[1:]:
            cmd.append(f"{x:.2f} {y:.2f} l")
        cmd.append("S")
        self.ops.append(" ".join(cmd))

    def rect(self, x: float, y: float, w: float, h: float, fill: bool = False, stroke: bool = True) -> None:
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.ops.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re {op}")

    def circle(self, cx: float, cy: float, r: float, fill: bool = True, stroke: bool = True) -> None:
        k = 0.55228475 * r
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.ops.append(
            f"{cx + r:.2f} {cy:.2f} m "
            f"{cx + r:.2f} {cy + k:.2f} {cx + k:.2f} {cy + r:.2f} {cx:.2f} {cy + r:.2f} c "
            f"{cx - k:.2f} {cy + r:.2f} {cx - r:.2f} {cy + k:.2f} {cx - r:.2f} {cy:.2f} c "
            f"{cx - r:.2f} {cy - k:.2f} {cx - k:.2f} {cy - r:.2f} {cx:.2f} {cy - r:.2f} c "
            f"{cx + k:.2f} {cy - r:.2f} {cx + r:.2f} {cy - k:.2f} {cx + r:.2f} {cy:.2f} c {op}"
        )

    def text(self, x: float, y: float, s: str, size: float = 8.0, bold: bool = False, align: str = "left", angle_deg: float = 0.0) -> None:
        font = "/F2" if bold else "/F1"
        est_w = len(s) * size * (0.53 if bold else 0.49)
        if align == "center" and angle_deg == 0.0:
            x -= 0.5 * est_w
        elif align == "right" and angle_deg == 0.0:
            x -= est_w
        if angle_deg == 0.0:
            self.ops.append(f"BT {font} {size:.1f} Tf {x:.2f} {y:.2f} Td ({esc(s)}) Tj ET")
        else:
            rad = math.radians(angle_deg)
            cs, sn = math.cos(rad), math.sin(rad)
            if align == "center":
                x -= 0.5 * est_w * cs
                y -= 0.5 * est_w * sn
            self.ops.append(f"BT {font} {size:.1f} Tf {cs:.4f} {sn:.4f} {-sn:.4f} {cs:.4f} {x:.2f} {y:.2f} Tm ({esc(s)}) Tj ET")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = "\n".join(self.ops).encode("latin-1")
        objs = [
            b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
            b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
            f"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.1f} {self.h:.1f}] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >> endobj\n".encode("ascii"),
            b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
            b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> endobj\n",
            f"6 0 obj << /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream\nendobj\n",
        ]
        out = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for o in objs:
            offsets.append(len(out))
            out.extend(o)
        xref_pos = len(out)
        out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        out.extend(f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
        path.write_bytes(out)


def draw_axes(c: PDFCanvas, x0: float, y0: float, w: float, h: float, title: str, xlabel: str, ylabel: str) -> None:
    c.color_stroke(0.15, 0.15, 0.15)
    c.linewidth(0.9)
    c.dash("")
    c.rect(x0, y0, w, h, fill=False, stroke=True)
    c.color_fill(0.10, 0.10, 0.10)
    c.text(x0 + 0.5 * w, y0 + h + 7.0, title, size=8.3, bold=True, align="center")
    c.text(x0 + 0.5 * w, y0 - 24.0, xlabel, size=7.8, align="center")
    c.text(x0 - 33.0, y0 + 0.5 * h, ylabel, size=7.8, align="center", angle_deg=90.0)


def make_fig1() -> None:
    """Fig 1: (a) Moving 3000 km/s Bullet Offset Comparison; (b) Live N-Body Collapse Dichotomy."""
    c = PDFCanvas(540.0, 230.0)

    # Panel (a): Horizontal bar chart of |offset from moving galaxies| (kpc) across 4 models
    x0, y0, w, h = 50.0, 38.0, 208.0, 165.0
    models = [
        ("Static Cosh (0 IC)", 460.2, (0.82, 0.18, 0.18), "FAIL (-460 kpc)"),
        ("Static Cosh (boost)", 355.2, (0.86, 0.36, 0.14), "FAIL (-355 kpc)"),
        ("1-Stream Euler", 281.3, (0.78, 0.52, 0.12), "SHOCK (0% cross)"),
        ("Vlasov Wind (new)", 0.2, (0.10, 0.58, 0.28), "PASS (-0.2 kpc, 95.5%)"),
    ]
    c.color_fill(0.87, 0.96, 0.89)
    c.rect(x0, y0, w * (15.0 / 520.0), h, fill=True, stroke=False)
    row_h = h / len(models)
    for idx, (lab, val, col, note) in enumerate(models):
        yc = y0 + h - (idx + 0.5) * row_h
        bh = row_h * 0.48
        bw = max(3.0, w * (val / 520.0))
        c.color_fill(*col); c.color_stroke(0.15, 0.15, 0.15); c.linewidth(0.6)
        c.rect(x0, yc - 0.5 * bh, bw, bh, fill=True, stroke=True)
        c.color_fill(0.10, 0.10, 0.10)
        c.text(x0 + 4.0, yc + 0.5 * bh + 3.0, lab, size=6.6, bold=True)
        if val > 200.0:
            c.color_fill(1.0, 1.0, 1.0)
            c.text(x0 + bw - 4.0, yc - 2.5, note, size=6.1, bold=True, align="right")
        else:
            c.color_fill(0.08, 0.45, 0.20)
            c.text(x0 + bw + 5.0, yc - 2.5, note, size=6.3, bold=True)

    draw_axes(c, x0, y0, w, h, "(a) Moving Bullet Merger (v = 3000 km/s)", "Lensing-Galaxy Offset |dx| (kpc)", "")
    c.color_fill(0.10, 0.10, 0.10)
    for xt in (0, 100, 200, 300, 400, 500):
        tx = x0 + w * (xt / 520.0)
        c.line(tx, y0, tx, y0 + 3.5); c.text(tx, y0 - 11.0, str(xt), size=6.8, align="center")

    # Panel (b): Live 1D Spherical N-Body Collapse Retention (%) — CDM vs Bounded-Barrier Wind
    x1, y1, w1, h1 = 315.0, 38.0, 208.0, 165.0
    cats = [
        ("Spiral 5e11", 94.4, 0.0),
        ("Cluster 3e14", 98.3, 90.0),
        ("Cluster 1e15", 98.3, 95.9),
    ]
    def by(pct): return y1 + h1 * (pct / 112.0)

    slot = w1 / len(cats)
    for i, (lab, cdm_v, bar_v) in enumerate(cats):
        xc = x1 + (i + 0.5) * slot
        bw = 20.0
        # CDM bar (grey)
        c.color_fill(0.68, 0.70, 0.74); c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.6)
        c.rect(xc - bw - 2.0, y1, bw, by(cdm_v) - y1, fill=True, stroke=True)
        # Barrier Wind bar (blue / green)
        col = (0.82, 0.22, 0.22) if bar_v < 5.0 else (0.10, 0.50, 0.80)
        c.color_fill(*col)
        bh = max(2.5, by(bar_v) - y1)
        c.rect(xc + 2.0, y1, bw, bh, fill=True, stroke=True)
        c.color_fill(0.10, 0.10, 0.10)
        c.text(xc, y1 - 11.0, lab, size=6.6, bold=True, align="center")
        c.text(xc - 0.5 * bw - 2.0, by(cdm_v) + 3.0, f"{cdm_v:.0f}%", size=6.0, align="center")
        c.text(xc + 0.5 * bw + 2.0, y1 + bh + 3.0, f"{bar_v:.1f}%", size=6.2, bold=True, align="center")

    draw_axes(c, x1, y1, w1, h1, "(b) Live Self-Gravitating Collapse", "Halo Mass Class (M_sun)", "Enclosed Mass Fraction (%)")
    for pt in (0, 25, 50, 75, 100):
        ty = by(pt); c.line(x1, ty, x1 + 3.5, ty); c.text(x1 - 4.0, ty - 2.5, f"{pt}%", size=6.6, align="right")
    c.color_fill(0.45, 0.45, 0.48); c.text(x1 + 6.0, y1 + h1 - 11.0, "Grey: Pure CDM", size=6.1, bold=True)
    c.color_fill(0.10, 0.50, 0.80); c.text(x1 + 6.0, y1 + h1 - 21.0, "Blue/Red: Barrier Wind", size=6.1, bold=True)

    c.save(PAPER / "fig1_cosh_horizon_and_lya_clock.pdf")


def make_fig2() -> None:
    """Fig 2: (a) 13-Bin Umetsu+16 CLASH Weak Lensing (ZERO 2 R_200 cut); (b) Complementary Phase Partition."""
    c = PDFCanvas(540.0, 230.0)

    # Panel (a): CLASH 13-bin Sigma(R)
    R_mpc = np.array([0.0381, 0.0714, 0.1047, 0.1537, 0.2256, 0.3312, 0.4861, 0.7135, 1.0473, 1.5372, 2.2562, 3.3117, 4.8609])
    sig_obs = np.array([333.83, 233.37, 213.69, 161.39, 132.83, 77.066, 50.490, 32.684, 22.942, 13.702, 8.799, 5.148, 3.749])
    sig_err = np.array([23.908, 15.797, 13.791, 13.107, 10.728, 6.4130, 4.5280, 3.3206, 2.6601, 2.0940, 1.874, 1.825, 2.142])
    r600 = evaluate_clash_13bins_complementary(R_mpc, sig_obs, sig_err, 600.0)
    r700 = evaluate_clash_13bins_complementary(R_mpc, sig_obs, sig_err, 700.0)

    x0, y0, w, h = 50.0, 38.0, 208.0, 165.0
    lx1, lx2 = math.log10(0.03), math.log10(6.5)
    ly1, ly2 = math.log10(1.0), math.log10(600.0)

    def px(r): return x0 + w * (math.log10(r) - lx1) / (lx2 - lx1)
    def py(s): return y0 + h * (math.log10(max(s, 1.0)) - ly1) / (ly2 - ly1)

    c.color_stroke(0.55, 0.55, 0.55); c.linewidth(1.2); c.dash("4 2")
    c.polyline([(px(R_mpc[i]), py(r700["sig_nfw"][i])) for i in range(len(R_mpc))])
    c.dash("")
    c.color_stroke(0.10, 0.58, 0.28); c.linewidth(1.4); c.dash("2 2")
    c.polyline([(px(R_mpc[i]), py(r600["sig_comp"][i])) for i in range(len(R_mpc))])
    c.dash("")
    c.color_stroke(0.10, 0.45, 0.80); c.linewidth(1.8)
    c.polyline([(px(R_mpc[i]), py(r700["sig_comp"][i])) for i in range(len(R_mpc))])

    for i in range(len(R_mpc)):
        cx = px(R_mpc[i])
        y_lo = py(max(sig_obs[i] - sig_err[i], 1.05))
        y_hi = py(sig_obs[i] + sig_err[i])
        c.color_stroke(0.10, 0.10, 0.10); c.linewidth(0.8); c.line(cx, y_lo, cx, y_hi)
        c.color_fill(0.10, 0.10, 0.10); c.circle(cx, py(sig_obs[i]), 2.1)

    draw_axes(c, x0, y0, w, h, "(a) 13-Bin CLASH Lensing (No 2 R200 Cut)", "Projected Radius R (Mpc)", "Sigma (10^13 h M_sun / Mpc^2)")
    c.color_fill(0.10, 0.10, 0.10)
    for rt, lab in [(0.05, "0.05"), (0.1, "0.1"), (0.5, "0.5"), (1.0, "1"), (5.0, "5")]:
        tx = px(rt); c.line(tx, y0, tx, y0 + 3.5); c.text(tx, y0 - 11.0, lab, size=6.8, align="center")
    for st, lab in [(2, "2"), (10, "10"), (50, "50"), (200, "200")]:
        ty = py(st); c.line(x0, ty, x0 + 3.5, ty); c.text(x0 - 4.0, ty - 2.5, lab, size=6.6, align="right")

    c.color_fill(0.10, 0.45, 0.80); c.text(x0 + 6.0, y0 + 26.0, "Complementary 700 km/s: chi2=11.96", size=6.1, bold=True)
    c.color_fill(0.10, 0.55, 0.25); c.text(x0 + 6.0, y0 + 16.0, "Complementary 600 km/s: chi2=13.10", size=6.1, bold=True)
    c.color_fill(0.45, 0.45, 0.45); c.text(x0 + 6.0, y0 + 6.0, "Pure 1-halo NFW: chi2=17.77", size=6.0)

    # Panel (b): Complementary Water (s=-1) vs Wind Barrier Activation across log10(x)
    x1, y1, w1, h1 = 315.0, 38.0, 208.0, 165.0
    lx_a, lx_b = -7.0, -4.0
    def qx(xv): return x1 + w1 * (math.log10(xv) - lx_a) / (lx_b - lx_a)
    def qy(f): return y1 + h1 * (f / 1.08)

    x0_val = x0_from_cmax(650.0)
    # Shaded galaxy vs cluster regimes
    c.color_fill(0.90, 0.95, 0.99); c.rect(x1, y1, qx(x0_val) - x1, h1, fill=True, stroke=False)
    c.color_fill(0.99, 0.93, 0.90); c.rect(qx(x0_val), y1, (x1 + w1) - qx(x0_val), h1, fill=True, stroke=False)

    xs = np.geomspace(1e-7, 1e-4, 120)
    f_water = 1.0 / (1.0 + (xs / x0_val) ** 2)
    f_wind = 1.0 - f_water

    c.color_stroke(0.10, 0.45, 0.80); c.linewidth(1.8); c.polyline([(qx(float(xv)), qy(float(fw))) for xv, fw in zip(xs, f_water)])
    c.color_stroke(0.82, 0.20, 0.16); c.linewidth(1.8); c.polyline([(qx(float(xv)), qy(float(fn))) for xv, fn in zip(xs, f_wind)])
    c.color_stroke(0.30, 0.30, 0.30); c.linewidth(0.8); c.dash("3 2"); c.line(qx(x0_val), y1, qx(x0_val), y1 + h1); c.dash("")

    draw_axes(c, x1, y1, w1, h1, "(b) Co-Arising Water-Wind Partition", "Potential Depth log10( |Phi| / c^2 )", "Phase Fraction / a_eff / a_0")
    c.color_fill(0.10, 0.10, 0.10)
    for p, lab in [(-7, "-7"), (-6, "-6"), (-5, "-5"), (-4, "-4")]:
        tx = qx(10.0 ** p); c.line(tx, y1, tx, y1 + 3.5); c.text(tx, y1 - 11.0, lab, size=6.8, align="center")
    for ft, lab in [(0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0")]:
        ty = qy(ft); c.line(x1, ty, x1 + 3.5, ty); c.text(x1 - 4.0, ty - 2.5, lab, size=6.6, align="right")

    c.color_fill(0.10, 0.45, 0.80); c.text(qx(3.5e-7), qy(0.88), "Water ON (SPARC)", size=6.2, bold=True, align="center")
    c.color_fill(0.82, 0.20, 0.16); c.text(qx(3.2e-5), qy(0.88), "Wind ON (Clusters)", size=6.2, bold=True, align="center")
    c.color_fill(0.25, 0.25, 0.25); c.text(qx(x0_val), qy(0.08), "x_0 = c_max^2/c^2", size=6.0, bold=True, align="center")

    c.save(PAPER / "fig2_rexcess31_agn_resolution_and_hysteresis.pdf")


def make_fig3() -> None:
    """Fig 3: (a) Lyman-alpha Linear & delta=5 Filament Coldness; (b) 83 SPARC Spirals RMS vs c_max."""
    c = PDFCanvas(540.0, 230.0)

    # Panel (a): c_eff^2 at z=4.2 vs rho_max / rho_crit
    x0, y0, w, h = 50.0, 38.0, 208.0, 165.0
    rx1, rx2 = 400.0, 2100.0
    ly1, ly2 = -16.0, -5.5

    def px(rm): return x0 + w * (rm - rx1) / (rx2 - rx1)
    def py(v): return y0 + h * (math.log10(max(v, 1e-16)) - ly1) / (ly2 - ly1)

    c.color_fill(0.87, 0.96, 0.89)
    c.rect(x0, y0, w, py(1e-9) - y0, fill=True, stroke=False)
    c.color_stroke(0.15, 0.55, 0.25); c.linewidth(0.8); c.dash("3 2"); c.line(x0, py(1e-9), x0 + w, py(1e-9)); c.dash("")

    rm_arr = np.linspace(450.0, 2050.0, 35)
    rho_bg = OMEGA_Q * (5.2 ** 3)
    rho_fil = 6.0 * rho_bg

    c.color_stroke(0.10, 0.45, 0.80); c.linewidth(1.7)
    c.polyline([(px(float(rm)), py(c_eff2_wind(rho_bg, 650.0, float(rm), 6))) for rm in rm_arr])
    c.color_stroke(0.82, 0.22, 0.18); c.linewidth(1.7)
    c.polyline([(px(float(rm)), py(c_eff2_wind(rho_fil, 650.0, float(rm), 6))) for rm in rm_arr])
    c.color_stroke(0.82, 0.52, 0.10); c.linewidth(1.2); c.dash("4 2")
    c.polyline([(px(float(rm)), py(c_eff2_wind(rho_fil, 650.0, float(rm), 4))) for rm in rm_arr])
    c.dash("")

    draw_axes(c, x0, y0, w, h, "(a) Lyman-alpha Coldness at z = 4.2", "Barrier Density rho_max / rho_crit", "log10( c_eff^2 / c^2 )")
    c.color_fill(0.10, 0.10, 0.10)
    for rmt in (500, 1000, 1500, 2000):
        tx = px(rmt); c.line(tx, y0, tx, y0 + 3.5); c.text(tx, y0 - 11.0, str(rmt), size=6.8, align="center")
    for p in (-15, -12, -9, -6):
        ty = py(10.0 ** p); c.line(x0, ty, x0 + 3.5, ty); c.text(x0 - 4.0, ty - 2.5, f"1e{p}", size=6.5, align="right")

    c.color_fill(0.10, 0.45, 0.80); c.text(px(1100), py(1e-14), "Linear (delta=0, n=6)", size=6.1, bold=True)
    c.color_fill(0.82, 0.22, 0.18); c.text(px(1100), py(3e-10), "Filament (delta=5, n=6)", size=6.1, bold=True)
    c.color_fill(0.12, 0.45, 0.18); c.text(x0 + 5.0, py(1e-9) - 9.0, "Lya cold ceiling (1e-9)", size=6.0, bold=True)

    # Panel (b): 83 SPARC Spirals RMS vs c_max (km/s) at rho_max = 1000 rho_crit
    x1, y1, w1, h1 = 315.0, 38.0, 208.0, 165.0
    cx1, cx2 = 220.0, 740.0
    sy1, sy2 = 0.115, 0.195

    def gx(v): return x1 + w1 * (v - cx1) / (cx2 - cx1)
    def gy(r): return y1 + h1 * (r - sy1) / (sy2 - sy1)

    c.color_fill(0.87, 0.96, 0.89)
    c.rect(x1, y1, w1, gy(0.130) - y1, fill=True, stroke=False)
    c.color_stroke(0.45, 0.45, 0.45); c.linewidth(0.8); c.dash("3 2"); c.line(x1, gy(0.1215), x1 + w1, gy(0.1215)); c.dash("")

    # Exact Exp 78-80 SPARC RMS points at rho_max = 1000 rho_c
    pts_water_only = [(250, 0.1761), (350, 0.1339), (500, 0.1253), (600, 0.1250), (700, 0.1245)]
    pts_comp = [(500, 0.1307), (600, 0.1276), (700, 0.1261)]

    c.color_stroke(0.10, 0.58, 0.28); c.linewidth(1.6); c.polyline([(gx(v), gy(r)) for v, r in pts_water_only])
    c.color_stroke(0.10, 0.45, 0.80); c.linewidth(1.8); c.polyline([(gx(v), gy(r)) for v, r in pts_comp])
    for v, r in pts_comp:
        c.color_fill(0.10, 0.45, 0.80); c.color_stroke(0.1, 0.1, 0.1); c.linewidth(0.5); c.circle(gx(v), gy(r), 2.8)

    draw_axes(c, x1, y1, w1, h1, "(b) 83 SPARC Spirals (Zero Double-Count)", "Barrier Scale c_max (km/s)", "SPARC RAR RMS Scatter (dex)")
    c.color_fill(0.10, 0.10, 0.10)
    for vt in (250, 350, 500, 600, 700):
        tx = gx(vt); c.line(tx, y1, tx, y1 + 3.5); c.text(tx, y1 - 11.0, str(vt), size=6.8, align="center")
    for st in (0.12, 0.14, 0.16, 0.18):
        ty = gy(st); c.line(x1, ty, x1 + 3.5, ty); c.text(x1 - 4.0, ty - 2.5, f"{st:.2f}", size=6.6, align="right")

    c.color_fill(0.10, 0.45, 0.80); c.text(gx(520), gy(0.135), "Complementary s=-1 (0.126 dex)", size=6.1, bold=True)
    c.color_fill(0.42, 0.42, 0.42); c.text(gx(240), gy(0.123), "Pure Water RAR (0.1215)", size=6.0)
    c.color_fill(0.80, 0.18, 0.18); c.text(gx(270), gy(0.181), "Double-counting (c_max < 400)", size=6.0, bold=True)

    c.save(PAPER / "fig3_2d_bullet_ram_pressure_stripping.pdf")


def main() -> None:
    print("Generating upgraded Paper VI vector PDF figures...")
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated all 3 vector PDF figures in paper/.")


if __name__ == "__main__":
    main()
