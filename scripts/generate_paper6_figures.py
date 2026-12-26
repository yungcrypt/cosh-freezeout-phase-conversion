#!/usr/bin/env python3
"""Pure-Python PDF 1.4 vector figure generator for Paper VI:
Cosh Freeze-Out and Real-Time Dynamical Phase Conversion in Relativistic AeST Gravity.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PAPER = ROOT / "paper"
sys.path.insert(0, str(ROOT / "src"))

from cosh_freezeout import (
    G_SI, A0_SI, M_SUN, MPC_M, KPC_M, X0_DEFAULT,
    nu_exp, relaxation_timescale_yr, simulate_spherical_agn_ejection,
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

    def diamond(self, cx: float, cy: float, r: float, fill: bool = True, stroke: bool = True) -> None:
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.ops.append(
            f"{cx:.2f} {cy + r:.2f} m {cx + r:.2f} {cy:.2f} l {cx:.2f} {cy - r:.2f} l {cx - r:.2f} {cy:.2f} l h {op}"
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
        stream = "\n".join(self.ops).encode("latin-1")
        objs = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.2f} {self.h:.2f}] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>".encode("latin-1"),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
            f"<< /Length {len(stream)} >>\nstream\n".encode("latin-1") + stream + b"\nendstream",
        ]
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for idx, obj in enumerate(objs, 1):
            offsets.append(len(out))
            out.extend(f"{idx} 0 obj\n".encode("latin-1") + obj + b"\nendobj\n")
        xref = len(out)
        out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
        out.extend(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("latin-1"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(out)


def build_fig1() -> None:
    """Fig 1: (a) Exponential Cosh Freeze-Out Horizon tau_WW(x); (b) Sub-Parsec Clock Lambda_Q Lyman-alpha T^2(k)."""
    d4 = json.loads((RESULTS / "04_subparsec_clock_boltzmann_lya_unification.json").read_text())
    c = PDFCanvas(520, 215)
    c.color_fill(1, 1, 1); c.rect(0, 0, 520, 215, fill=True, stroke=False)

    # Panel (a)
    px, py, pw, ph = 48, 36, 198, 152
    lx0, lx1 = -6.8, -3.5  # log10(x)
    ly0, ly1 = -10.0, 8.0  # log10(tau_Gyr)

    def map_a(lx: float, ly: float) -> tuple[float, float]:
        return px + (lx - lx0) / (lx1 - lx0) * pw, py + (ly - ly0) / (ly1 - ly0) * ph

    # Shaded AGN/Hubble freeze-out band (0.2 to 13.8 Gyr => log10 = -0.7 to +1.14)
    _, yb0 = map_a(lx0, -0.70)
    _, yb1 = map_a(lx0, 1.14)
    c.color_fill(0.99, 0.94, 0.84); c.rect(px, yb0, pw, yb1 - yb0, fill=True, stroke=False)

    # Grid & ticks
    c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.5)
    for lx_t, lbl in [(-6, "10^-6"), (-5, "10^-5"), (-4, "10^-4")]:
        xt, _ = map_a(lx_t, ly0)
        c.line(xt, py, xt, py + ph)
        c.color_fill(0.2, 0.2, 0.2); c.text(xt, py - 10, lbl, size=7.2, align="center")
    for ly_t, lbl in [(-8, "10^-8"), (-4, "10^-4"), (0, "1"), (4, "10^4"), (8, "10^8")]:
        _, yt = map_a(lx0, ly_t)
        c.line(px, yt, px + pw, yt)
        c.color_fill(0.2, 0.2, 0.2); c.text(px - 4, yt - 2.5, lbl, size=7.0, align="right")

    # Curves for z_c in {5e-7, 2e-6, 1e-5}
    lxs = np.linspace(lx0, lx1, 160)
    for zc, rgb, dsh in [(5e-7, (0.10, 0.32, 0.52), ""), (2e-6, (0.18, 0.52, 0.75), "4 2"), (1e-5, (0.50, 0.55, 0.58), "1.5 2")]:
        pts = []
        for lx in lxs:
            xv = 10.0 ** float(lx)
            Rv = float(np.clip(10.0 * KPC_M * ((xv / 1.5e-6) ** 0.85), 0.05 * KPC_M, 1.4 * MPC_M))
            tyr = relaxation_timescale_yr(Rv, xv, 3.0e-11, z_c=zc)
            ly = max(ly0, min(ly1, math.log10(max(tyr / 1e9, 1e-12))))
            pts.append(map_a(float(lx), ly))
        c.color_stroke(*rgb); c.linewidth(1.5); c.dash(dsh); c.polyline(pts)
    c.dash("")

    # Regime markers on z_c = 5e-7
    for xv, lbl, dx_t, dy_t in [
        (1.5e-6, "SPARC (19 kyr)", -24, 10),
        (6.7e-6, "Group Cliff", -42, 7),
        (1.8e-5, "REXCESS (>10^3 Gyr)", -38, 8),
    ]:
        Rv = float(np.clip(10.0 * KPC_M * ((xv / 1.5e-6) ** 0.85), 0.05 * KPC_M, 1.4 * MPC_M))
        ly = max(ly0, min(ly1, math.log10(max(relaxation_timescale_yr(Rv, xv, 3.0e-11, z_c=5e-7) / 1e9, 1e-12))))
        xm, ym = map_a(math.log10(xv), ly)
        c.color_fill(0.78, 0.18, 0.15); c.color_stroke(1, 1, 1); c.linewidth(0.6); c.circle(xm, ym, 2.6, True, True)
        c.color_fill(0.15, 0.15, 0.15); c.text(xm + dx_t, ym + dy_t, lbl, size=6.6, bold=True)

    # Legend (a)
    lx_leg, ly_leg = px + 92, py + 8
    c.color_fill(1, 1, 1); c.color_stroke(0.75, 0.75, 0.75); c.linewidth(0.5); c.rect(lx_leg, ly_leg, 100, 38, True, True)
    for idx, (rgb, dsh, txt) in enumerate([
        ((0.10, 0.32, 0.52), "", "Locked z_c = 5e-7"),
        ((0.18, 0.52, 0.75), "4 2", "z_c = 2e-6"),
        ((0.50, 0.55, 0.58), "1.5 2", "z_c = 1e-5"),
    ]):
        yy = ly_leg + 28 - idx * 11
        c.color_stroke(*rgb); c.linewidth(1.4); c.dash(dsh); c.line(lx_leg + 5, yy + 2, lx_leg + 20, yy + 2); c.dash("")
        c.color_fill(0.1, 0.1, 0.1); c.text(lx_leg + 24, yy, txt, size=6.5)

    c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.8); c.rect(px, py, pw, ph, False, True)
    c.color_fill(0.1, 0.1, 0.1)
    c.text(px + pw / 2, py + ph + 8, "(a) Exponential Cosh Freeze-Out Horizon", size=8.3, bold=True, align="center")
    c.text(px + pw / 2, 10, "Dimensionless Potential Depth x = |Phi| / c^2", size=7.8, align="center")
    c.text(12, py + ph / 2, "Relaxation Time tau_WW (Gyr)", size=7.8, align="center", angle_deg=90)

    # Panel (b): Lyman-alpha T^2(k, z=4.2) across Lambda_Q
    qx, qy, qw, qh = 298, 36, 204, 152

    def map_b(kh: float, t2: float) -> tuple[float, float]:
        return qx + (kh - 0.5) / 15.0 * qw, qy + max(0.0, min(1.04, t2)) / 1.04 * qh

    # Shaded viable band T^2 >= 0.96 for k <= 5
    x5, y96 = map_b(5.0, 0.96)
    _, y104 = map_b(5.0, 1.04)
    c.color_fill(0.85, 0.96, 0.88); c.rect(qx, y96, x5 - qx, y104 - y96, True, False)

    c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.5)
    for kt in [1, 3, 5, 10, 15]:
        xt, _ = map_b(kt, 0.0)
        c.line(xt, qy, xt, qy + qh)
        c.color_fill(0.2, 0.2, 0.2); c.text(xt, qy - 10, str(kt), size=7.2, align="center")
    for tt in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        _, yt = map_b(1.0, tt)
        c.line(qx, yt, qx + qw, yt)
        c.color_fill(0.2, 0.2, 0.2); c.text(qx - 4, yt - 2.5, f"{tt:.1f}", size=7.0, align="right")

    k_list = d4["k_h_test"]
    pal = [
        ((0.62, 0.16, 0.14), "3 2", "Lambda_Q = 1 (Hubble Q_0)"),
        ((0.82, 0.36, 0.05), "3 2", "Lambda_Q = 10^7 (445 pc)"),
        ((0.80, 0.62, 0.05), "3 2", "Lambda_Q = 10^8 (45 pc)"),
        ((0.18, 0.50, 0.75), "3 2", "Lambda_Q = 10^9 (4.5 pc)"),
        ((0.11, 0.53, 0.28), "",    "Lambda_Q = 10^10 (0.45 pc, PASS)"),
    ]
    for row, (rgb, dsh, _) in zip(d4["lya_cosh_audit"], pal):
        pts = [map_b(k, v) for k, v in zip(k_list, row["T2_z4p2"])]
        c.color_stroke(*rgb); c.linewidth(1.8 if dsh == "" else 1.2); c.dash(dsh); c.polyline(pts); c.dash("")
        for px_i, py_i in pts:
            c.color_fill(*rgb); c.circle(px_i, py_i, 2.0, True, False)

    # Legend (b)
    bx_l, by_l = qx + 64, qy + 8
    c.color_fill(1, 1, 1); c.color_stroke(0.75, 0.75, 0.75); c.linewidth(0.5); c.rect(bx_l, by_l, 134, 58, True, True)
    for idx, (rgb, dsh, txt) in enumerate(reversed(pal)):
        yy = by_l + 47 - idx * 10.5
        c.color_stroke(*rgb); c.linewidth(1.6 if dsh == "" else 1.1); c.dash(dsh); c.line(bx_l + 4, yy + 2, bx_l + 17, yy + 2); c.dash("")
        c.color_fill(0.1, 0.1, 0.1); c.text(bx_l + 21, yy, txt, size=6.2, bold=(dsh == ""))

    c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.8); c.rect(qx, qy, qw, qh, False, True)
    c.color_fill(0.1, 0.1, 0.1)
    c.text(qx + qw / 2, qy + qh + 8, "(b) Sub-Parsec Clock Lambda_Q & Lyman-alpha", size=8.3, bold=True, align="center")
    c.text(qx + qw / 2, 10, "Wavenumber k (h Mpc^-1)", size=7.8, align="center")
    c.text(262, qy + qh / 2, "Transfer Ratio T^2(k, z = 4.2)", size=7.8, align="center", angle_deg=90)

    out = PAPER / "fig1_cosh_horizon_and_lya_clock.pdf"
    c.save(out)
    print("Saved", out)


def build_fig2() -> None:
    """Fig 2: (a) 31 Blind REXCESS Clusters AGN-depletion resolution; (b) Group Hysteresis Cliff."""
    d2 = json.loads((RESULTS / "02_rexcess31_agn_depletion_resolution.json").read_text())
    rex_csv = ROOT.parent / "co-arising-gravity" / "data" / "reproducibility" / "rexcess_31_blind.csv"

    fgas_list, res_stat, res_cosh = [], [], []
    with rex_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            m500 = float(row["m500_1e14"]) * 1e14 * M_SUN
            g_obs = float(row["g_obs"])
            g_bar = float(row["g_bar"])
            fgas = float(row["fgas_500"])
            x_bg = float(row["phi_bg_c2"])
            R500 = math.sqrt(G_SI * m500 / g_obs)
            ae = A0_SI * (1.0 + (x_bg / X0_DEFAULT) ** 2)

            gp_stat = g_bar * nu_exp(g_bar / ae, 1.5)
            res_stat.append(math.log10(g_obs) - math.log10(gp_stat))

            f_bar_obs = g_bar / g_obs
            f_bar0 = max(0.1504, f_bar_obs)
            eject = max(0.0, 1.0 - f_bar_obs / f_bar0)
            gb0 = f_bar0 * g_obs
            gp0 = gb0 * nu_exp(gb0 / ae, 1.5)
            sim = simulate_spherical_agn_ejection(R500, f_bar0 * m500, x_bg, eject_frac=eject, z_c=5.0e-7, nu_n=1.5)
            res_cosh.append(math.log10(g_obs) - math.log10(gp0 * sim["mass_ratio_PDE"]))
            fgas_list.append(fgas)

    c = PDFCanvas(520, 215)
    c.color_fill(1, 1, 1); c.rect(0, 0, 520, 215, fill=True, stroke=False)

    # Panel (a)
    px, py, pw, ph = 48, 36, 198, 152
    fx0, fx1 = 0.05, 0.18
    ry0, ry1 = -0.10, 0.28

    def map_a(fg: float, rv: float) -> tuple[float, float]:
        return px + (fg - fx0) / (fx1 - fx0) * pw, py + (rv - ry0) / (ry1 - ry0) * ph

    c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.5)
    for ft in [0.06, 0.09, 0.12, 0.15, 0.18]:
        xt, _ = map_a(ft, ry0)
        c.line(xt, py, xt, py + ph)
        c.color_fill(0.2, 0.2, 0.2); c.text(xt, py - 10, f"{ft:.2f}", size=7.0, align="center")
    for rt_v in [-0.05, 0.00, 0.05, 0.10, 0.15, 0.20, 0.25]:
        _, yt = map_a(fx0, rt_v)
        c.color_stroke(0.55, 0.55, 0.55) if abs(rt_v) < 1e-6 else c.color_stroke(0.88, 0.88, 0.88)
        c.line(px, yt, px + pw, yt)
        c.color_fill(0.2, 0.2, 0.2); c.text(px - 4, yt - 2.5, f"{rt_v:+.2f}", size=6.8, align="right")

    # Trend lines
    fg_arr = np.array(fgas_list)
    xs_line = np.linspace(0.055, 0.172, 40)
    for y_arr, rgb, dsh in [(res_stat, (0.76, 0.22, 0.17), "4 2"), (res_cosh, (0.11, 0.53, 0.28), "")]:
        coef = np.polyfit(np.log10(fg_arr), y_arr, 1)
        pts = [map_a(float(xv), float(coef[0] * math.log10(xv) + coef[1])) for xv in xs_line]
        c.color_stroke(*rgb); c.linewidth(1.3); c.dash(dsh); c.polyline(pts); c.dash("")

    for fg, rs, rc in zip(fgas_list, res_stat, res_cosh):
        xs, ys = map_a(fg, rs)
        c.color_fill(0.80, 0.25, 0.20); c.diamond(xs, ys, 2.3, True, False)
        xc, yc = map_a(fg, rc)
        c.color_fill(0.11, 0.53, 0.28); c.circle(xc, yc, 2.3, True, False)

    # Legend (a)
    c.color_fill(1, 1, 1); c.color_stroke(0.75, 0.75, 0.75); c.linewidth(0.5); c.rect(px + 6, py + ph - 32, 186, 26, True, True)
    c.color_fill(0.80, 0.25, 0.20); c.diamond(px + 13, py + ph - 13, 2.5, True, False)
    c.color_fill(0.1, 0.1, 0.1); c.text(px + 20, py + ph - 15.5, "Static (z_c=inf): r = -0.815, chi2_red = 2.18", size=6.3)
    c.color_fill(0.11, 0.53, 0.28); c.circle(px + 13, py + ph - 25, 2.5, True, False)
    c.color_fill(0.1, 0.1, 0.1); c.text(px + 20, py + ph - 27.5, "Cosh Freeze (5e-7): r = -0.007, chi2_red = 0.95", size=6.3, bold=True)

    c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.8); c.rect(px, py, pw, ph, False, True)
    c.color_fill(0.1, 0.1, 0.1)
    c.text(px + pw / 2, py + ph + 8, "(a) 31 Blind REXCESS Clusters: AGN Depletion", size=8.3, bold=True, align="center")
    c.text(px + pw / 2, 10, "Measured Gas Fraction f_gas(R_500)", size=7.8, align="center")
    c.text(11, py + ph / 2, "Residual log10(g_obs / g_pred) [dex]", size=7.8, align="center", angle_deg=90)

    # Panel (b): Group-to-Cluster Hysteresis Cliff
    qx, qy, qw, qh = 298, 36, 204, 152
    lm0, lm1 = 13.0, 15.0

    def map_b(lm: float, pct: float) -> tuple[float, float]:
        return qx + (lm - lm0) / (lm1 - lm0) * qw, qy + max(-5.0, min(110.0, pct) + 5.0) / 115.0 * qh

    # Shaded eROSITA/Euclid group cliff zone (3e13 to 9e13 => log10 = 13.48 to 13.95)
    xh0, _ = map_b(13.45, 0)
    xh1, _ = map_b(13.95, 0)
    c.color_fill(0.99, 0.95, 0.82); c.rect(xh0, qy, xh1 - xh0, qh, True, False)

    c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.5)
    for lmt, lbl in [(13.0, "10^13"), (13.5, "3e13"), (14.0, "10^14"), (14.5, "3e14"), (15.0, "10^15")]:
        xt, _ = map_b(lmt, 0)
        c.line(xt, qy, xt, qy + qh)
        c.color_fill(0.2, 0.2, 0.2); c.text(xt, qy - 10, lbl, size=7.0, align="center")
    for pt in [0, 25, 50, 75, 100]:
        _, yt = map_b(13.0, pt)
        c.line(qx, yt, qx + qw, yt)
        c.color_fill(0.2, 0.2, 0.2); c.text(qx - 4, yt - 2.5, f"{pt}%", size=7.0, align="right")

    hyst = d2["group_cluster_hysteresis_zc3e-6"]
    lms = [math.log10(h["M500_msun"]) for h in hyst]
    pal_b = [
        (0, (0.10, 0.32, 0.52), "",    "t_post = 0.2 Gyr (Recent AGN)"),
        (1, (0.18, 0.53, 0.76), "4 2", "t_post = 1.0 Gyr"),
        (2, (0.85, 0.48, 0.10), "2 2", "t_post = 2.0 Gyr"),
        (3, (0.62, 0.16, 0.14), "",    "t_post = 5.0 Gyr (Ancient AGN)"),
    ]
    for idx, rgb, dsh, _ in pal_b:
        pts = [map_b(lm, max(0.0, min(104.0, h["freeze_pct_0p2_1_2_5Gyr"][idx]))) for lm, h in zip(lms, hyst)]
        c.color_stroke(*rgb); c.linewidth(1.5); c.dash(dsh); c.polyline(pts); c.dash("")
        for px_i, py_i in pts:
            c.color_fill(*rgb); c.circle(px_i, py_i, 2.1, True, False)

    bx_l, by_l = qx + 76, qy + 10
    c.color_fill(1, 1, 1); c.color_stroke(0.75, 0.75, 0.75); c.linewidth(0.5); c.rect(bx_l, by_l, 122, 48, True, True)
    for k_i, (_, rgb, dsh, txt) in enumerate(pal_b):
        yy = by_l + 37 - k_i * 10.5
        c.color_stroke(*rgb); c.linewidth(1.4); c.dash(dsh); c.line(bx_l + 4, yy + 2, bx_l + 17, yy + 2); c.dash("")
        c.color_fill(0.1, 0.1, 0.1); c.text(bx_l + 21, yy, txt, size=6.2)

    c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.8); c.rect(qx, qy, qw, qh, False, True)
    c.color_fill(0.1, 0.1, 0.1)
    c.text(qx + qw / 2, qy + qh + 8, "(b) Group-Scale AGN Hysteresis Cliff", size=8.3, bold=True, align="center")
    c.text(qx + qw / 2, 10, "Halo Mass M_500 (M_sun)", size=7.8, align="center")
    c.text(262, qy + qh / 2, "Frozen Potential Retention (%)", size=7.8, align="center", angle_deg=90)

    out = PAPER / "fig2_rexcess31_agn_resolution_and_hysteresis.pdf"
    c.save(out)
    print("Saved", out)


def build_fig3() -> None:
    """Fig 3: Single-column vector PDF of 2D Bullet Cluster ram-pressure stripping convergence profiles."""
    d3 = json.loads((RESULTS / "03_2d_bullet_ram_pressure_stripping.json").read_text())
    runs = {r["label"]: r for r in d3["runs"]}

    c = PDFCanvas(250, 185)
    c.color_fill(1, 1, 1); c.rect(0, 0, 250, 185, fill=True, stroke=False)
    px, py, pw, ph = 38, 32, 200, 130
    x0_k, x1_k = -450.0, 350.0

    def map_c(xk: float, kv: float) -> tuple[float, float]:
        return px + (xk - x0_k) / (x1_k - x0_k) * pw, py + max(0.0, min(1.42, kv)) / 1.42 * ph

    # Shaded Clowe+06 +/-15 kpc galaxy alignment zone
    xa, _ = map_c(-15.0, 0)
    xb, _ = map_c(15.0, 0)
    c.color_fill(0.84, 0.96, 0.87); c.rect(xa, py, xb - xa, ph, True, False)

    c.color_stroke(0.88, 0.88, 0.88); c.linewidth(0.5)
    for xt_k in [-400, -200, -150, 0, 200]:
        xt, _ = map_c(xt_k, 0)
        c.line(xt, py, xt, py + ph)
        lbl = "-150" if xt_k == -150 else str(xt_k)
        if xt_k != -200:
            c.color_fill(0.2, 0.2, 0.2); c.text(xt, py - 9, lbl, size=6.8, align="center")
    for kt in [0.0, 0.25, 0.50, 0.75, 1.00]:
        _, yt = map_c(0, kt)
        c.line(px, yt, px + pw, yt)
        c.color_fill(0.2, 0.2, 0.2); c.text(px - 3, yt - 2.5, f"{kt:.2f}", size=6.6, align="right")

    # Vertical reference lines for stripped gas (-150) and galaxies (0)
    xgas, _ = map_c(-150.0, 0)
    xgal, _ = map_c(0.0, 0)
    c.color_stroke(0.88, 0.45, 0.10); c.linewidth(0.9); c.dash("2 2"); c.line(xgas, py, xgas, py + ph)
    c.color_stroke(0.10, 0.30, 0.52); c.linewidth(0.9); c.dash("4 2"); c.line(xgal, py, xgal, py + ph); c.dash("")

    curves = [
        ("5. Shallow Dwarf Merger (x=1.5e-6)",   (0.50, 0.22, 0.62), "1.5 2", 1.3, "Dwarf (x=1.5e-6): -117 kpc"),
        ("1. Static Zero-Inertia MOND (z_c=inf)", (0.78, 0.18, 0.15), "4 2",   1.4, "Static MOND: -73 kpc"),
        ("4. Bullet Cosh Freeze-Out (z_c=3e-6)",  (0.11, 0.53, 0.28), "",      1.9, "Bullet Cosh Freeze: +0.9 kpc"),
    ]
    for key, rgb, dsh, lw, _ in curves:
        r = runs[key]
        sub = [(x, y) for x, y in zip(r["x_axis_kpc"], r["kappa_axis_norm"]) if -320.0 <= x <= 280.0]
        ymax_sub = max((y for _, y in sub), default=1.0)
        if ymax_sub <= 0:
            ymax_sub = 1.0
        pts = [map_c(x, max(0.0, y / ymax_sub)) for x, y in zip(r["x_axis_kpc"], r["kappa_axis_norm"]) if x0_k <= x <= x1_k and -360.0 <= x <= 300.0]
        c.color_stroke(*rgb); c.linewidth(lw); c.dash(dsh); c.polyline(pts); c.dash("")

    # Legend
    lx_l, ly_l = px + 4, py + ph - 43
    c.color_fill(1, 1, 1); c.color_stroke(0.75, 0.75, 0.75); c.linewidth(0.5); c.rect(lx_l, ly_l, 118, 39, True, True)
    for idx, (_, rgb, dsh, lw, txt) in enumerate(reversed(curves)):
        yy = ly_l + 29 - idx * 11
        c.color_stroke(*rgb); c.linewidth(lw); c.dash(dsh); c.line(lx_l + 4, yy + 2, lx_l + 16, yy + 2); c.dash("")
        c.color_fill(0.1, 0.1, 0.1); c.text(lx_l + 19, yy, txt, size=5.9, bold=(dsh == ""))

    c.color_stroke(0.2, 0.2, 0.2); c.linewidth(0.8); c.rect(px, py, pw, ph, False, True)
    c.color_fill(0.1, 0.1, 0.1)
    c.text(px + pw / 2, py + ph + 7, "2D Real-Time Bullet Stripping (150 Myr)", size=8.0, bold=True, align="center")
    c.text(px + pw / 2, 8, "Merger Axis Coordinate x (kpc)", size=7.4, align="center")
    c.text(10, py + ph / 2, "Normalized Convergence kappa / kappa_max", size=7.2, align="center", angle_deg=90)

    out = PAPER / "fig3_2d_bullet_ram_pressure_stripping.pdf"
    c.save(out)
    print("Saved", out)


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
