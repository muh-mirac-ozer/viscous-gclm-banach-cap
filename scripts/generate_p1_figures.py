#!/usr/bin/env python3
"""Generate 5 publication-grade vector PDF + 300-DPI PNG figures for Paper A (1D gCLM).

Typography: pure white #FFFFFF background, Times/STIX serif, mathtext.fontset='stix',
zero top suptitles, zero internal jargon.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import exp1

P1_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = P1_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = P1_ROOT / "data"
FIG_DIR = P1_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1B365D"
CRIMSON = "#9B2226"
TEAL = "#1D6F63"
SLATE = "#5A6577"
AMBER = "#B45309"
GOLD_BG = "#FEF3C7"
TEAL_BG = "#E6F4F1"
CRIMSON_BG = "#FDECEC"

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.85,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#CCCCCC",
    "grid.color": "#E2E6EC",
    "grid.linewidth": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _save(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {pdf_path.name} and {png_path.name}")


def fig01_l1_obstruction_and_core_split() -> None:
    """Raw rational-trig k^-3 tail & operator obstruction vs analytic log-core split in xi-space."""
    hi = json.loads((DATA_DIR / "p1_hypodissipative_and_imex.json").read_text())
    ob = hi["rational_trig_obstruction"]
    arb_npz = np.load(DATA_DIR / "p1_arb_a_sweep.npz")
    arb_j = json.loads((DATA_DIR / "p1_arb_a_sweep.json").read_text())

    # Compute true b_k spectrum at a=0.30, N=128, L=4.0 directly (matching RationalTrigGCLM)
    from scipy.optimize import root
    from src.fractional_operators import HypodissipativeGCLMSolver
    from src.gclm_1d_banach_cap import RationalTrigGCLM
    ref = HypodissipativeGCLMSolver(N=128, L=4.0)
    trig = RationalTrigGCLM(N=128, L=4.0)
    om0 = -3.0 * ref.X / (1.0 + 0.5 * ref.X ** 2) ** 1.5
    c0 = ref.basis.coeffs_from_physical(om0)
    sol = root(lambda c: ref.residual_physical(c, a=0.30, alpha=1.0, nu=1.0), c0, method="hybr", tol=1e-13)
    assert sol.success and np.max(np.abs(sol.fun)) < 1e-12
    b_k = trig.c_to_b(sol.x)

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.70))
    fig.subplots_adjust(wspace=0.45)

    # Panel (a): True |b_k| spectrum and k^-3 tail
    ax = axes[0]
    k_arr = np.arange(1, len(b_k) + 1)
    mask = k_arr >= 2
    ax.loglog(k_arr[mask], np.abs(b_k[mask]), "-", color=NAVY, lw=1.6, label=r"$|b_k|$ (rational trig., $N=128$)")
    c_ref = ob["asymptotic_k3_bk"]
    ax.loglog(k_arr[mask], c_ref * k_arr[mask] ** (-3.0), "--", color=CRIMSON, lw=1.3,
              label=rf"${c_ref:.3f}\,k^{{-3}}$ asymptote")
    ax.set_ylabel(r"Fourier-sine coefficient $|b_k|$")
    ax.set_xlabel(r"Mode index $k$")
    ax.set_title(r"(a) Algebraic $k^{-3}$ Tail in $\theta$-Space")
    ax.grid(True, which="both", alpha=0.6)
    ax.legend(loc="lower left")
    ax.text(
        0.97, 0.94,
        rf"$k^3|b_k|\to {ob['asymptotic_k3_bk']:.4f}$" + "\n" + r"$\notin \ell^1_\nu$ for all $\nu>1$",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=CRIMSON_BG, edgecolor=CRIMSON, lw=0.7),
    )

    # Panel (b): Diagonal-preconditioner operator mismatch in l^1_s
    ax = axes[1]
    mismatch = float(ob["l1_s_diag_precond_laplacian_mismatch"])
    limit_val = float(ob.get("theoretical_limit_mismatch", 5.0 / 3.0))
    bars = ax.bar(
        [r"Computed" + "\n" + r"($N=128$)", r"Asymptotic" + "\n" + r"limit $5/3$", r"Contraction" + "\n" + r"gate $1$"],
        [mismatch, limit_val, 1.0],
        color=[CRIMSON, SLATE, TEAL],
        width=0.56,
        edgecolor="#222222",
        linewidth=0.75,
    )
    ax.axhline(1.0, color=TEAL, ls="--", lw=1.1)
    for b, val in zip(bars, [mismatch, limit_val, 1.0]):
        ax.text(b.get_x() + b.get_width() / 2.0, val + 0.04, f"{val:.4f}" if val > 1.0 else "1.0000",
                ha="center", va="bottom", fontsize=7.9, color="#111111", fontweight="bold")
    ax.set_ylim(0, 2.08)
    ax.set_ylabel(r"Operator norm $\|I - D^{-1}(-\partial_{xx})\|_{\ell^1}$")
    ax.set_title(r"(b) Diagonal Preconditioning Obstruction")
    ax.grid(True, axis="y", alpha=0.6)
    ax.text(
        0.50, 0.94,
        r"Raw $\ell^1_\nu$ contraction fails ($>1$)",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=CRIMSON_BG, edgecolor=CRIMSON, lw=0.7),
    )

    # Panel (c): Analytic log-core splitting psi_bar = c_bar * phi_0 + psi_reg in xi-space (a=0.30)
    ax = axes[2]
    xi = np.asarray(arb_npz["a030_xi"], dtype=np.float64)
    psi_reg = np.asarray(arb_npz["a030_psi_reg"], dtype=np.float64)
    c_bar = float(arb_npz["a030_c_bar"][0])
    Rc = 0.25
    phi0 = np.zeros_like(xi)
    in_c = (xi > 0) & (xi <= Rc)
    phi0[in_c] = np.exp(xi[in_c] ** 2) * (exp1(xi[in_c] ** 2) - exp1(Rc ** 2))
    psi_tot = c_bar * phi0 + psi_reg

    ax.plot(xi, np.abs(psi_tot), "-", color=NAVY, lw=1.7, label=r"$|\bar{\psi}(\xi)|$ (total)")
    ax.plot(xi, np.abs(c_bar * phi0), "--", color=CRIMSON, lw=1.3, label=r"$|\bar{c}\,\phi_0(\xi)|$ (log core)")
    ax.plot(xi, np.abs(psi_reg), ":", color=TEAL, lw=1.5, label=r"$|\psi_{\mathrm{reg}}(\xi)|$ (smooth)")
    ax.axvline(Rc, color=SLATE, ls="-.", lw=0.9, label=rf"$R_c={Rc:.2f}$")
    ax.set_yscale("log")
    ax.set_xlim(0, 7.5)
    ax.set_ylim(1e-14, 5e2)
    ax.set_xlabel(r"Fourier frequency $\xi$")
    ax.set_ylabel(r"Spectral magnitude in $B_\gamma$")
    ax.set_title(r"(c) Analytic Log-Core Split ($a=0.30$)")
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(loc="upper right", fontsize=7.3)

    # Note residual from JSON
    c30 = [c for c in arb_j["core_summary"] if abs(c["a"] - 0.30) < 1e-12][0]
    ax.text(
        0.03, 0.06,
        rf"$\bar{{c}}={c30['c_bar']:.2f},\;\|F\|_\infty={c30['solve_res_inf']:.1e}$",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=TEAL_BG, edgecolor=TEAL, lw=0.7),
    )

    _save(fig, "fig01_l1_obstruction_and_core_split")


def fig02_arb_convergence_a030() -> None:
    """N=128..384 & domain-scale convergence at a=0.30 plus p(r) Radii-Polynomial curves."""
    arb_j = json.loads((DATA_DIR / "p1_arb_a_sweep.json").read_text())
    ladder = arb_j["a030_convergence_ladder"]
    order_tags = [t for t in ("a030_n128", "a030_n192", "a030_n256", "a030_n384") if t in ladder]
    recs = [ladder[t] for t in order_tags]
    Ns = np.array([r["N"] for r in recs], dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.85))
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): Bounds vs N
    ax = axes[0]
    ax.plot(Ns, [r["Z0_plus_Z1"] for r in recs], "o-", color=NAVY, lw=1.7, ms=5.8, label=r"$Z_0 + Z_1$ (linear)")
    ax.plot(Ns, [r["Z1"] for r in recs], "s--", color=SLATE, lw=1.3, ms=4.8, label=r"$Z_1$ (tail + bulk)")
    ax.plot(Ns, [r["Z0"] for r in recs], "^:", color=AMBER, lw=1.3, ms=4.8, label=r"$Z_0$ (finite defect)")
    ax.plot(Ns, [r["Y0"] for r in recs], "d-", color=CRIMSON, lw=1.3, ms=4.8, label=r"$Y_0$ (defect)")
    r_m_x = [r["N"] for r in recs if r["certified"]]
    r_m_y = [r["r_minus"] for r in recs if r["certified"]]
    if r_m_x:
        ax.plot(r_m_x, r_m_y, "*-", color=TEAL, lw=1.6, ms=8.5, label=r"$r_-$ (certified radius)")
    if "a030_n256_scale_b" in ladder:
        sb = ladder["a030_n256_scale_b"]
        ax.plot([256], [sb["Z0_plus_Z1"]], "o", mfc="none", mec=NAVY, ms=9.0, mew=1.4,
                label=rf"Scale B ($R_0=8.0$, $Z_0+Z_1={sb['Z0_plus_Z1']:.3f}$)")
        if sb["certified"]:
            ax.plot([256], [sb["r_minus"]], "*", mfc="none", mec=TEAL, ms=10.5, mew=1.1)
    ax.axhline(1.0, color=CRIMSON, ls="--", lw=1.0, alpha=0.8, label=r"Contraction gate $1$")
    ax.set_yscale("log")
    ax.set_xticks(Ns)
    ax.set_xticklabels([str(int(n)) for n in Ns])
    ax.set_ylim(5e-4, 2.2)
    ax.set_xlabel(r"Piecewise-Legendre dimension $N$")
    ax.set_ylabel(r"64-digit Arb upper bound")
    ax.set_title(r"(a) $N$-Convergence Ladder at $a=0.30$ in $B_\gamma$")
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.72), fontsize=6.9, ncol=2)

    # Panel (b): Radii polynomial p(r) = Z2 r^2 - (1 - Z0 - Z1) r + Y0
    ax = axes[1]
    r_grid = np.linspace(0.0, 0.085, 600)
    palette = {128: CRIMSON, 192: NAVY, 256: TEAL, 384: AMBER}
    ls_map = {128: "--", 192: "-", 256: "-", 384: "-."}
    for r in recs:
        n_v = int(r["N"])
        p_vals = r["Z2"] * r_grid ** 2 - (1.0 - r["Z0_plus_Z1"]) * r_grid + r["Y0"]
        lbl = rf"$N={n_v}$"
        if r["certified"]:
            lbl += rf" ($r_-={r['r_minus']:.4f}$)"
        else:
            lbl += r" (uncert., $Z_0+Z_1>1$)"
        ax.plot(r_grid, p_vals, ls=ls_map.get(n_v, "-"), color=palette.get(n_v, SLATE), lw=1.6, label=lbl)
        if r["certified"]:
            ax.plot([r["r_minus"]], [0.0], "o", color=palette.get(n_v, SLATE), ms=5.0)
    ax.axhline(0.0, color="#222222", lw=0.9)
    ax.set_xlim(0.0, 0.082)
    ax.set_ylim(-0.0065, 0.011)
    ax.set_xlabel(r"Ball radius $r$ in $B_\gamma$")
    ax.set_ylabel(r"Radii polynomial $p(r)$")
    ax.set_title(r"(b) Radii-Polynomial Uniqueness Regions ($a=0.30$)")
    ax.grid(True, alpha=0.6)
    ax.legend(loc="upper left", fontsize=7.6)

    _save(fig, "fig02_arb_convergence_a030")


def fig03_certified_a_band() -> None:
    """Full certified a-interval map: Z_0+Z_1, ||A_N||_B, and certified balls [r_-, r_+]."""
    arb_j = json.loads((DATA_DIR / "p1_arb_a_sweep.json").read_text())
    entries = arb_j["a_interval_map"]
    selected = []
    for e in entries:
        if e["status"] == "certified":
            cert_atts = [r for r in e["attempts"] if r["certified"]]
            best = min(cert_atts, key=lambda r: r["r_minus"]) if cert_atts else e["best"]
        else:
            best = min(e["attempts"], key=lambda r: r["Z0_plus_Z1"])
        selected.append(best)
    a_all = np.array([e["a"] for e in entries], dtype=np.float64)
    zlin = np.array([r["Z0_plus_Z1"] for r in selected], dtype=np.float64)
    anorm = np.array([r["A_N_B_norm"] for r in selected], dtype=np.float64)
    cert_mask = np.array([e["status"] == "certified" for e in entries], dtype=bool)

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.70))
    fig.subplots_adjust(wspace=0.45)

    # Panel (a): Z0 + Z1 vs a
    ax = axes[0]
    if np.any(cert_mask):
        ax.axvspan(float(np.min(a_all[cert_mask])) - 0.006, float(np.max(a_all[cert_mask])) + 0.006,
                   color=TEAL_BG, alpha=0.75, label="Certified interval")
    ax.plot(a_all, zlin, "-", color=SLATE, lw=1.0, alpha=0.65)
    if np.any(cert_mask):
        ax.plot(a_all[cert_mask], zlin[cert_mask], "o", color=TEAL, ms=6.8, mec="#111111", mew=0.6, label=r"Certified ($p(r_0)<0$)")
    if np.any(~cert_mask):
        ax.plot(a_all[~cert_mask], zlin[~cert_mask], "X", color=CRIMSON, ms=7.2, label=r"Uncertified")
    ax.axhline(1.0, color=CRIMSON, ls="--", lw=1.1, label=r"$Z_0+Z_1 = 1$")
    ax.set_xlabel(r"Advection weight $a$")
    ax.set_ylabel(r"Linear bound $Z_0 + Z_1$")
    ax.set_title(r"(a) Linear Contraction Across $a \in [0.15, 0.36]$")
    ax.grid(True, alpha=0.6)
    ax.legend(loc="upper left", fontsize=7.3)

    # Panel (b): ||A_N||_B and Y_0 growth barriers
    ax = axes[1]
    ax.plot(a_all, anorm, "o-", color=NAVY, lw=1.6, ms=5.5, label=r"$\|A_N\|_{B_\gamma}$")
    ax.set_xlabel(r"Advection weight $a$")
    ax.set_ylabel(r"Approximate inverse norm $\|A_N\|_{B_\gamma}$", color=NAVY)
    ax.tick_params(axis="y", labelcolor=NAVY)
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.55)
    ax2 = ax.twinx()
    y0_all = np.array([r["Y0"] for r in selected], dtype=np.float64)
    ax2.plot(a_all, y0_all, "s--", color=CRIMSON, lw=1.3, ms=4.8, label=r"$Y_0$ defect")
    ax2.set_yscale("log")
    ax2.set_ylabel(r"Defect bound $Y_0$", color=CRIMSON)
    ax2.tick_params(axis="y", labelcolor=CRIMSON)
    ax.set_title(r"(b) Conditioning & Defect Barriers")
    lines1, lbl1 = ax.get_legend_handles_labels()
    lines2, lbl2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lbl1 + lbl2, loc="upper left", fontsize=7.4)

    # Panel (c): Certified uniqueness interval [r_-, r_+]
    ax = axes[2]
    ce = [e for e in entries if e["status"] == "certified"]
    if ce:
        a_c = np.array([e["a"] for e in ce], dtype=np.float64)
        rm = np.array([e["best"]["r_minus"] for e in ce], dtype=np.float64)
        rp = np.array([e["best"]["r_plus"] for e in ce], dtype=np.float64)
        for av, r0v, r1v in zip(a_c, rm, rp):
            ax.plot([av, av], [r0v, r1v], "-", color=TEAL, lw=3.0, solid_capstyle="round")
            ax.plot([av], [r0v], "o", color=NAVY, ms=5.2, zorder=4)
            ax.plot([av], [r1v], "s", color=CRIMSON, ms=4.6, zorder=4)
        ax.plot([], [], "-", color=TEAL, lw=3.0, label=r"Interval $[r_-, r_+]$")
        ax.plot([], [], "o", color=NAVY, ms=5.2, label=r"Existence radius $r_-$")
        ax.plot([], [], "s", color=CRIMSON, ms=4.6, label=r"Uniqueness radius $r_+$")
        ax.set_yscale("log")
        ax.set_xlim(float(np.min(a_c)) - 0.015, float(np.max(a_c)) + 0.015)
        ax.set_ylim(1.7e-3, 0.42)
        ax.legend(loc="lower left", fontsize=7.1, ncol=1, framealpha=0.96)
    ax.set_xlabel(r"Advection weight $a$")
    ax.set_ylabel(r"Certified radius $r$ in $B_\gamma$")
    ax.set_title(r"(c) Unconditional Certified Balls $[r_-, r_+]$")
    ax.grid(True, which="both", alpha=0.55)

    _save(fig, "fig03_certified_a_band")


def fig04_branch_termination_ac() -> None:
    """Viscous branch termination curve a -> a_c^visc: -Omega'(0), ||Omega||_inf, lambda_1(a), multi-grid."""
    bt = json.loads((DATA_DIR / "p1_branch_termination.json").read_text())
    sup = json.loads((DATA_DIR / "p1_supplemental_checks.json").read_text())
    ac_best = sup["ac_visc_refinement"][-1]["a_c_visc"]  # N=384, L=16.0

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.70))
    fig.subplots_adjust(wspace=0.45)

    # Panel (a): -Omega'(0) and ||Omega||_inf vs a
    ax = axes[0]
    c256 = bt["configs"]["N256_L4"]
    recs = c256["records"]
    a_v = np.array([r["a"] for r in recs], dtype=np.float64)
    omd0 = np.array([r["abs_omega_d0"] for r in recs], dtype=np.float64)
    ominf = np.array([r["omega_inf"] for r in recs], dtype=np.float64)
    ax.plot(a_v, ominf, "s-", color=NAVY, lw=1.6, ms=3.8, label=r"$\|\Omega\|_\infty$ ($O(1)$ limit)")
    ax.plot(a_v, omd0, "o-", color=CRIMSON, lw=1.6, ms=3.8, label=r"$-\Omega'(0) = 2\sqrt{\hat{\nu}}$")
    ax.axvline(c256["a_c_visc"], color=SLATE, ls="--", lw=1.0, label=rf"$a_c^{{\mathrm{{visc}}}}\approx {ac_best:.5f}$")
    ax.set_xlabel(r"Advection weight $a$")
    ax.set_ylabel(r"Amplitude / origin slope")
    ax.set_title(r"(a) Viscous Branch Approach to $a_c^{\mathrm{visc}}$")
    ax.grid(True, alpha=0.6)
    ax.legend(loc="lower left", fontsize=7.5)

    # Panel (b): Power-law scaling near a_c^visc (log-log vs a_c - a)
    ax = axes[1]
    c192_l6 = bt["configs"]["N192_L6"]
    r6 = c192_l6["records"]
    da = np.array([r["a_star_minus_a"] for r in r6], dtype=np.float64)
    nuh = np.array([r["nu_hat"] for r in r6], dtype=np.float64)
    d0_6 = np.array([r["abs_omega_d0"] for r in r6], dtype=np.float64)
    lam_raw = [r["spectrum"]["lambda_1_nontime_real"] for r in r6]
    l_mask = np.array([v is not None and v < 0 for v in lam_raw], dtype=bool)
    lam_neg = np.array([-v if (v is not None and v < 0) else np.nan for v in lam_raw], dtype=np.float64)

    ax.loglog(da, nuh, "o-", color=NAVY, lw=1.5, ms=4.0, label=r"$\hat{\nu} \propto (a_c-a)^{1.03}$")
    ax.loglog(da, d0_6, "s-", color=CRIMSON, lw=1.5, ms=3.8, label=r"$-\Omega'(0) \propto (a_c-a)^{0.51}$")
    ax.loglog(da[l_mask], lam_neg[l_mask], "^-", color=TEAL, lw=1.4, ms=4.0, label=r"$-\lambda_1(a)$ (leading mode)")
    # Reference 1 and 1/2 slopes
    da_ref = np.array([1e-5, 2e-3])
    ax.loglog(da_ref, 1.75 * da_ref ** 1.0, ":", color=NAVY, lw=1.0, alpha=0.7)
    ax.loglog(da_ref, 2.65 * da_ref ** 0.5, ":", color=CRIMSON, lw=1.0, alpha=0.7)
    ax.set_xlabel(r"Distance to threshold $a_c - a$")
    ax.set_ylabel(r"Scaling quantity")
    ax.set_title(r"(b) Critical Scaling ($N=192, L=6$)")
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(loc="lower right", fontsize=7.3)

    # Panel (c): Multi-resolution & domain-scale convergence of a_c^visc
    ax = axes[2]
    ac_list = sup["ac_visc_refinement"]
    for L_val, col, mk in ((4.0, CRIMSON, "o"), (6.0, NAVY, "s"), (10.0, TEAL, "^"), (16.0, AMBER, "D")):
        pts = [p for p in ac_list if abs(p["L"] - L_val) < 1e-9]
        if pts:
            ax.plot([p["N"] for p in pts], [p["a_c_visc"] for p in pts], f"{mk}-", color=col, lw=1.5, ms=5.8,
                    label=rf"$L={int(L_val)}$")
    ax.axhline(ac_best, color=SLATE, ls="--", lw=0.9, label=rf"Ref: {ac_best:.6f}")
    ax.set_xlabel(r"Basis size $N$")
    ax.set_ylabel(r"Critical threshold $a_c^{\mathrm{visc}}$")
    ax.set_title(r"(c) Multi-Grid Convergence of $a_c^{\mathrm{visc}}$")
    ax.ticklabel_format(axis="y", useOffset=False)
    ax.grid(True, alpha=0.6)
    ax.legend(loc="upper right", fontsize=7.6)

    _save(fig, "fig04_branch_termination_ac")


def fig05_hypodissipative_and_imex() -> None:
    """1D hypodissipative alpha-branches (a=0.25, 0.30, 0.35) + IMEX ARS(2,2,2) blowup verification."""
    hi = json.loads((DATA_DIR / "p1_hypodissipative_and_imex.json").read_text())
    sup = json.loads((DATA_DIR / "p1_supplemental_checks.json").read_text())
    hi_npz = np.load(DATA_DIR / "p1_hypodissipative_and_imex.npz")

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.70))
    fig.subplots_adjust(wspace=0.45)

    # Panel (a): Hypodissipative alpha-branches
    ax = axes[0]
    br_specs = [
        ("a025_N96_L4", r"$a=0.25$ ($N=96, L=4$)", TEAL, "-"),
        ("a030_N96_L4", r"$a=0.30$ ($N=96, L=4$)", NAVY, "-"),
        ("a030_N96_L6", r"$a=0.30$ ($N=96, L=6$)", AMBER, "--"),
        ("a035_N96_L4", r"$a=0.35$ ($N=96, L=4$)", CRIMSON, "-"),
    ]
    for tag, lbl, col, ls in br_specs:
        b = hi["hypodissipative_branches"][tag]
        pts = b["branch_points"]
        al = np.array([p["alpha"] for p in pts], dtype=np.float64)
        nuh = np.array([p["nu_hat"] for p in pts], dtype=np.float64)
        ax.plot(al, nuh, ls, color=col, lw=1.6, label=lbl)
    ax.axvline(1.0, color=SLATE, ls=":", lw=1.0, label=r"Viscous $\alpha=1$")
    ax.set_xlim(0.70, 2.55)
    ax.set_ylim(-0.08, 3.0)
    ax.set_xlabel(r"Fractional exponent $\alpha$")
    ax.set_ylabel(r"Normalized dissipation $\hat{\nu}$")
    ax.set_title(r"(a) Hypodissipative $\alpha$-Branches ($M_{\mathrm{phys}}=0$)")
    ax.grid(True, alpha=0.6)
    ax.legend(loc="lower right", fontsize=6.9)

    # Panel (b): IMEX ARS(2,2,2) temporal self-convergence (2nd order)
    ax = axes[1]
    for key, col, mk, lbl in (
        ("a030", NAVY, "o", r"$a=0.30$ ($N=192$)"),
        ("a025", TEAL, "s", r"$a=0.25$ ($N=192$)"),
    ):
        ic = sup["imex_temporal_convergence"][key]
        dts = np.array(ic["dts"][:-1], dtype=np.float64)
        diffs = np.array(ic["self_diffs_inf"], dtype=np.float64)
        ax.loglog(dts, diffs, f"{mk}-", color=col, lw=1.6, ms=5.5,
                  label=lbl + rf" ($p\approx{ic['self_convergence_orders'][-1]:.3f}$)")
    dt_ref = np.array([4e-4, 4e-3])
    ax.loglog(dt_ref, 0.14 * dt_ref ** 2, "--", color=CRIMSON, lw=1.2, label=r"$O(\Delta t^2)$ slope")
    ax.set_xlabel(r"Time step $\Delta t$")
    ax.set_ylabel(r"Self-convergence $\|u_{\Delta t} - u_{\Delta t/2}\|_\infty$")
    ax.set_title(r"(b) IMEX ARS(2,2,2) 2nd-Order Convergence")
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(loc="lower right", fontsize=7.3)

    # Panel (c): Exact self-similar blowup error vs spatial floor (dt=2.5e-4..4e-3)
    ax = axes[2]
    for key, col, mk, lbl in (
        ("a030", NAVY, "o", r"$a=0.30$ ($N=192$)"),
        ("a025", TEAL, "s", r"$a=0.25$ ($N=192$)"),
    ):
        ic = sup["imex_temporal_convergence"][key]
        dts = np.array(ic["dts"], dtype=np.float64)
        errs = np.array([r["rel_err_vs_ss"] for r in ic["runs"]], dtype=np.float64)
        ax.loglog(dts, errs, f"{mk}-", color=col, lw=1.6, ms=5.5, label=lbl)
    ax.axhline(8.126e-7, color=NAVY, ls=":", lw=1.0, alpha=0.75, label=r"$a=0.30, N=128$ floor ($8.1\times 10^{-7}$)")
    ax.axhline(3.932e-7, color=TEAL, ls=":", lw=1.0, alpha=0.75, label=r"$a=0.25, N=128$ floor ($3.9\times 10^{-7}$)")
    ax.set_ylim(1.0e-7, 2.1e-6)
    ax.set_xlabel(r"Time step $\Delta t$")
    ax.set_ylabel(r"Rel. $L^\infty$ error vs. exact blowup ($t=0.04T^*$)")
    ax.set_title(r"(c) Self-Similar Blowup Law Verification")
    ax.grid(True, which="both", alpha=0.55)
    ax.legend(loc="upper left", fontsize=6.8)

    _save(fig, "fig05_hypodissipative_and_imex")


def main() -> None:
    fig01_l1_obstruction_and_core_split()
    fig02_arb_convergence_a030()
    fig03_certified_a_band()
    fig04_branch_termination_ac()
    fig05_hypodissipative_and_imex()


if __name__ == "__main__":
    main()
