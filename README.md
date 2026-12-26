# viscous-gclm-banach-cap

Reproducible code, 64-digit `Arb` computer-assisted proof (CAP) verifier, archived profiles, figures, and manuscript accompanying:

> **Muhammed Miraç Özer**, *Unconditional Banach-Space Computer-Assisted Proofs, Spectral Obstructions, and Branch Termination for Self-Similar Viscous gCLM Singularities* (2026).

## Overview

- **Sequence-space obstruction:** Demonstrates why rational-trigonometric $\ell^1_\nu$ verification fails ($k^3|b_k| \to 1.161446$, $\|I - D^{-1}(-\partial_{xx})\|_{\ell^1} = 1.678864 \ge 5/3 > 1$).
- **Unconditional 64-digit `Arb` Banach-space proofs:** Zero-sampling Radii-Polynomial existence and local uniqueness proofs on $B_\gamma = L^1((0,\infty), \mathrm{e}^{\gamma\xi}\,\mathrm{d}\xi)$ with analytic logarithmic core splitting across $a \in \{0.15, 0.18, 0.20, 0.22, 0.25, 0.28, 0.30\}$ (plus resolution ladder $N \in \{128, 192, 256, 384\}$ at $a = 0.30$).
- **Branch termination & dynamical verification:** Pinpoints $a_c^{\mathrm{visc}} = 0.386490 \pm 5.5\times 10^{-6}$ as a scale-diverging inviscid $\gamma = 1/2$ limit ($\ell_{\mathrm{scale}} = \hat{\nu}^{-1/2} \to \infty$), verifies the inviscid benchmark to $6.77\times 10^{-15}$, continues stable fractional branches ($M_{\mathrm{phys}} = 0$) up to $\alpha = 2.8678$ at $a = 0.30$, and confirms the exact self-similar blowup law via second-order IMEX ARS(2,2,2).

## Quick Referee Verification

Requires Python 3.11+ with `numpy`, `scipy`, `mpmath`, `python-flint`, `matplotlib`, and `pytest`:

```bash
python3 verify_1d_gclm_cap.py --skip-live  # Instant algebraic & 64-digit C_quad check (< 2 s)
python3 verify_1d_gclm_cap.py              # Full JSON check + live flagship (a=0.30, N=192) Arb proof (~6.6 min)
python3 verify_1d_gclm_cap.py --all        # Live re-verification of all certified entries
pytest benchmarks/test_1d_gclm_inviscid_viscous.py -v
```

## Repository Layout

- `src/` — Pure classical 1D spectral, rational-Hilbert, fractional Laplacian, pseudo-arclength continuation, and 64-digit `flint.arb` $B_\gamma$ CAP modules.
- `verify_1d_gclm_cap.py` — Standalone referee verification script.
- `benchmarks/` — Independent operator, inviscid, and `Arb` unit tests.
- `scripts/` — Experiment and figure-generation scripts.
- `data/` — Archived core profiles (`.npz`) and deterministic JSON outputs.
- `figures/` — Vector PDF and 300-DPI PNG figures (`fig01`–`fig05`).
- `manuscript/` — LaTeX source (`main.tex`, `references.bib`, `cover_letter_jns.tex`), compiled PDFs, Springer Word `.docx` files, and clean LaTeX source archive (`Ozer_2026_JNS_LaTeX_Source.zip`).

## License

MIT License (see [LICENSE](LICENSE)).
