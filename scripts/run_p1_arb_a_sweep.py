"""Paper A Step 1: Expanded unconditional 64-digit Arb Banach-space CAP sweep over a in [0.15, 0.36]
plus N in {128, 192, 256, 384} and domain-scale convergence ladder at a = 0.30.

Saves incremental checkpoints to data/p1_arb_a_sweep.{json,npz}.
Strictly zero modifications to files outside .
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import flint
import numpy as np

P1_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = P1_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.gclm_1d_banach_cap import (  # noqa: E402
    AnalyticCorePsiBar,
    FourierSineIntegralGCLM,
)
from src.io_provenance import get_code_provenance  # noqa: E402

ARB_DPS = 64
OUT_JSON = P1_ROOT / "data" / "p1_arb_a_sweep.json"
OUT_NPZ = P1_ROOT / "data" / "p1_arb_a_sweep.npz"

TARGET_A_LIST = [0.15, 0.18, 0.20, 0.22, 0.25, 0.28, 0.30, 0.32, 0.34, 0.35, 0.36]


def _peak_rss_mb() -> float:
    val = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return val / (1024.0 * 1024.0) if sys.platform == "darwin" else val / 1024.0


def _arb_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Run a single zero-sampling 64-digit Arb CAP certification in an isolated worker."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    flint.ctx.dps = int(job.get("dps", ARB_DPS))

    a_val = float(job["a"])
    r0 = float(job["R0"])
    rc = float(job.get("Rc", 0.25))
    m_core = int(job.get("M_core", 6))
    m_tail = int(job.get("M_tail", 24))
    q_core = int(job.get("q_core", 6))
    init_state = (float(job["init_c_bar"]), np.asarray(job["init_xi"], dtype=np.float64), np.asarray(job["init_psi_reg"], dtype=np.float64))

    t0 = time.perf_counter()
    core = AnalyticCorePsiBar(
        a=a_val, R0=r0, Rc=rc, M_core=m_core, M_tail=m_tail, q=q_core, init_state=init_state
    )
    if core.solve_res_inf >= 1e-12:
        raise RuntimeError(f"Job {job['tag']} failed strict residual gate: {core.solve_res_inf:.3e}")

    solver = FourierSineIntegralGCLM(
        M_in=int(job["M_in"]),
        M_out=int(job["M_out"]),
        R0=r0,
        Xi_max=float(job["Xi_max"]),
        gamma=float(job["gamma"]),
    )
    cert = solver.certify_cap_arb(
        core,
        a_f=a_val,
        dps=int(job.get("dps", ARB_DPS)),
        n_sub_t=int(job.get("n_sub_t", 3)),
        n_tail_boxes=int(job.get("n_tail_boxes", 12)),
    )
    dt = time.perf_counter() - t0
    rec = asdict(cert)
    rec.update(
        {
            "tag": job["tag"],
            "group": job["group"],
            "M_core": m_core,
            "M_tail": m_tail,
            "Rc": rc,
            "q_core": q_core,
            "core_c_bar": float(core.c_bar),
            "core_solve_res_inf": float(core.solve_res_inf),
            "core_solve_iters": int(core.solve_iters),
            "worker_elapsed_sec": float(dt),
            "worker_peak_rss_mb": _peak_rss_mb(),
            "arb_dps_verified": int(ARB_DPS),
        }
    )
    return rec


def _save_checkpoint(payload: dict[str, Any]) -> None:
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _lock_cores_by_a() -> tuple[dict[float, AnalyticCorePsiBar], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Lock AnalyticCorePsiBar profiles across a in [0.15, 0.36] with adapted (R0, M_tail)."""
    core_configs: dict[float, tuple[float, int]] = {
        0.15: (12.5, 40),
        0.18: (11.5, 36),
        0.20: (10.5, 36),
        0.22: (9.5, 32),
        0.25: (7.5, 24),
        0.28: (7.5, 24),
        0.30: (7.5, 24),
        0.32: (5.8, 24),
        0.34: (5.5, 24),
        0.35: (5.2, 24),
        0.36: (5.0, 24),
    }

    cores: dict[float, AnalyticCorePsiBar] = {}
    core_summary: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}

    core30 = AnalyticCorePsiBar(a=0.30, R0=7.5, Rc=0.25, M_core=6, M_tail=24, q=6)
    assert core30.solve_res_inf < 1e-12, f"a=0.30 res={core30.solve_res_inf:.3e}"
    cores[0.30] = core30

    # Continuation downward from 0.30
    prev = core30
    for av in (0.28, 0.25, 0.22, 0.20, 0.18, 0.15):
        r0, m_tail = core_configs[av]
        c = AnalyticCorePsiBar(
            a=av,
            R0=r0,
            Rc=0.25,
            M_core=6,
            M_tail=m_tail,
            q=6,
            init_state=(prev.c_bar, prev.xi, prev.psi_reg),
        )
        assert c.solve_res_inf < 1e-12, f"a={av} res={c.solve_res_inf:.3e}"
        cores[av] = c
        prev = c

    # Continuation upward from 0.30
    prev = core30
    for av in (0.32, 0.34, 0.35, 0.36):
        r0, m_tail = core_configs[av]
        c = AnalyticCorePsiBar(
            a=av,
            R0=r0,
            Rc=0.25,
            M_core=6,
            M_tail=m_tail,
            q=6,
            init_state=(prev.c_bar, prev.xi, prev.psi_reg),
        )
        assert c.solve_res_inf < 1e-12, f"a={av} res={c.solve_res_inf:.3e}"
        cores[av] = c
        prev = c

    for av in TARGET_A_LIST:
        c = cores[av]
        key = f"a{int(round(av * 100)):03d}"
        arrays[f"{key}_c_bar"] = np.array([c.c_bar], dtype=np.float64)
        arrays[f"{key}_psi_reg"] = c.psi_reg.astype(np.float64)
        arrays[f"{key}_xi"] = c.xi.astype(np.float64)
        arrays[f"{key}_edges"] = c.edges.astype(np.float64)
        arrays[f"{key}_meta"] = np.array([c.a, c.R0, c.Rc, c.M_core, c.M_tail, c.q, c.om_x0, c.solve_res_inf], dtype=np.float64)
        core_summary.append(
            {
                "a": av,
                "R0": c.R0,
                "Rc": c.Rc,
                "M_core": c.M_core,
                "M_tail": c.M_tail,
                "c_bar": float(c.c_bar),
                "om_x0": float(c.om_x0),
                "solve_res_inf": float(c.solve_res_inf),
                "solve_iters": int(c.solve_iters),
                "psi_tail_abs": float(abs(c.psi_reg[-1])),
            }
        )
        print(
            f"[Core locked] a={av:.2f} R0={c.R0:.1f} M_tail={c.M_tail} "
            f"res={c.solve_res_inf:.2e} c_bar={c.c_bar:.4f} om'(0)={c.om_x0:.6f} |psi(R0)|={abs(c.psi_reg[-1]):.2e}",
            flush=True,
        )

    # Also save domain-scale-B core at a=0.30 (R0=8.0)
    core30_sb = AnalyticCorePsiBar(
        a=0.30, R0=8.0, Rc=0.25, M_core=6, M_tail=24, q=6, init_state=(core30.c_bar, core30.xi, core30.psi_reg)
    )
    assert core30_sb.solve_res_inf < 1e-12
    arrays["a030_scale_b_c_bar"] = np.array([core30_sb.c_bar], dtype=np.float64)
    arrays["a030_scale_b_psi_reg"] = core30_sb.psi_reg.astype(np.float64)
    arrays["a030_scale_b_xi"] = core30_sb.xi.astype(np.float64)
    arrays["a030_scale_b_edges"] = core30_sb.edges.astype(np.float64)
    arrays["a030_scale_b_meta"] = np.array([0.30, 8.0, 0.25, 6, 24, 6, core30_sb.om_x0, core30_sb.solve_res_inf], dtype=np.float64)

    return cores, arrays, core_summary


def _make_job(
    tag: str,
    group: str,
    core: AnalyticCorePsiBar,
    m_in: int,
    m_out: int,
    r0: float,
    xi_max: float,
    gamma: float,
    m_tail: int | None = None,
) -> dict[str, Any]:
    return {
        "tag": tag,
        "group": group,
        "a": float(core.a),
        "R0": float(r0),
        "Rc": float(core.Rc),
        "M_core": int(core.M_core),
        "M_tail": int(core.M_tail if m_tail is None else m_tail),
        "q_core": int(core.q),
        "M_in": int(m_in),
        "M_out": int(m_out),
        "Xi_max": float(xi_max),
        "gamma": float(gamma),
        "dps": ARB_DPS,
        "n_sub_t": 3,
        "n_tail_boxes": 12,
        "init_c_bar": float(core.c_bar),
        "init_xi": core.xi.tolist(),
        "init_psi_reg": core.psi_reg.tolist(),
    }


def main() -> None:
    t_wall0 = time.perf_counter()
    prov = get_code_provenance(REPO_ROOT)

    cores, arrays, core_summary = _lock_cores_by_a()
    np.savez_compressed(OUT_NPZ, **arrays)
    print(f"Saved core profiles archive: {OUT_NPZ}", flush=True)

    # Phase 1: Parallel primary sweep (N in {128, 192, 256})
    primary_jobs = [
        # a=0.30 N-convergence ladder (N=128, 192, 256) + scale B
        _make_job("a030_n128", "a030_ladder", cores[0.30], 36, 28, 7.5, 15.0, 1.80),
        _make_job("a030_n192", "a030_ladder", cores[0.30], 56, 40, 7.5, 15.8, 1.80),
        _make_job("a030_n256", "a030_ladder", cores[0.30], 76, 52, 7.5, 16.8, 1.80),
        _make_job("a030_n256_scale_b", "a030_ladder", cores[0.30], 76, 52, 8.0, 17.3, 1.75),
        # Adapted primary sweep across a in [0.15, 0.36] \ {0.30}
        _make_job("a028_n192", "a_sweep", cores[0.28], 56, 40, 7.5, 15.8, 1.80),
        _make_job("a025_n256", "a_sweep", cores[0.25], 76, 52, 7.5, 16.8, 1.80),
        _make_job("a022_n256", "a_sweep", cores[0.22], 76, 52, 9.5, 18.5, 1.35, m_tail=32),
        _make_job("a020_n256", "a_sweep", cores[0.20], 84, 44, 10.5, 20.0, 1.15, m_tail=36),
        _make_job("a018_n256", "a_sweep", cores[0.18], 84, 44, 11.5, 21.5, 1.05, m_tail=36),
        _make_job("a015_n256", "a_sweep", cores[0.15], 84, 44, 12.5, 23.5, 0.90, m_tail=40),
        _make_job("a032_n256", "a_sweep", cores[0.32], 76, 52, 5.8, 14.8, 2.40),
        _make_job("a034_n256", "a_sweep", cores[0.34], 76, 52, 5.5, 14.8, 2.70),
        _make_job("a035_n256", "a_sweep", cores[0.35], 76, 52, 5.2, 14.5, 2.80),
        _make_job("a036_n256", "a_sweep", cores[0.36], 76, 52, 5.0, 14.2, 3.00),
    ]

    retry_specs: dict[float, tuple[int, int, float, float, float, int]] = {
        0.15: (128, 64, 13.0, 25.0, 0.85, 44),
        0.18: (128, 64, 12.0, 23.0, 1.00, 40),
        0.20: (128, 64, 11.0, 21.5, 1.10, 40),
        0.22: (120, 72, 10.0, 19.5, 1.30, 36),
        0.28: (76, 52, 7.5, 16.8, 1.80, 24),
        0.32: (120, 72, 5.6, 15.0, 2.50, 24),
        0.34: (124, 68, 5.2, 15.0, 2.80, 24),
        0.35: (128, 64, 5.0, 15.0, 2.90, 24),
        0.36: (128, 64, 4.8, 14.8, 3.10, 24),
    }

    results_by_tag: dict[str, dict[str, Any]] = {}

    def _build_payload() -> dict[str, Any]:
        ladder_tags = ["a030_n128", "a030_n192", "a030_n256", "a030_n384", "a030_n256_scale_b"]
        ladder = {t: results_by_tag[t] for t in ladder_tags if t in results_by_tag}

        a_entries = []
        certified_as = []
        for av in TARGET_A_LIST:
            atts = [r for r in results_by_tag.values() if abs(r["a"] - av) < 1e-12]
            if not atts:
                continue
            # Prefer certified with smallest r_minus, else largest discriminant
            cert_atts = [r for r in atts if r["certified"]]
            if cert_atts:
                best = min(cert_atts, key=lambda r: r["r_minus"])
                certified_as.append(av)
                status = "certified"
            else:
                best = max(atts, key=lambda r: r["delta_discriminant"])
                status = "uncertified"
            a_entries.append({"a": av, "status": status, "best": best, "attempts": sorted(atts, key=lambda r: (r["N"], r["tag"]))})

        return {
            "experiment": "p1_arb_a_sweep",
            "provenance": prov,
            "parameters": {"arb_dps": ARB_DPS, "target_a_list": TARGET_A_LIST, "n_sub_t": 3, "n_tail_boxes": 12},
            "elapsed_sec": float(time.perf_counter() - t_wall0),
            "peak_rss_mb_parent": _peak_rss_mb(),
            "core_summary": core_summary,
            "a030_convergence_ladder": ladder,
            "a_interval_map": a_entries,
            "certified_a_values": certified_as,
            "all_results_by_tag": results_by_tag,
            "arrays_npz": "data/p1_arb_a_sweep.npz",
        }

    print(f"\n=== Phase 1: Running {len(primary_jobs)} primary 64-digit Arb jobs (max_workers=4) ===", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_arb_worker, j): j["tag"] for j in primary_jobs}
        for fut in as_completed(futs):
            tag = futs[fut]
            rec = fut.result()
            results_by_tag[tag] = rec
            print(
                f"  [{tag:20s}] a={rec['a']:.2f} N={rec['N']:3d} gam={rec['gamma']:.2f} R0={rec['R0']:.1f} | "
                f"Y0={rec['Y0']:.3e} Z0={rec['Z0']:.4f} Z1={rec['Z1']:.4f} Z0+Z1={rec['Z0_plus_Z1']:.4f} "
                f"||A||={rec['A_N_B_norm']:.2f} Z2={rec['Z2']:.2f} "
                f"cert={rec['certified']} r-={rec['r_minus']} t={rec['worker_elapsed_sec']:.1f}s",
                flush=True,
            )
            _save_checkpoint(_build_payload())

    # Phase 2: a=0.30 N=384 + retries for any uncertified a value (max_workers=2 for memory safety)
    retry_jobs = [
        _make_job("a030_n384", "a030_ladder", cores[0.30], 116, 76, 7.5, 17.8, 1.80),
    ]
    for av in TARGET_A_LIST:
        if av in retry_specs:
            atts = [r for r in results_by_tag.values() if abs(r["a"] - av) < 1e-12]
            if not any(r["certified"] for r in atts):
                m_in, m_out, r0, xi_m, gam, mt = retry_specs[av]
                n_tot = 2 * (m_in + m_out)
                retry_jobs.append(
                    _make_job(f"a{int(round(av*100)):03d}_n{n_tot}_retry", "a_sweep_retry", cores[av], m_in, m_out, r0, xi_m, gam, m_tail=mt)
                )

    print(f"\n=== Phase 2: Running {len(retry_jobs)} N=384 / retry 64-digit Arb jobs (max_workers=2) ===", flush=True)
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(_arb_worker, j): j["tag"] for j in retry_jobs}
        for fut in as_completed(futs):
            tag = futs[fut]
            rec = fut.result()
            results_by_tag[tag] = rec
            print(
                f"  [{tag:20s}] a={rec['a']:.2f} N={rec['N']:3d} gam={rec['gamma']:.2f} R0={rec['R0']:.1f} | "
                f"Y0={rec['Y0']:.3e} Z0={rec['Z0']:.4f} Z1={rec['Z1']:.4f} Z0+Z1={rec['Z0_plus_Z1']:.4f} "
                f"||A||={rec['A_N_B_norm']:.2f} Z2={rec['Z2']:.2f} "
                f"cert={rec['certified']} r-={rec['r_minus']} t={rec['worker_elapsed_sec']:.1f}s",
                flush=True,
            )
            _save_checkpoint(_build_payload())

    payload = _build_payload()
    _save_checkpoint(payload)
    print(f"\nDONE p1_arb_a_sweep in {payload['elapsed_sec']:.1f}s | certified={payload['certified_a_values']}", flush=True)


if __name__ == "__main__":
    main()
