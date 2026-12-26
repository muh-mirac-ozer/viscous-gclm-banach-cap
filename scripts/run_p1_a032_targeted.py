#!/usr/bin/env python3
"""Targeted N=384 64-digit Arb closure attempt for a = 0.32 with larger Xi_max = 21.0.

Tests two adapted (R0, gamma) pairs:
  - a032_n384_gam20: M_in=116, M_out=76 (N=384), R0=6.8, Xi_max=21.0, gamma=2.00, M_tail=24
  - a032_n384_gam22: M_in=116, M_out=76 (N=384), R0=6.5, Xi_max=21.0, gamma=2.20, M_tail=24

Merges both results honestly into data/p1_arb_a_sweep.json.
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

ARB_DPS = 64
OUT_JSON = P1_ROOT / "data" / "p1_arb_a_sweep.json"
OUT_NPZ = P1_ROOT / "data" / "p1_arb_a_sweep.npz"


def _peak_rss_mb() -> float:
    val = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return val / (1024.0 * 1024.0) if sys.platform == "darwin" else val / 1024.0


def _run_one(cfg: dict[str, Any]) -> dict[str, Any]:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    flint.ctx.dps = ARB_DPS

    init_state = (
        float(cfg["init_c_bar"]),
        np.asarray(cfg["init_xi"], dtype=np.float64),
        np.asarray(cfg["init_psi_reg"], dtype=np.float64),
    )
    t0 = time.perf_counter()
    core = AnalyticCorePsiBar(
        a=0.32,
        R0=float(cfg["R0"]),
        Rc=0.25,
        M_core=6,
        M_tail=int(cfg["M_tail"]),
        q=6,
        init_state=init_state,
    )
    if core.solve_res_inf >= 1e-12:
        raise RuntimeError(f"{cfg['tag']} failed core residual gate: {core.solve_res_inf:.3e}")

    solver = FourierSineIntegralGCLM(
        M_in=int(cfg["M_in"]),
        M_out=int(cfg["M_out"]),
        R0=float(cfg["R0"]),
        Xi_max=float(cfg["Xi_max"]),
        gamma=float(cfg["gamma"]),
    )
    cert = solver.certify_cap_arb(
        core,
        a_f=0.32,
        dps=ARB_DPS,
        n_sub_t=3,
        n_tail_boxes=12,
    )
    dt = time.perf_counter() - t0
    rec = asdict(cert)
    rec.update(
        {
            "tag": cfg["tag"],
            "group": "a032_targeted",
            "M_core": 6,
            "M_tail": int(cfg["M_tail"]),
            "Rc": 0.25,
            "q_core": 6,
            "core_c_bar": float(core.c_bar),
            "core_solve_res_inf": float(core.solve_res_inf),
            "core_solve_iters": int(core.solve_iters),
            "worker_elapsed_sec": float(dt),
            "worker_peak_rss_mb": _peak_rss_mb(),
            "arb_dps_verified": int(ARB_DPS),
        }
    )
    return rec


def main() -> None:
    npz = np.load(OUT_NPZ)
    init_c_bar = float(npz["a032_c_bar"][0])
    init_xi = np.asarray(npz["a032_xi"], dtype=np.float64).tolist()
    init_psi_reg = np.asarray(npz["a032_psi_reg"], dtype=np.float64).tolist()

    cfgs = [
        {
            "tag": "a032_n384_gam20",
            "M_in": 116,
            "M_out": 76,
            "R0": 6.8,
            "Xi_max": 21.0,
            "gamma": 2.00,
            "M_tail": 24,
            "init_c_bar": init_c_bar,
            "init_xi": init_xi,
            "init_psi_reg": init_psi_reg,
        },
        {
            "tag": "a032_n384_gam22",
            "M_in": 116,
            "M_out": 76,
            "R0": 6.5,
            "Xi_max": 21.0,
            "gamma": 2.20,
            "M_tail": 24,
            "init_c_bar": init_c_bar,
            "init_xi": init_xi,
            "init_psi_reg": init_psi_reg,
        },
    ]

    t_start = time.perf_counter()
    print("Running 2 targeted a=0.32 N=384 64-digit Arb jobs (max_workers=2)...", flush=True)
    out: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_run_one, c) for c in cfgs]
        for fut in as_completed(futs):
            r = fut.result()
            out.append(r)
            print(
                f"  [{r['tag']}] gam={r['gamma']:.2f} R0={r['R0']:.1f} Xi={r['Xi_max']:.1f} | "
                f"Y0={r['Y0']:.3e} (fin={r['Y0_fin']:.3e} proj={r['Y0_proj']:.3e}) "
                f"Z0={r['Z0']:.4f} Z1={r['Z1']:.4f} (fin={r['Z1_fin_combined']:.4f} tail={r['Z1_tail']:.4f}) "
                f"Z0+Z1={r['Z0_plus_Z1']:.4f} ||A||={r['A_N_B_norm']:.2f} Z2={r['Z2']:.2f} "
                f"Delta={r['delta_discriminant']:.3e} cert={r['certified']} r-={r['r_minus']} "
                f"t={r['worker_elapsed_sec']:.1f}s",
                flush=True,
            )

    payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    for r in out:
        payload["all_results_by_tag"][r["tag"]] = r

    a_entries: list[dict[str, Any]] = []
    cert_as: list[float] = []
    for av in payload["parameters"]["target_a_list"]:
        atts = [r for r in payload["all_results_by_tag"].values() if abs(r["a"] - av) < 1e-12]
        if not atts:
            continue
        ca = [r for r in atts if r["certified"]]
        if ca:
            best = min(ca, key=lambda r: r["r_minus"])
            cert_as.append(av)
            status = "certified"
        else:
            best = max(atts, key=lambda r: r["delta_discriminant"])
            status = "uncertified"
        a_entries.append(
            {
                "a": av,
                "status": status,
                "best": best,
                "attempts": sorted(atts, key=lambda r: (r["N"], r["tag"])),
            }
        )

    payload["a_interval_map"] = a_entries
    payload["certified_a_values"] = cert_as
    payload["elapsed_sec"] = float(payload.get("elapsed_sec", 0.0) + (time.perf_counter() - t_start))
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"UPDATED {OUT_JSON.name} | certified_a_values = {cert_as}", flush=True)


if __name__ == "__main__":
    main()
