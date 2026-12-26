#!/usr/bin/env python3
"""Standalone referee verification script for the 1D viscous gCLM Banach-space CAP proofs.

Usage:
    python3 verify_1d_gclm_cap.py             # Check all JSON bounds + live 64-digit Arb re-check on flagship a=0.30, N=192
    python3 verify_1d_gclm_cap.py --skip-live # Instant algebraic + C_quad check (< 2s)
    python3 verify_1d_gclm_cap.py --all       # Live re-run certify_cap_arb for every certified a-value

Exits with code 0 if and only if every required verification check passes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import flint
import numpy as np

P1_ROOT = Path(__file__).resolve().parent
REPO_ROOT = P1_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.gclm_1d_banach_cap import (  # noqa: E402
    AnalyticCorePsiBar,
    FourierSineIntegralGCLM,
    rigorous_C_quad_arb,
)

ARB_DPS = 64
DATA_JSON = P1_ROOT / "data" / "p1_arb_a_sweep.json"
DATA_NPZ = P1_ROOT / "data" / "p1_arb_a_sweep.npz"


def _upper_arb(val: float, pad_rel: float = 1e-13) -> flint.arb:
    """Convert an archived float64 upper bound into a strictly outward-padded Arb upper bound."""
    x = flint.arb(repr(float(val)))
    pad = abs(x) * flint.arb(str(pad_rel))
    return flint.arb((x + pad).upper())


def _check_radii_poly_arb(rec: dict[str, Any]) -> dict[str, Any]:
    """Verify the Radii-Polynomial inequalities in 64-digit flint.arb."""
    flint.ctx.dps = ARB_DPS
    Y0 = _upper_arb(rec["Y0"])
    Z0 = _upper_arb(rec["Z0"])
    Z1 = _upper_arb(rec["Z1"])
    Z2 = _upper_arb(rec["Z2"])

    one = flint.arb(1)
    Z_lin = Z0 + Z1
    slack = one - Z_lin
    delta = slack * slack - flint.arb(4) * Y0 * Z2

    lin_ok = bool(Z_lin < one)
    delta_ok = bool(delta > flint.arb(0))
    p_ok = False
    r_minus = None
    r_plus = None
    r0 = None
    p_r0 = None
    if lin_ok and delta_ok:
        sd = delta.sqrt()
        rm = (slack - sd) / (flint.arb(2) * Z2)
        rp = (slack + sd) / (flint.arb(2) * Z2)
        # Choose midpoint slightly inside (r_-, r_+)
        r0_arb = (rm * flint.arb("1.05")).min((rm + rp) / flint.arb(2))
        p_val = Z2 * r0_arb * r0_arb - slack * r0_arb + Y0
        p_ok = bool(p_val < flint.arb(0))
        r_minus = float(rm.mid())
        r_plus = float(rp.mid())
        r0 = float(r0_arb.mid())
        p_r0 = float(p_val.mid())

    return {
        "lin_ok": lin_ok,
        "delta_ok": delta_ok,
        "p_r0_ok": p_ok,
        "passed": bool(lin_ok and delta_ok and p_ok),
        "r_minus": r_minus,
        "r_plus": r_plus,
        "r0": r0,
        "p_r0": p_r0,
    }


def _live_recheck(rec: dict[str, Any], npz: np.lib.npyio.NpzFile) -> dict[str, Any]:
    """Re-run full zero-sampling 64-digit Arb certify_cap_arb from saved NPZ core profile."""
    flint.ctx.dps = ARB_DPS
    a_val = float(rec["a"])
    r0 = float(rec["R0"])
    if rec.get("tag") == "a030_n256_scale_b":
        key = "a030_scale_b"
    else:
        key = f"a{int(round(a_val * 100)):03d}"

    init_state = (
        float(npz[f"{key}_c_bar"][0]),
        np.asarray(npz[f"{key}_xi"], dtype=np.float64),
        np.asarray(npz[f"{key}_psi_reg"], dtype=np.float64),
    )
    t0 = time.perf_counter()
    core = AnalyticCorePsiBar(
        a=a_val,
        R0=r0,
        Rc=float(rec.get("Rc", 0.25)),
        M_core=int(rec.get("M_core", 6)),
        M_tail=int(rec.get("M_tail", 24)),
        q=int(rec.get("q_core", 6)),
        init_state=init_state,
    )
    solver = FourierSineIntegralGCLM(
        M_in=int(rec["M_in"]),
        M_out=int(rec["M_out"]),
        R0=r0,
        Xi_max=float(rec["Xi_max"]),
        gamma=float(rec["gamma"]),
    )
    cert = solver.certify_cap_arb(
        core,
        a_f=a_val,
        dps=ARB_DPS,
        n_sub_t=3,
        n_tail_boxes=12,
    )
    dt = time.perf_counter() - t0
    rel_y0 = abs(cert.Y0 - rec["Y0"]) / max(abs(rec["Y0"]), 1e-30)
    rel_z0 = abs(cert.Z0 - rec["Z0"]) / max(abs(rec["Z0"]), 1e-30)
    rel_z1 = abs(cert.Z1 - rec["Z1"]) / max(abs(rec["Z1"]), 1e-30)
    rel_z2 = abs(cert.Z2 - rec["Z2"]) / max(abs(rec["Z2"]), 1e-30)
    max_rel = max(rel_y0, rel_z0, rel_z1, rel_z2)
    matched = bool(cert.certified == rec["certified"] and max_rel < 1e-9 and core.solve_res_inf < 1e-12)
    return {
        "tag": rec["tag"],
        "certified": bool(cert.certified),
        "core_res_inf": float(core.solve_res_inf),
        "max_rel_diff": float(max_rel),
        "r_minus_live": cert.r_minus,
        "r_plus_live": cert.r_plus,
        "elapsed_sec": float(dt),
        "passed": bool(matched and cert.certified),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify 1D viscous gCLM 64-digit Arb CAP proofs.")
    parser.add_argument("--all", action="store_true", help="Live re-run certify_cap_arb for every certified a-value.")
    parser.add_argument("--skip-live", action="store_true", help="Skip live certify_cap_arb re-run.")
    args = parser.parse_args()

    if not DATA_JSON.exists() or not DATA_NPZ.exists():
        print(f"ERROR: Missing data files: {DATA_JSON} or {DATA_NPZ}", file=sys.stderr)
        return 2

    flint.ctx.dps = ARB_DPS
    payload = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    npz = np.load(DATA_NPZ)

    print(f"=== 1D Viscous gCLM CAP Referee Verifier (flint.ctx.dps = {ARB_DPS}) ===")
    print(f"Archive: {DATA_JSON.relative_to(REPO_ROOT)}")
    print(f"Git hash: {payload['provenance']['git_hash'][:12]} | Certified a-values: {payload['certified_a_values']}\n")

    # 1. Check C_quad and Radii-Polynomial inequalities across every certified entry
    all_ok = True
    cquad_cache: dict[tuple[float, float], float] = {}

    header = (
        f"{'Tag':<20} {'a':>5} {'N':>4} {'gamma':>5} {'R0':>4} "
        f"{'Y0':>10} {'Z0+Z1':>8} {'Z2':>7} {'r_minus':>10} {'Cquad_err':>10} {'Status':>6}"
    )
    print(header)
    print("-" * len(header))

    certified_records: list[dict[str, Any]] = []
    for tag, rec in sorted(payload["all_results_by_tag"].items(), key=lambda kv: (kv[1]["a"], kv[1]["N"], kv[0])):
        key_cq = (float(rec["gamma"]), float(rec["a"]))
        if key_cq not in cquad_cache:
            _, cq_arb = rigorous_C_quad_arb(key_cq[0], key_cq[1])
            cquad_cache[key_cq] = float(cq_arb.mid())
        cq_live = cquad_cache[key_cq]
        cq_rel_err = abs(cq_live - float(rec["C_quad"])) / max(abs(cq_live), 1e-30)

        rp = _check_radii_poly_arb(rec)
        if rec["certified"]:
            certified_records.append(rec)
            ok = bool(rp["passed"] and cq_rel_err < 1e-11 and rec["core_solve_res_inf"] < 1e-12)
            all_ok = all_ok and ok
            status = "PASS" if ok else "FAIL"
            rm_str = f"{rp['r_minus']:.3e}" if rp["r_minus"] is not None else "N/A"
        else:
            ok = bool((not rp["passed"]) and cq_rel_err < 1e-11)
            all_ok = all_ok and ok
            status = "UNCERT" if ok else "MISMATCH"
            rm_str = "-"

        print(
            f"{tag:<20} {rec['a']:5.2f} {rec['N']:4d} {rec['gamma']:5.2f} {rec['R0']:4.1f} "
            f"{rec['Y0']:10.3e} {rec['Z0_plus_Z1']:8.4f} {rec['Z2']:7.3f} {rm_str:>10} {cq_rel_err:10.2e} {status:>6}"
        )

    # 2. Live zero-sampling 64-digit Arb re-verification
    if not args.skip_live and certified_records:
        if args.all:
            targets = certified_records
        else:
            # Default: flagship a=0.30, N=192
            flag = [r for r in certified_records if r["tag"] == "a030_n192"]
            targets = flag if flag else [certified_records[0]]

        print(f"\n=== Live Zero-Sampling 64-Digit Arb Re-Execution ({len(targets)} profile(s)) ===")
        for rec in targets:
            res = _live_recheck(rec, npz)
            ok = res["passed"]
            all_ok = all_ok and ok
            print(
                f"  [{res['tag']:<20}] cert={res['certified']} core_res={res['core_res_inf']:.2e} "
                f"max_rel_diff={res['max_rel_diff']:.2e} r_-={res['r_minus_live']:.6e} "
                f"t={res['elapsed_sec']:.1f}s -> {'PASS' if ok else 'FAIL'}"
            )

    print(f"\nOVERALL RESULT: {'PASS' if all_ok else 'FAIL'} ({len(certified_records)} certified entries verified)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
