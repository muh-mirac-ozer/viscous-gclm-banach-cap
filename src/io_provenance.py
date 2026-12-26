"""Provenance and structured JSON/NPZ logging utilities (deterministic SHA-256 provenance)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def _read_git_object(git_dir: Path, sha_hex: str) -> tuple[str, bytes] | None:
    """Read a loose Git object by 40-char SHA-1 hex string."""
    obj_path = git_dir / "objects" / sha_hex[:2] / sha_hex[2:]
    if not obj_path.is_file():
        return None
    try:
        raw = zlib.decompress(obj_path.read_bytes())
    except zlib.error:
        return None
    nul = raw.find(b"\x00")
    if nul < 0:
        return None
    header = raw[:nul].decode("utf-8", errors="replace")
    obj_type = header.split(" ", 1)[0]
    return obj_type, raw[nul + 1 :]


def _collect_tree_blobs(git_dir: Path, tree_sha: str, prefix: str = "") -> dict[str, str]:
    """Recursively parse a Git tree object into {rel_path: blob_sha_hex}."""
    obj = _read_git_object(git_dir, tree_sha)
    if obj is None or obj[0] != "tree":
        return {}
    data = obj[1]
    out: dict[str, str] = {}
    i = 0
    while i < len(data):
        sp = data.find(b" ", i)
        nul = data.find(b"\x00", sp + 1)
        if sp < 0 or nul < 0 or nul + 21 > len(data):
            break
        mode = data[i:sp].decode("utf-8", errors="replace")
        name = data[sp + 1 : nul].decode("utf-8", errors="replace")
        entry_sha = data[nul + 1 : nul + 21].hex()
        i = nul + 21
        rel = f"{prefix}{name}"
        if mode == "40000":
            out.update(_collect_tree_blobs(git_dir, entry_sha, prefix=f"{rel}/"))
        else:
            out[rel] = entry_sha
    return out


def _read_git_provenance_pure_python(project_root: Path) -> tuple[str | None, bool | None, str]:
    """Read HEAD commit hash and dirty status directly from .git/ when git CLI is unavailable."""
    git_dir = project_root / ".git"
    head_file = git_dir / "HEAD"
    if not head_file.is_file():
        return None, None, "git_unavailable_or_not_a_repo"

    head_txt = head_file.read_text(encoding="utf-8").strip()
    git_hash: str | None = None
    if head_txt.startswith("ref: "):
        ref_rel = head_txt[5:].strip()
        ref_file = git_dir / ref_rel
        if ref_file.is_file():
            git_hash = ref_file.read_text(encoding="utf-8").strip()
        else:
            packed = git_dir / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    if not line or line.startswith(("#", "^")):
                        continue
                    parts = line.split(" ", 1)
                    if len(parts) == 2 and parts[1].strip() == ref_rel:
                        git_hash = parts[0].strip()
                        break
    elif len(head_txt) == 40 and all(c in "0123456789abcdefABCDEF" for c in head_txt):
        git_hash = head_txt.lower()

    if not git_hash or len(git_hash) != 40:
        return None, None, "git_head_unresolved"

    commit_obj = _read_git_object(git_dir, git_hash)
    if commit_obj is None or commit_obj[0] != "commit":
        return git_hash, None, "ok_pure_python_git_ref_only"

    tree_sha: str | None = None
    for line in commit_obj[1].decode("utf-8", errors="replace").splitlines():
        if line.startswith("tree "):
            tree_sha = line[5:].strip()
            break
    if tree_sha is None:
        return git_hash, None, "ok_pure_python_git_ref_only"

    tree_blobs = _collect_tree_blobs(git_dir, tree_sha)
    dirty = False
    for rel, blob_sha in tree_blobs.items():
        fp = project_root / rel
        if not fp.is_file():
            dirty = True
            break
        data = fp.read_bytes()
        cur_sha = hashlib.sha1(f"blob {len(data)}\x00".encode("utf-8") + data).hexdigest()
        if cur_sha != blob_sha:
            dirty = True
            break

    if not dirty:
        for p in project_root.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(project_root).as_posix()
            if (
                rel.startswith(".git/")
                or rel.startswith(".lake/")
                or "/.lake/" in rel
                or "__pycache__/" in rel
                or rel.endswith(".DS_Store")
                or rel.endswith(".pyc")
            ):
                continue
            if rel not in tree_blobs:
                dirty = True
                break

    return git_hash, dirty, "ok_pure_python_git_reader"


def _to_json_compatible(obj: Any) -> Any:
    """Recursively convert NumPy/Path objects into JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): _to_json_compatible(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_compatible(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.complexfloating, complex)):
        return {"real": float(np.real(obj)), "imag": float(np.imag(obj))}
    return obj


def get_code_provenance(project_root: Path) -> dict[str, Any]:
    """Return git commit hash if available plus deterministic SHA-256 of source files."""
    project_root = Path(project_root).resolve()
    git_hash: str | None = None
    git_dirty: bool | None = None
    git_status = "ok"

    try:
        proc = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            git_hash = proc.stdout.strip()
            dirty_proc = subprocess.run(
                ["git", "-C", str(project_root), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if dirty_proc.returncode == 0:
                git_dirty = bool(dirty_proc.stdout.strip())
        else:
            git_hash, git_dirty, git_status = _read_git_provenance_pure_python(project_root)
    except (OSError, subprocess.SubprocessError):
        git_hash, git_dirty, git_status = _read_git_provenance_pure_python(project_root)

    tracked_files: list[Path] = []
    src_dir = project_root / "src"
    if src_dir.is_dir():
        tracked_files.extend(sorted(src_dir.glob("*.py")))
    bench_dir = project_root / "benchmarks"
    if bench_dir.is_dir():
        tracked_files.extend(sorted(bench_dir.glob("*.py")))
    exp_dir = project_root / "experiments"
    if exp_dir.is_dir():
        tracked_files.extend(sorted(exp_dir.glob("*.py")))

    combined = hashlib.sha256()
    file_hashes: dict[str, str] = {}
    for file_path in tracked_files:
        rel = str(file_path.relative_to(project_root))
        data = file_path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        file_hashes[rel] = digest
        combined.update(rel.encode("utf-8"))
        combined.update(b"\x00")
        combined.update(data)
        combined.update(b"\x00")

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_hash": git_hash,
        "git_dirty": git_dirty,
        "git_status": git_status,
        "source_sha256": combined.hexdigest(),
        "file_sha256": file_hashes,
    }


def save_run_artifacts(
    runs_dir: Path,
    run_name: str,
    payload: dict[str, Any],
    arrays: dict[str, np.ndarray] | None = None,
) -> tuple[Path, Path | None]:
    """Validate Rule 5 metadata and save JSON (+ optional NPZ) under runs/."""
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    required_keys = {"parameters", "elapsed_sec", "residual_inf", "provenance"}
    missing = sorted(k for k in required_keys if k not in payload)
    if missing:
        raise ValueError(f"Run payload missing required provenance keys: {missing}")
    if "jacobian_cond" not in payload and "operator_cond" not in payload:
        raise ValueError("Run payload must include 'jacobian_cond' or 'operator_cond'.")

    json_path = runs_dir / f"{run_name}.json"
    npz_path: Path | None = None

    payload_copy = dict(payload)
    if arrays is not None:
        npz_path = runs_dir / f"{run_name}.npz"
        np.savez_compressed(npz_path, **arrays)
        payload_copy["arrays_npz"] = npz_path.name

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(_to_json_compatible(payload_copy), fh, indent=2, sort_keys=False)

    return json_path, npz_path
