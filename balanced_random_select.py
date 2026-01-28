"""diversecalib.balanced_random_select

Baseline: class-balanced random calibration list selection on a candidate pool.

Input:
- pool manifest CSV (needs rel_path column; class column optional)

Output:
- text file with exactly K lines, each a rel_path (no duplicates)
- optional run_config.json with params + environment + basic stats

Selection algorithm (simple, reproducible):
- Shuffle classes.
- Shuffle samples within each class.
- Round-robin pick 1 per class until reaching K (or classes are exhausted).

Usage:
  python -m diversecalib.balanced_random_select --manifest ... --K ... --seed ... --out ...
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import os
import pathlib
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import pandas as pd
except Exception as e:  # pragma: no cover
    raise RuntimeError("pandas is required for diversecalib.balanced_random_select") from e


LOGGER = logging.getLogger("diversecalib.balanced_random_select")


def _utc_now_iso() -> str:
    return _dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _ensure_parent_dir(path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _maybe_set_deterministic_threads(enable: bool) -> None:
    if not enable:
        return
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


def _try_get_git_info(cwd: Optional[str] = None) -> Dict[str, Any]:
    def _run(cmd: List[str]) -> Optional[str]:
        try:
            out = subprocess.check_output(cmd, cwd=cwd, stderr=subprocess.DEVNULL)
            return out.decode("utf-8").strip()
        except Exception:
            return None

    git_root = _run(["git", "rev-parse", "--show-toplevel"])
    if not git_root:
        return {}
    head = _run(["git", "rev-parse", "HEAD"])
    is_dirty = _run(["git", "status", "--porcelain"])
    return {"root": git_root, "head": head, "is_dirty": bool(is_dirty)}


def _sha1_of_lines(lines: Sequence[str]) -> str:
    import hashlib

    h = hashlib.sha1()
    for s in lines:
        h.update(s.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def read_manifest(manifest_path: pathlib.Path, rel_path_col: str, label_col: Optional[str]) -> Tuple[pd.DataFrame, str]:
    df = pd.read_csv(manifest_path)
    if rel_path_col not in df.columns:
        raise ValueError(
            f"Manifest missing required column '{rel_path_col}'. Available columns: {list(df.columns)}"
        )
    if label_col is None:
        for cand in ["class_index", "label", "class", "y", "target"]:
            if cand in df.columns:
                label_col = cand
                break
    if label_col is None:
        label_col = "__none__"
        df[label_col] = -1
        LOGGER.warning("No label column found; falling back to plain random selection.")
    df = df.copy()
    df[rel_path_col] = df[rel_path_col].astype(str)
    return df, label_col


def _select_class_balanced_indices(
    labels: np.ndarray,
    rel_paths: Sequence[str],
    K: int,
    seed: int,
    allow_repeat_paths: bool,
) -> List[int]:
    if K <= 0:
        raise ValueError(f"K must be >=1. Got K={K}")
    N = int(labels.shape[0])
    if K > N:
        raise ValueError(f"K={K} cannot exceed N={N}")

    if not allow_repeat_paths:
        unique_paths = int(pd.Series(rel_paths).nunique(dropna=False))
        if unique_paths < K:
            raise ValueError(f"Not enough unique rel_path values: unique={unique_paths}, K={K}.")

    rng = np.random.default_rng(int(seed))

    # Group indices by class.
    class_to_indices: Dict[Any, List[int]] = {}
    for i, y in enumerate(labels.tolist()):
        class_to_indices.setdefault(y, []).append(i)

    # Shuffle per-class order.
    for idxs in class_to_indices.values():
        rng.shuffle(idxs)

    # Shuffle class traversal order.
    classes = list(class_to_indices.keys())
    rng.shuffle(classes)

    ptr: Dict[Any, int] = {c: 0 for c in classes}
    selected: List[int] = []
    seen: set[str] = set()

    while len(selected) < K:
        any_picked = False
        for c in classes:
            i = ptr[c]
            idxs = class_to_indices[c]
            if i >= len(idxs):
                continue
            pick = int(idxs[i])
            ptr[c] = i + 1

            if not allow_repeat_paths:
                rp = str(rel_paths[pick])
                if rp in seen:
                    continue
                seen.add(rp)

            selected.append(pick)
            any_picked = True
            if len(selected) >= K:
                break
        if not any_picked:
            break

    if len(selected) != K:
        raise RuntimeError(f"Failed to pick K samples: expected {K}, got {len(selected)}.")
    return selected


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m diversecalib.balanced_random_select",
        description="Baseline: class-balanced random calibration list selection on pool manifest.",
    )
    p.add_argument("--manifest", type=str, required=True, help="Path to pool manifest CSV.")
    p.add_argument("--K", type=int, required=True, help="Number of calibration samples to select.")
    p.add_argument("--seed", type=int, required=True, help="Random seed for reproducibility.")
    p.add_argument("--out", type=str, required=True, help="Output text file (one rel_path per line).")

    p.add_argument("--rel-path-col", type=str, default="rel_path", help="rel_path column in manifest CSV.")
    p.add_argument("--label-col", type=str, default=None, help="Optional label column name.")
    p.add_argument("--allow-repeat-paths", action="store_true", help="Allow selecting duplicate rel_path entries.")

    p.add_argument(
        "--config-out",
        type=str,
        default=None,
        help="Path to write run_config.json (default: alongside --out as run_config.json).",
    )
    p.add_argument("--verbose", action="store_true", help="Verbose logging (DEBUG).")
    p.add_argument(
        "--deterministic-threads",
        action="store_true",
        help="Best-effort to set BLAS thread env vars to 1 for reproducibility.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    args = build_arg_parser().parse_args(argv)

    _maybe_set_deterministic_threads(bool(args.deterministic_threads))
    _configure_logging(bool(args.verbose))

    start_ts = _utc_now_iso()
    t_start = time.time()

    manifest_path = pathlib.Path(args.manifest)
    out_path = pathlib.Path(args.out)
    config_out = pathlib.Path(args.config_out) if args.config_out else (out_path.parent / "run_config.json")

    K = int(args.K)
    seed = int(args.seed)

    LOGGER.info("balanced_random_select starting")
    LOGGER.info("manifest=%s", str(manifest_path))
    LOGGER.info("out=%s", str(out_path))
    LOGGER.info("K=%d seed=%d", K, seed)

    df, label_col = read_manifest(manifest_path, rel_path_col=args.rel_path_col, label_col=args.label_col)
    rel_paths = df[args.rel_path_col].astype(str).to_list()
    labels = df[label_col].to_numpy()

    selected_idx = _select_class_balanced_indices(
        labels=labels,
        rel_paths=rel_paths,
        K=K,
        seed=seed,
        allow_repeat_paths=bool(args.allow_repeat_paths),
    )
    selected_rel_paths = [rel_paths[i] for i in selected_idx]

    _ensure_parent_dir(out_path)
    _ensure_parent_dir(config_out)
    out_path.write_text("\n".join(selected_rel_paths) + "\n", encoding="utf-8")

    end_ts = _utc_now_iso()
    dur = float(time.time() - t_start)

    all_classes = int(pd.Series(labels).nunique(dropna=False))
    sel_classes = int(pd.Series(labels[np.asarray(selected_idx, dtype=np.int64)]).nunique(dropna=False))

    run_cfg: Dict[str, Any] = {
        "start_time_utc": start_ts,
        "end_time_utc": end_ts,
        "duration_sec": dur,
        "git": _try_get_git_info(),
        "env": {
            "python": sys.version.replace("\n", " "),
            "platform": platform.platform(),
            "numpy": getattr(np, "__version__", None),
            "pandas": getattr(pd, "__version__", None),
        },
        "paths": {
            "manifest": str(manifest_path),
            "out": str(out_path),
            "run_config": str(config_out),
        },
        "data": {
            "N_manifest": int(len(df)),
            "K": int(K),
            "rel_path_col": str(args.rel_path_col),
            "label_col": None if label_col == "__none__" else str(label_col),
            "unique_rel_paths": int(pd.Series(rel_paths).nunique(dropna=False)),
        },
        "params": {
            "manifest": str(manifest_path),
            "K": int(K),
            "seed": int(seed),
            "out": str(out_path),
            "rel_path_col": str(args.rel_path_col),
            "label_col": args.label_col,
            "allow_repeat_paths": bool(args.allow_repeat_paths),
            "config_out": str(config_out),
            "verbose": bool(args.verbose),
            "deterministic_threads": bool(args.deterministic_threads),
        },
        "selection": {
            "selected_indices": [int(i) for i in selected_idx],
            "selected_rel_paths_sha1": _sha1_of_lines(selected_rel_paths),
            "class_coverage": {"selected_classes": sel_classes, "total_classes": all_classes},
        },
    }

    config_out.write_text(json.dumps(run_cfg, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    LOGGER.info("Wrote list: %s (K=%d)", str(out_path), K)
    LOGGER.info("Wrote run_config: %s", str(config_out))


if __name__ == "__main__":
    main()

