"""diversecalib.kmeans_select

Implements D12: KMeans-based calibration list selection on a candidate pool.

Input:
- pool manifest CSV (needs rel_path column; class column optional)
- pool embeddings .npy (shape [N, D], mmap-friendly)

Output:
- text file with exactly K lines, each a rel_path (no duplicates)
- optional run_config.json with params + environment + basic stats

Design constraints:
- Never build/store an NxN distance matrix.
- Operate only on the provided pool (no full ImageNet scan here).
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
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import pandas as pd
except Exception as e:  # pragma: no cover
    raise RuntimeError("pandas is required for diversecalib.kmeans_select") from e

try:
    from sklearn.cluster import MiniBatchKMeans
except Exception as e:  # pragma: no cover
    raise RuntimeError("scikit-learn is required for diversecalib.kmeans_select") from e


LOGGER = logging.getLogger("diversecalib.kmeans_select")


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
    df = df.copy()
    df[rel_path_col] = df[rel_path_col].astype(str)
    return df, label_col


def load_embeddings(emb_path: pathlib.Path, mmap: bool = True) -> np.ndarray:
    if not emb_path.exists():
        raise FileNotFoundError(f"Embedding file not found: {emb_path}")
    X = np.load(str(emb_path), mmap_mode="r" if mmap else None)
    if not isinstance(X, np.ndarray):
        raise ValueError(f"np.load did not return an ndarray for {emb_path}")
    if X.ndim != 2:
        raise ValueError(f"Embeddings must be 2D (N,D). Got shape {getattr(X, 'shape', None)} from {emb_path}")
    return X


def _load_indices_file(path: pathlib.Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(str(path), allow_pickle=False)
    if suffix == ".npz":
        z = np.load(str(path), allow_pickle=False)
        for k in ["kept_indices", "kept_idx", "indices", "idx"]:
            if k in z:
                return z[k]
        if len(z.files) == 0:
            raise ValueError(f"Empty npz: {path}")
        return z[z.files[0]]
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for k in ["kept_indices", "kept_idx", "indices", "idx"]:
                if k in data:
                    data = data[k]
                    break
        return np.asarray(data)
    if suffix in [".txt", ".csv"]:
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) == 1 and "," in lines[0]:
            parts = [p.strip() for p in lines[0].split(",") if p.strip()]
            return np.asarray([int(p) for p in parts], dtype=np.int64)
        return np.asarray([int(ln.split(",")[0]) for ln in lines], dtype=np.int64)
    raise ValueError(f"Unsupported kept_indices format: {path} (supported: .npy/.npz/.json/.txt/.csv)")


@dataclass
class AlignmentInfo:
    mode: str
    manifest_rows: int
    embedding_rows: int
    aligned_rows: int
    kept_indices_path: Optional[str] = None
    note: Optional[str] = None


def align_manifest_and_embeddings(
    df: pd.DataFrame,
    X: np.ndarray,
    kept_indices_path: Optional[pathlib.Path],
) -> Tuple[pd.DataFrame, np.ndarray, AlignmentInfo]:
    n_m = int(len(df))
    n_e = int(X.shape[0])
    if n_m == n_e:
        return df.reset_index(drop=True), X, AlignmentInfo(
            mode="length_match",
            manifest_rows=n_m,
            embedding_rows=n_e,
            aligned_rows=n_e,
        )

    if kept_indices_path is None:
        raise ValueError(
            f"Manifest/embedding length mismatch: manifest={n_m} emb={n_e}. "
            "Provide --kept-indices to align, or regenerate embeddings with the same manifest order."
        )

    kept_indices_path = kept_indices_path.resolve()
    idx = _load_indices_file(kept_indices_path)

    # Boolean mask
    if idx.dtype == np.bool_:
        if idx.shape[0] == n_m:
            df2 = df.loc[idx].reset_index(drop=True)
            if df2.shape[0] != n_e:
                raise ValueError("Boolean kept_indices mask selected rows != embedding rows.")
            return df2, X, AlignmentInfo(
                mode="kept_indices_mask_manifest",
                manifest_rows=n_m,
                embedding_rows=n_e,
                aligned_rows=n_e,
                kept_indices_path=str(kept_indices_path),
            )
        if idx.shape[0] == n_e:
            X2 = X[idx]
            if X2.shape[0] != n_m:
                raise ValueError("Boolean kept_indices mask selected rows != manifest rows.")
            return df.reset_index(drop=True), X2, AlignmentInfo(
                mode="kept_indices_mask_embedding",
                manifest_rows=n_m,
                embedding_rows=n_e,
                aligned_rows=n_m,
                kept_indices_path=str(kept_indices_path),
            )
        raise ValueError("Boolean kept_indices must match either manifest length or embedding length.")

    idx_i = np.asarray(idx, dtype=np.int64).reshape(-1)

    # If len(idx)==N_emb: treat as manifest row indices for each embedding row.
    if idx_i.shape[0] == n_e:
        if idx_i.min(initial=0) < 0 or idx_i.max(initial=-1) >= n_m:
            raise ValueError("kept_indices contains out-of-range indices for manifest.")
        df2 = df.iloc[idx_i].reset_index(drop=True)
        return df2, X, AlignmentInfo(
            mode="kept_indices_subset_manifest",
            manifest_rows=n_m,
            embedding_rows=n_e,
            aligned_rows=n_e,
            kept_indices_path=str(kept_indices_path),
        )

    # If len(idx)==N_manifest: treat as embedding row indices for each manifest row.
    if idx_i.shape[0] == n_m:
        if idx_i.min(initial=0) < 0 or idx_i.max(initial=-1) >= n_e:
            raise ValueError("kept_indices contains out-of-range indices for embeddings.")
        X2 = X[idx_i]
        return df.reset_index(drop=True), X2, AlignmentInfo(
            mode="kept_indices_subset_embedding",
            manifest_rows=n_m,
            embedding_rows=n_e,
            aligned_rows=n_m,
            kept_indices_path=str(kept_indices_path),
        )

    raise ValueError(
        f"Unsupported kept_indices length: {idx_i.shape[0]}. Expected {n_e} (emb rows) or {n_m} (manifest rows)."
    )


def _l2_normalize_rows(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return X / norms


def _pick_cluster_medoids(
    X: np.ndarray,
    centers: np.ndarray,
    labels: np.ndarray,
    seed: int,
) -> List[int]:
    """Pick one representative (closest-to-center) sample per cluster.

    Returns a list of indices into X of length K (number of centers).
    """
    K = int(centers.shape[0])
    rng = np.random.default_rng(int(seed))
    selected: List[int] = []
    selected_set: set[int] = set()

    X_f32 = np.asarray(X, dtype=np.float32)
    centers_f32 = np.asarray(centers, dtype=np.float32)

    for k in range(K):
        idxs = np.nonzero(labels == k)[0]
        if idxs.size == 0:
            # Empty cluster: pick globally closest point to this center, excluding already selected.
            pool = np.array([i for i in range(X_f32.shape[0]) if i not in selected_set], dtype=np.int64)
            if pool.size == 0:
                break
            dif = X_f32[pool] - centers_f32[k]
            dist2 = np.einsum("ij,ij->i", dif, dif)
            pick = int(pool[int(np.argmin(dist2))])
        else:
            dif = X_f32[idxs] - centers_f32[k]
            dist2 = np.einsum("ij,ij->i", dif, dif)
            min_dist = float(np.min(dist2))
            ties = idxs[np.nonzero(dist2 == min_dist)[0]]
            # Tie-break deterministically with RNG (seeded)
            pick = int(rng.choice(ties))

        if pick in selected_set:
            # Fallback: choose the first not-selected from this cluster (or global)
            if idxs.size:
                for cand in idxs.tolist():
                    if cand not in selected_set:
                        pick = int(cand)
                        break
            if pick in selected_set:
                pool = [i for i in range(X_f32.shape[0]) if i not in selected_set]
                pick = int(pool[0])

        selected.append(pick)
        selected_set.add(pick)

    if len(selected) != K:
        raise RuntimeError(f"Failed to pick K medoids: expected {K}, got {len(selected)}.")
    return selected


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m diversecalib.kmeans_select",
        description="D12: KMeans (MiniBatchKMeans) calibration list selection on pool embeddings.",
    )
    p.add_argument("--manifest", type=str, required=True, help="Path to pool manifest CSV.")
    p.add_argument("--emb", type=str, required=True, help="Path to pool embeddings .npy (shape [N,D]).")
    p.add_argument("--K", type=int, required=True, help="Number of calibration samples to select.")
    p.add_argument("--seed", type=int, required=True, help="Random seed for reproducibility.")
    p.add_argument("--out", type=str, required=True, help="Output text file (one rel_path per line).")

    p.add_argument("--rel-path-col", type=str, default="rel_path", help="rel_path column in manifest CSV.")
    p.add_argument("--label-col", type=str, default=None, help="Optional label column name (for stats only).")
    p.add_argument(
        "--kept-indices",
        type=str,
        default=None,
        help="Optional kept_indices mapping for manifest<->embedding alignment (.npy/.npz/.json/.txt).",
    )

    p.add_argument("--normalize", type=str, default="none", choices=["none", "l2"], help="Optional l2 normalization.")
    p.add_argument("--no-mmap", action="store_true", help="Disable mmap when loading embeddings.")

    p.add_argument("--kmeans-batch-size", type=int, default=1024, help="MiniBatchKMeans batch_size (default 1024).")
    p.add_argument("--kmeans-max-iter", type=int, default=200, help="MiniBatchKMeans max_iter (default 200).")
    p.add_argument("--kmeans-n-init", type=int, default=10, help="MiniBatchKMeans n_init (default 10).")
    p.add_argument("--kmeans-reassign-ratio", type=float, default=0.01, help="MiniBatchKMeans reassignment ratio.")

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

    t_start = time.time()
    start_ts = _utc_now_iso()

    manifest_path = pathlib.Path(args.manifest)
    emb_path = pathlib.Path(args.emb)
    out_path = pathlib.Path(args.out)
    config_out = pathlib.Path(args.config_out) if args.config_out else (out_path.parent / "run_config.json")
    kept_indices_path = pathlib.Path(args.kept_indices) if args.kept_indices else None

    K = int(args.K)
    seed = int(args.seed)

    LOGGER.info("kmeans_select starting")
    LOGGER.info("manifest=%s", str(manifest_path))
    LOGGER.info("emb=%s", str(emb_path))
    LOGGER.info("out=%s", str(out_path))
    LOGGER.info("K=%d seed=%d", K, seed)

    df, label_col = read_manifest(manifest_path, rel_path_col=args.rel_path_col, label_col=args.label_col)
    X_mmap = load_embeddings(emb_path, mmap=(not args.no_mmap))
    LOGGER.info("Loaded manifest rows=%d, embeddings shape=%s dtype=%s", len(df), tuple(X_mmap.shape), str(X_mmap.dtype))

    df_aligned, X_aligned, align_info = align_manifest_and_embeddings(df, X_mmap, kept_indices_path=kept_indices_path)
    LOGGER.info(
        "Alignment: mode=%s, manifest_rows=%d, embedding_rows=%d, aligned_rows=%d",
        align_info.mode,
        align_info.manifest_rows,
        align_info.embedding_rows,
        align_info.aligned_rows,
    )

    if K <= 0:
        raise ValueError(f"K must be >=1. Got K={K}")
    if K > int(X_aligned.shape[0]):
        raise ValueError(f"K={K} cannot exceed N={int(X_aligned.shape[0])}")

    # Filter NaN/Inf rows (rare but possible if embedding extraction recorded failures).
    X_f32 = np.asarray(X_aligned, dtype=np.float32)
    finite_mask = np.isfinite(X_f32).all(axis=1)
    if not bool(np.all(finite_mask)):
        bad = int((~finite_mask).sum())
        LOGGER.warning("Found %d non-finite embedding rows; dropping them for kmeans selection.", bad)
        X_f32 = X_f32[finite_mask]
        df_aligned = df_aligned.loc[finite_mask].reset_index(drop=True)

    if int(X_f32.shape[0]) < K:
        raise ValueError(f"After filtering, N={int(X_f32.shape[0])} < K={K}.")

    if args.normalize == "l2":
        X_f32 = _l2_normalize_rows(X_f32)
        LOGGER.info("Applied l2 normalization to embeddings.")

    _ensure_parent_dir(out_path)
    _ensure_parent_dir(config_out)

    t0 = time.time()
    kmeans = MiniBatchKMeans(
        n_clusters=K,
        random_state=seed,
        batch_size=int(args.kmeans_batch_size),
        max_iter=int(args.kmeans_max_iter),
        n_init=int(args.kmeans_n_init),
        reassignment_ratio=float(args.kmeans_reassign_ratio),
        init="k-means++",
    )
    kmeans.fit(X_f32)
    t1 = time.time()

    labels = kmeans.predict(X_f32)
    centers = np.asarray(kmeans.cluster_centers_, dtype=np.float32)
    selected_idx = _pick_cluster_medoids(X_f32, centers=centers, labels=labels, seed=seed)
    t2 = time.time()

    rel_paths = df_aligned[args.rel_path_col].astype(str).tolist()
    selected_rel_paths = [rel_paths[i] for i in selected_idx]

    # Uniqueness guard
    if len(set(selected_rel_paths)) != K:
        raise RuntimeError("kmeans selection produced duplicate rel_path entries; aborting.")

    out_path.write_text("\n".join(selected_rel_paths) + "\n", encoding="utf-8")

    end_ts = _utc_now_iso()
    run_cfg: Dict[str, Any] = {
        "start_time_utc": start_ts,
        "end_time_utc": end_ts,
        "duration_sec": float(time.time() - t_start),
        "git": _try_get_git_info(cwd=str(pathlib.Path.cwd())),
        "env": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": getattr(sys.modules.get("sklearn"), "__version__", ""),
        },
        "paths": {
            "manifest": str(manifest_path),
            "emb": str(emb_path),
            "out": str(out_path),
            "run_config": str(config_out),
        },
        "data": {
            "N_manifest": int(len(df)),
            "N_emb": int(X_mmap.shape[0]),
            "N_aligned": int(len(df_aligned)),
            "D": int(X_f32.shape[1]),
            "K": int(K),
            "rel_path_col": str(args.rel_path_col),
            "label_col": str(label_col),
        },
        "alignment": asdict(align_info),
        "params": vars(args),
        "kmeans": {
            "inertia_": float(getattr(kmeans, "inertia_", float("nan"))),
            "n_iter_": int(getattr(kmeans, "n_iter_", -1)),
            "cluster_counts": {str(i): int(np.sum(labels == i)) for i in range(K)},
            "timing_sec": {"fit": float(t1 - t0), "select_medoid": float(t2 - t1)},
        },
        "selection": {
            "selected_indices": [int(i) for i in selected_idx],
            "selected_rel_paths_sha1": _sha1_of_lines(selected_rel_paths),
        },
    }
    config_out.write_text(json.dumps(run_cfg, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    LOGGER.info("Selection done: wrote %d paths to %s", K, str(out_path))
    LOGGER.info("Wrote run_config: %s", str(config_out))


if __name__ == "__main__":  # pragma: no cover
    main()

