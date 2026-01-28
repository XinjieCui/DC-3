"""diversecalib.density_select

Baseline: density-only calibration list selection on a candidate pool.

Idea:
- Estimate local density via kNN mean distance (same density definition as DC³):
    density_i = 1 / (mean_kNN_dist_i + eps)
- Select K samples by density rank:
    - densest: top-K density
    - outlier: bottom-K density

Input:
- pool manifest CSV (needs rel_path column; class column optional)
- pool embeddings .npy (shape [N, D], mmap-friendly)

Output:
- text file with exactly K lines, each a rel_path (no duplicates)
- optional run_config.json with params + environment + basic stats

Usage:
  python -m diversecalib.density_select --manifest ... --emb ... --K ... --seed ... --rank densest --out ...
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
    raise RuntimeError("pandas is required for diversecalib.density_select") from e

try:
    from sklearn.neighbors import NearestNeighbors
except Exception as e:  # pragma: no cover
    raise RuntimeError("scikit-learn is required for diversecalib.density_select") from e


LOGGER = logging.getLogger("diversecalib.density_select")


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


def _stats_dict(x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x)
    x_f = x[np.isfinite(x)]
    if x_f.size == 0:
        return {"min": float("nan"), "median": float("nan"), "p90": float("nan"), "max": float("nan")}
    return {
        "min": float(np.min(x_f)),
        "median": float(np.median(x_f)),
        "p90": float(np.quantile(x_f, 0.90)),
        "max": float(np.max(x_f)),
    }


def _compute_knn_indices_random_projection(
    X: np.ndarray,
    k: int,
    rp_dim: int,
    seed: int,
    leaf_size: int,
    n_jobs: int,
) -> np.ndarray:
    """Approximate kNN via random projection to low dimension + tree search.

    Returns neighbor indices of shape (N, k+1) (includes self if supported by sklearn).
    """
    N, D = X.shape
    rp_dim = int(min(rp_dim, D))
    if rp_dim <= 0:
        raise ValueError(f"rp_dim must be >=1. Got rp_dim={rp_dim}")

    rng = np.random.default_rng(int(seed))
    R = rng.standard_normal(size=(D, rp_dim), dtype=np.float32) / np.sqrt(float(rp_dim))

    X_f32 = X.astype(np.float32, copy=False)
    X_proj = (X_f32 @ R).astype(np.float32, copy=False)

    nn = NearestNeighbors(
        n_neighbors=min(k + 1, N),
        algorithm="ball_tree",
        leaf_size=int(leaf_size),
        metric="euclidean",
        n_jobs=int(n_jobs),
    )
    nn.fit(X_proj)
    _, idx = nn.kneighbors(X_proj, return_distance=True)
    return idx


def _compute_mean_neighbor_distance_from_indices(
    X: np.ndarray,
    neighbor_idx: np.ndarray,
    k: int,
    chunk_size: int = 256,
) -> np.ndarray:
    """Compute mean L2 distance to the k nearest neighbors (excluding self) from candidate neighbor indices."""
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D. Got {X.shape}")
    N, D = X.shape
    if neighbor_idx.shape[0] != N:
        raise ValueError(f"neighbor_idx first dim must equal N={N}. Got {neighbor_idx.shape}")
    M = int(neighbor_idx.shape[1])
    if M < k + 1:
        raise ValueError(f"neighbor_idx must have at least k+1 columns. Got M={M}, k={k}")

    X_f32 = X.astype(np.float32, copy=False)
    norms = np.einsum("ij,ij->i", X_f32, X_f32).astype(np.float32, copy=False)

    out = np.empty((N,), dtype=np.float32)
    for start in range(0, N, int(chunk_size)):
        end = min(N, start + int(chunk_size))
        B = end - start
        q_idx = np.arange(start, end, dtype=np.int64)

        idx = neighbor_idx[start:end].astype(np.int64, copy=False)  # (B, M)
        neigh = X_f32[idx.reshape(-1)].reshape(B, M, D)
        Xq = X_f32[start:end]
        dots = np.einsum("bd,bmd->bm", Xq, neigh, optimize=True)

        dist2 = norms[start:end, None] + norms[idx] - 2.0 * dots
        dist2 = np.maximum(dist2, 0.0)
        dist2[idx == q_idx[:, None]] = np.inf

        dist2_sorted = np.sort(dist2, axis=1)
        topk = dist2_sorted[:, :k]

        topk = np.where(np.isfinite(topk), topk, np.nan)
        with np.errstate(all="ignore"):
            mean_d = np.nanmean(np.sqrt(topk), axis=1)
        mean_d = np.where(np.isfinite(mean_d), mean_d, np.inf)
        out[start:end] = mean_d.astype(np.float32, copy=False)

    return out


@dataclass
class DensityConfig:
    method: str
    k: int
    rp_dim: int
    rp_seed: int
    nn_leaf_size: int
    n_jobs: int
    eps: float


def estimate_density(X: np.ndarray, cfg: DensityConfig) -> Tuple[np.ndarray, Dict[str, Any]]:
    N, D = X.shape
    k = int(cfg.k)
    if k <= 0:
        raise ValueError(f"density k must be >=1. Got k={k}")
    if k >= N:
        raise ValueError(f"density k must be < N. Got k={k}, N={N}")

    t0 = time.time()
    method = str(cfg.method).lower()

    if method in ["auto", "rp", "random_projection"]:
        neighbor_idx = _compute_knn_indices_random_projection(
            X=X,
            k=k,
            rp_dim=int(cfg.rp_dim),
            seed=int(cfg.rp_seed),
            leaf_size=int(cfg.nn_leaf_size),
            n_jobs=int(cfg.n_jobs),
        )
    elif method in ["sklearn", "brute"]:
        nn = NearestNeighbors(
            n_neighbors=min(k + 1, N),
            algorithm="auto",
            metric="euclidean",
            n_jobs=int(cfg.n_jobs),
        )
        X_f32 = X.astype(np.float32, copy=False)
        nn.fit(X_f32)
        _, neighbor_idx = nn.kneighbors(X_f32, return_distance=True)
    else:
        raise ValueError(f"Unsupported density method: {cfg.method}")

    t1 = time.time()
    mean_d = _compute_mean_neighbor_distance_from_indices(X=X, neighbor_idx=neighbor_idx, k=k, chunk_size=256)
    eps = float(cfg.eps)
    density = (1.0 / (mean_d + eps)).astype(np.float32, copy=False)
    t2 = time.time()

    aux = {
        "timing_sec": {"knn_index": float(t1 - t0), "knn_dist": float(t2 - t1), "total": float(t2 - t0)},
        "density_stats": _stats_dict(density),
        "method": str(cfg.method),
        "k": k,
        "rp_dim": int(min(int(cfg.rp_dim), D)),
        "rp_seed": int(cfg.rp_seed),
    }
    return density, aux


def select_by_density(
    density: np.ndarray,
    rel_paths: Sequence[str],
    K: int,
    rank: str,
    allow_repeat_paths: bool,
) -> List[int]:
    N = int(density.shape[0])
    if K <= 0:
        raise ValueError(f"K must be >=1. Got K={K}")
    if K > N:
        raise ValueError(f"K={K} cannot exceed N={N}")

    density = np.asarray(density, dtype=np.float32)
    finite = np.isfinite(density)
    if not bool(np.all(finite)):
        # Put non-finite at the end for both directions.
        density = density.copy()
        density[~finite] = -np.inf if rank in ["densest", "top"] else np.inf

    idx = np.arange(N, dtype=np.int64)
    r = str(rank).lower()
    if r in ["densest", "top", "high", "max"]:
        order = np.lexsort((idx, -density))
    elif r in ["outlier", "bottom", "low", "min"]:
        order = np.lexsort((idx, density))
    else:
        raise ValueError(f"Unsupported --rank: {rank} (use densest|outlier)")

    if allow_repeat_paths:
        return [int(i) for i in order[:K].tolist()]

    selected: List[int] = []
    seen: set[str] = set()
    for i in order.tolist():
        rp = str(rel_paths[int(i)])
        if rp in seen:
            continue
        selected.append(int(i))
        seen.add(rp)
        if len(selected) >= K:
            break
    if len(selected) != K:
        raise RuntimeError(
            f"Not enough unique rel_path values to select K without duplicates: unique={len(seen)}, K={K}."
        )
    return selected


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m diversecalib.density_select",
        description="Baseline: density-only (densest/outlier) calibration list selection on pool embeddings.",
    )
    p.add_argument("--manifest", type=str, required=True, help="Path to pool manifest CSV.")
    p.add_argument("--emb", type=str, required=True, help="Path to pool embeddings .npy (shape [N,D]).")
    p.add_argument("--K", type=int, required=True, help="Number of calibration samples to select.")
    p.add_argument("--seed", type=int, required=True, help="Random seed (used for rp projection seed by default).")
    p.add_argument("--rank", type=str, default="densest", choices=["densest", "outlier"], help="Density rank mode.")
    p.add_argument("--out", type=str, required=True, help="Output text file (one rel_path per line).")

    p.add_argument("--rel-path-col", type=str, default="rel_path", help="rel_path column in manifest CSV.")
    p.add_argument("--label-col", type=str, default=None, help="Optional label column name (for stats only).")
    p.add_argument(
        "--kept-indices",
        type=str,
        default=None,
        help="Optional kept_indices mapping for manifest<->embedding alignment (.npy/.npz/.json/.txt).",
    )
    p.add_argument("--allow-repeat-paths", action="store_true", help="Allow selecting duplicate rel_path entries.")

    p.add_argument("--normalize", type=str, default="none", choices=["none", "l2"], help="Optional l2 normalization.")
    p.add_argument("--no-mmap", action="store_true", help="Disable mmap when loading embeddings.")

    # Density
    p.add_argument(
        "--density-method",
        type=str,
        default="rp",
        choices=["auto", "rp", "random_projection", "sklearn", "brute"],
        help="Density estimator method. Default rp (random projection + tree).",
    )
    p.add_argument("--density-k", type=int, default=32, help="k for local density estimation (kNN). Default 32.")
    p.add_argument("--rp-dim", type=int, default=32, help="Random projection dimension for rp density method.")
    p.add_argument(
        "--rp-seed",
        type=int,
        default=None,
        help="Random seed for random projection. Default: seed + 1337.",
    )
    p.add_argument("--nn-leaf-size", type=int, default=40, help="NearestNeighbors leaf_size for rp.")
    p.add_argument("--n-jobs", type=int, default=-1, help="NearestNeighbors n_jobs.")
    p.add_argument("--density-eps", type=float, default=1e-12, help="Small epsilon for density stability.")

    # Output + logging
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
    emb_path = pathlib.Path(args.emb)
    out_path = pathlib.Path(args.out)
    config_out = pathlib.Path(args.config_out) if args.config_out else (out_path.parent / "run_config.json")
    kept_indices_path = pathlib.Path(args.kept_indices) if args.kept_indices else None

    K = int(args.K)
    seed = int(args.seed)

    LOGGER.info("density_select starting")
    LOGGER.info("manifest=%s", str(manifest_path))
    LOGGER.info("emb=%s", str(emb_path))
    LOGGER.info("out=%s", str(out_path))
    LOGGER.info("K=%d seed=%d rank=%s", K, seed, str(args.rank))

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
        LOGGER.warning("Found %d non-finite embedding rows; dropping them for density ranking.", bad)
        X_f32 = X_f32[finite_mask]
        df_aligned = df_aligned.loc[finite_mask].reset_index(drop=True)

    if int(X_f32.shape[0]) < K:
        raise ValueError(f"After filtering, N={int(X_f32.shape[0])} < K={K}.")

    if args.normalize == "l2":
        X_f32 = _l2_normalize_rows(X_f32)
        LOGGER.info("Applied l2 normalization to embeddings.")

    density_cfg = DensityConfig(
        method=str(args.density_method),
        k=int(args.density_k),
        rp_dim=int(args.rp_dim),
        rp_seed=int(args.rp_seed) if args.rp_seed is not None else int(seed + 1337),
        nn_leaf_size=int(args.nn_leaf_size),
        n_jobs=int(args.n_jobs),
        eps=float(args.density_eps),
    )
    LOGGER.info(
        "Density cfg: method=%s k=%d rp_dim=%d rp_seed=%d leaf=%d n_jobs=%d eps=%g",
        density_cfg.method,
        density_cfg.k,
        min(density_cfg.rp_dim, int(X_f32.shape[1])),
        density_cfg.rp_seed,
        density_cfg.nn_leaf_size,
        density_cfg.n_jobs,
        density_cfg.eps,
    )

    density, density_aux = estimate_density(X_f32, cfg=density_cfg)

    rel_paths = df_aligned[args.rel_path_col].astype(str).to_list()
    selected_idx = select_by_density(
        density=density,
        rel_paths=rel_paths,
        K=K,
        rank=str(args.rank),
        allow_repeat_paths=bool(args.allow_repeat_paths),
    )
    selected_rel_paths = [rel_paths[i] for i in selected_idx]

    _ensure_parent_dir(out_path)
    _ensure_parent_dir(config_out)
    out_path.write_text("\n".join(selected_rel_paths) + "\n", encoding="utf-8")

    end_ts = _utc_now_iso()
    dur = float(time.time() - t_start)

    labels = df_aligned[label_col].to_numpy() if label_col in df_aligned.columns else None
    class_cov: Optional[Dict[str, Any]] = None
    if labels is not None and labels.size:
        all_classes = int(pd.Series(labels).nunique(dropna=False))
        sel_classes = int(pd.Series(labels[np.asarray(selected_idx, dtype=np.int64)]).nunique(dropna=False))
        class_cov = {"selected_classes": sel_classes, "total_classes": all_classes}

    try:
        import sklearn as _sk

        sklearn_ver = getattr(_sk, "__version__", None)
    except Exception:
        sklearn_ver = None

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
            **({"sklearn": sklearn_ver} if sklearn_ver else {}),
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
            "N_aligned": int(X_f32.shape[0]),
            "D": int(X_f32.shape[1]),
            "K": int(K),
            "rel_path_col": str(args.rel_path_col),
            "label_col": None if label_col == "__none__" else str(label_col),
            "unique_rel_paths": int(pd.Series(rel_paths).nunique(dropna=False)),
        },
        "alignment": asdict(align_info),
        "params": {
            "manifest": str(manifest_path),
            "emb": str(emb_path),
            "K": int(K),
            "seed": int(seed),
            "rank": str(args.rank),
            "out": str(out_path),
            "rel_path_col": str(args.rel_path_col),
            "label_col": args.label_col,
            "kept_indices": str(kept_indices_path) if kept_indices_path else None,
            "normalize": str(args.normalize),
            "no_mmap": bool(args.no_mmap),
            "density_method": str(args.density_method),
            "density_k": int(args.density_k),
            "rp_dim": int(args.rp_dim),
            "rp_seed": int(density_cfg.rp_seed),
            "nn_leaf_size": int(args.nn_leaf_size),
            "n_jobs": int(args.n_jobs),
            "density_eps": float(args.density_eps),
            "allow_repeat_paths": bool(args.allow_repeat_paths),
            "config_out": str(config_out),
            "verbose": bool(args.verbose),
            "deterministic_threads": bool(args.deterministic_threads),
        },
        "density": density_aux,
        "selection": {
            "selected_indices": [int(i) for i in selected_idx],
            "selected_rel_paths_sha1": _sha1_of_lines(selected_rel_paths),
            **({"class_coverage": class_cov} if class_cov else {}),
        },
    }

    config_out.write_text(json.dumps(run_cfg, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    LOGGER.info("Wrote list: %s (K=%d)", str(out_path), K)
    LOGGER.info("Wrote run_config: %s", str(config_out))


if __name__ == "__main__":
    main()

