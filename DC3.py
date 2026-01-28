"""diversecalib.select_calib

Density-Constrained Coreset Calibration (DC³) sample selection.

Goal:
- Input: manifest CSV for a candidate pool (at least rel_path + class_index/label)
        and embeddings stored in a .npy array (shape [N, D], mmap-friendly).
- Output: a calibration list text file (one rel_path per line), length exactly K,
          no duplicates, reproducible given identical inputs + seed.

Core idea (Robust Density-Aware Coreset / DC³):
- Estimate local density via (approximate) kNN distances.
- Map density to per-point weights.
- Run a weighted farthest-first (k-center style) greedy selection to maximize
  coverage *on high-density manifold regions*, avoiding low-density outliers.
- Apply light trimming and weight clipping for robustness.

Constraints:
- Never build/store an NxN distance matrix.
- Engineering: clear logs, run_config.json with params + timestamp (+ git hash if available).

Usage:
  python -m diversecalib.select_calib --manifest ... --emb ... --K ... --seed ... --out ...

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
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


try:
    import pandas as pd
except Exception as e:  # pragma: no cover
    raise RuntimeError("pandas is required for diversecalib.select_calib") from e


# sklearn is used for approximate kNN (random projection + tree). This is the
# default density estimator, because it is fast on CPU and doesn't need GPU.
try:
    from sklearn.neighbors import NearestNeighbors
except Exception as e:  # pragma: no cover
    raise RuntimeError("scikit-learn is required for diversecalib.select_calib") from e


LOGGER = logging.getLogger("diversecalib.select_calib")


# -----------------------------
# Utilities
# -----------------------------


def _utc_now_iso() -> str:
    return _dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _ensure_parent_dir(path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _safe_float(x: Any) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None


def _quantile_safe(x: np.ndarray, q: float) -> float:
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(np.quantile(x, q))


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


def _sha1_of_lines(lines: Sequence[str]) -> str:
    import hashlib

    h = hashlib.sha1()
    for s in lines:
        h.update(s.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _try_get_git_info(cwd: Optional[str] = None) -> Dict[str, Any]:
    """Best-effort git metadata.

    Returns empty dict if not in a git repo.
    """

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
    return {
        "root": git_root,
        "head": head,
        "is_dirty": bool(is_dirty),
    }


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _maybe_set_deterministic_threads(enable: bool) -> None:
    """Best-effort to reduce run-to-run nondeterminism from threaded BLAS.

    Note: This is not a guarantee across platforms/libraries.
    """
    if not enable:
        return
    # These need to be set before some libraries initialize their threadpools.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


# -----------------------------
# Manifest & embedding loading
# -----------------------------


_LABEL_COL_CANDIDATES = [
    "class_index",
    "label",
    "class",
    "y",
    "target",
]

_INDEX_COL_CANDIDATES = [
    "emb_index",
    "embedding_index",
    "index_in_emb",
    "kept_index",
    "kept_indices",
    "row_index",
    "idx",
]


def read_manifest(manifest_path: pathlib.Path, rel_path_col: str, label_col: Optional[str]) -> Tuple[pd.DataFrame, str]:
    df = pd.read_csv(manifest_path)
    if rel_path_col not in df.columns:
        raise ValueError(
            f"Manifest missing required column '{rel_path_col}'. "
            f"Available columns: {list(df.columns)}"
        )

    if label_col is None:
        for c in _LABEL_COL_CANDIDATES:
            if c in df.columns:
                label_col = c
                break

    if label_col is None:
        # Not strictly required for selection, but we want class coverage stats.
        label_col = "__none__"
        df[label_col] = -1
        LOGGER.warning(
            "No label column found. Looked for %s. Proceeding with a dummy label column.",
            _LABEL_COL_CANDIDATES,
        )

    # Basic hygiene
    df = df.copy()
    df[rel_path_col] = df[rel_path_col].astype(str)
    if df[rel_path_col].isna().any():
        raise ValueError("Manifest contains NaN rel_path values; please clean the CSV.")

    return df, label_col


def load_embeddings(emb_path: pathlib.Path, mmap: bool = True) -> np.ndarray:
    if not emb_path.exists():
        raise FileNotFoundError(f"Embedding file not found: {emb_path}")
    X = np.load(str(emb_path), mmap_mode="r" if mmap else None)
    if not isinstance(X, np.ndarray):
        raise ValueError(f"np.load did not return an ndarray for {emb_path}")
    if X.ndim != 2:
        raise ValueError(f"Embeddings must be 2D (N,D). Got shape {X.shape} from {emb_path}")
    return X


def _load_indices_file(path: pathlib.Path) -> np.ndarray:
    """Load kept indices / alignment indices from various formats."""
    if not path.exists():
        raise FileNotFoundError(str(path))

    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(str(path), allow_pickle=False)
        return arr
    if suffix == ".npz":
        z = np.load(str(path), allow_pickle=False)
        # Prefer common keys
        for k in ["kept_indices", "kept_idx", "indices", "idx"]:
            if k in z:
                return z[k]
        # Otherwise take the first array
        if len(z.files) == 0:
            raise ValueError(f"Empty npz: {path}")
        return z[z.files[0]]
    if suffix in [".json"]:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for k in ["kept_indices", "kept_idx", "indices", "idx"]:
                if k in data:
                    data = data[k]
                    break
            else:
                raise ValueError(
                    f"JSON file {path} does not contain any of the expected keys "
                    f"['kept_indices','kept_idx','indices','idx']. Present keys: {list(data.keys())}"
                )
        return np.asarray(data)
    if suffix in [".txt", ".csv"]:
        # One integer per line or a single column.
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        # Allow CSV with commas
        if len(lines) == 1 and "," in lines[0]:
            parts = [p.strip() for p in lines[0].split(",") if p.strip()]
            return np.asarray([int(p) for p in parts], dtype=np.int64)
        return np.asarray([int(ln.split(",")[0]) for ln in lines], dtype=np.int64)

    raise ValueError(
        f"Unsupported kept_indices format: {path} (supported: .npy/.npz/.json/.txt/.csv)"
    )


def _auto_find_kept_indices(emb_path: pathlib.Path) -> Optional[pathlib.Path]:
    """Best-effort: locate a kept_indices/meta file near the embedding file."""
    cand_names = [
        "kept_indices.npy",
        "kept_idx.npy",
        "indices.npy",
        "kept_indices.json",
        "kept_idx.json",
        "indices.json",
        "kept_indices.txt",
        "kept_idx.txt",
        "indices.txt",
        "meta.json",
        f"{emb_path.stem}.meta.json",
        f"{emb_path.name}.meta.json",
    ]

    for name in cand_names:
        p = emb_path.parent / name
        if p.exists():
            return p

    # Also try alongside the embedding path itself: <emb>.meta.json
    p2 = emb_path.with_suffix(emb_path.suffix + ".meta.json")
    if p2.exists():
        return p2

    return None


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
    rel_path_col: str,
    kept_indices_path: Optional[pathlib.Path] = None,
    emb_path_hint: Optional[pathlib.Path] = None,
) -> Tuple[pd.DataFrame, np.ndarray, AlignmentInfo]:
    """Align manifest rows with embedding rows.

    Supported alignment strategies:
    1) If lengths match: no-op.
    2) If --kept_indices provided (or auto-found):
       - If len(indices) == N_emb: treat as indices into manifest, aligned manifest = df.iloc[indices].
       - If len(indices) == N_manifest: treat as indices into embedding, aligned embedding = X[indices].
       - If boolean mask: subset accordingly.
    3) If manifest contains an explicit embedding index column: reorder/align.

    Raises with actionable guidance if alignment cannot be resolved.
    """

    n_m = int(len(df))
    n_e = int(X.shape[0])

    if n_m == n_e:
        return df.reset_index(drop=True), X, AlignmentInfo(
            mode="length_match",
            manifest_rows=n_m,
            embedding_rows=n_e,
            aligned_rows=n_e,
        )

    # Strategy 3: manifest contains an index mapping column.
    for col in _INDEX_COL_CANDIDATES:
        if col not in df.columns:
            continue
        vals = df[col].to_numpy()
        # Try coerce to int
        try:
            vals_i = vals.astype(np.int64)
        except Exception:
            continue
        if np.any(pd.isna(vals)):
            continue
        # Case A: manifest has N_emb rows and column is a permutation of [0..N_emb-1]
        if n_m == n_e:
            # already handled
            pass
        # Case B: manifest has N_m rows, embedding has N_e rows. If column maps manifest->embedding.
        if vals_i.min(initial=0) >= 0 and vals_i.max(initial=-1) < n_e:
            # If all manifest rows map uniquely to an embedding row, we can align embedding to manifest.
            if len(np.unique(vals_i)) == len(vals_i):
                X2 = X[vals_i]
                df2 = df.reset_index(drop=True)
                return df2, X2, AlignmentInfo(
                    mode=f"manifest_column_maps_to_embedding:{col}",
                    manifest_rows=n_m,
                    embedding_rows=n_e,
                    aligned_rows=n_m,
                    kept_indices_path=None,
                    note=f"Used manifest column '{col}' as embedding row indices.",
                )

        # Case C: If column contains indices into manifest in embedding order (rare).
        # We cannot infer embedding order from manifest alone unless manifest length == embedding length.

    # Strategy 2: kept_indices file
    if kept_indices_path is None:
        if isinstance(X, np.memmap):
            auto_p = _auto_find_kept_indices(pathlib.Path(str(X.filename)))
        elif emb_path_hint is not None:
            auto_p = _auto_find_kept_indices(emb_path_hint)
        else:
            auto_p = None

        if auto_p is not None:
            kept_indices_path = auto_p

    if kept_indices_path is not None:
        arr = _load_indices_file(kept_indices_path)
        arr = np.asarray(arr)

        # Handle boolean mask
        if arr.dtype == bool:
            if arr.ndim != 1:
                raise ValueError(f"Boolean kept_indices must be 1D. Got shape {arr.shape} from {kept_indices_path}")
            if arr.size == n_m and n_m != n_e:
                df2 = df.loc[arr].reset_index(drop=True)
                if len(df2) != n_e:
                    # Still mismatched: maybe mask applies to embedding.
                    if arr.size == n_e:
                        X2 = X[arr]
                        return df.reset_index(drop=True), X2, AlignmentInfo(
                            mode="kept_indices_mask_on_embedding",
                            manifest_rows=n_m,
                            embedding_rows=n_e,
                            aligned_rows=int(X2.shape[0]),
                            kept_indices_path=str(kept_indices_path),
                        )
                    raise ValueError(
                        "kept_indices boolean mask applied to manifest does not match embedding rows. "
                        f"After masking manifest: {len(df2)} rows, embedding: {n_e} rows."
                    )
                return df2, X, AlignmentInfo(
                    mode="kept_indices_mask_on_manifest",
                    manifest_rows=n_m,
                    embedding_rows=n_e,
                    aligned_rows=int(len(df2)),
                    kept_indices_path=str(kept_indices_path),
                )
            if arr.size == n_e and n_m != n_e:
                X2 = X[arr]
                return df.reset_index(drop=True), X2, AlignmentInfo(
                    mode="kept_indices_mask_on_embedding",
                    manifest_rows=n_m,
                    embedding_rows=n_e,
                    aligned_rows=int(X2.shape[0]),
                    kept_indices_path=str(kept_indices_path),
                )
            raise ValueError(
                f"kept_indices mask length {arr.size} does not match manifest rows ({n_m}) "
                f"or embedding rows ({n_e})."
            )

        # Handle integer indices
        if arr.ndim == 2 and arr.shape[1] == 2:
            # Assume pairs (manifest_idx, emb_idx)
            m_idx = arr[:, 0].astype(np.int64)
            e_idx = arr[:, 1].astype(np.int64)
            if len(m_idx) != len(e_idx):
                raise ValueError(f"Invalid 2-col kept_indices (length mismatch) from {kept_indices_path}")
            # If pairs cover embedding rows in order, align accordingly.
            order = np.argsort(e_idx)
            m_idx = m_idx[order]
            e_idx = e_idx[order]
            if np.any(e_idx < 0) or np.any(e_idx >= n_e) or np.any(m_idx < 0) or np.any(m_idx >= n_m):
                raise ValueError(f"2-col kept_indices has out-of-range indices: {kept_indices_path}")
            if len(np.unique(e_idx)) != len(e_idx):
                raise ValueError(f"2-col kept_indices must map each embedding row uniquely: {kept_indices_path}")
            # Subset/reorder embedding to match the mapping order
            X2 = X[e_idx]
            df2 = df.iloc[m_idx].reset_index(drop=True)
            if len(df2) != len(X2):
                raise ValueError("2-col kept_indices produced inconsistent alignment lengths")
            return df2, X2, AlignmentInfo(
                mode="kept_indices_pairs_manifest_emb",
                manifest_rows=n_m,
                embedding_rows=n_e,
                aligned_rows=int(len(df2)),
                kept_indices_path=str(kept_indices_path),
            )

        if arr.ndim != 1:
            raise ValueError(f"kept_indices must be 1D int array or 2D pairs. Got shape {arr.shape}")

        arr_i = arr.astype(np.int64)

        # Case 2a: indices length equals embedding rows => subset manifest in embedding order
        if arr_i.size == n_e:
            if np.any(arr_i < 0) or np.any(arr_i >= n_m):
                raise ValueError(
                    f"kept_indices contains out-of-range manifest indices. Manifest rows={n_m}, "
                    f"min={arr_i.min()}, max={arr_i.max()}"
                )
            df2 = df.iloc[arr_i].reset_index(drop=True)
            return df2, X, AlignmentInfo(
                mode="kept_indices_subset_manifest",
                manifest_rows=n_m,
                embedding_rows=n_e,
                aligned_rows=int(len(df2)),
                kept_indices_path=str(kept_indices_path),
            )

        # Case 2b: indices length equals manifest rows => subset embedding in manifest order
        if arr_i.size == n_m:
            if np.any(arr_i < 0) or np.any(arr_i >= n_e):
                raise ValueError(
                    f"kept_indices contains out-of-range embedding indices. Embedding rows={n_e}, "
                    f"min={arr_i.min()}, max={arr_i.max()}"
                )
            X2 = X[arr_i]
            return df.reset_index(drop=True), X2, AlignmentInfo(
                mode="kept_indices_subset_embedding",
                manifest_rows=n_m,
                embedding_rows=n_e,
                aligned_rows=int(X2.shape[0]),
                kept_indices_path=str(kept_indices_path),
            )

        raise ValueError(
            "Cannot align manifest and embedding with kept_indices: "
            f"manifest rows={n_m}, embedding rows={n_e}, kept_indices length={arr_i.size}.\n"
            "Expected kept_indices length to match either embedding rows (indices into manifest) "
            "or manifest rows (indices into embedding)."
        )

    # If we got here, we failed to align.
    msg = (
        "Manifest rows and embedding rows do not match and alignment could not be inferred.\n"
        f"- manifest: {n_m} rows ({rel_path_col} present)\n"
        f"- embeddings: {n_e} rows\n\n"
        "How to fix:\n"
        "1) If embeddings were computed on a filtered subset, provide the mapping using --kept_indices.\n"
        "   - If kept_indices is an int array of length N_emb giving the *manifest row index* for each embedding row, "
        "this tool will do: df_aligned = df.iloc[kept_indices].\n"
        "   - If kept_indices is an int array of length N_manifest giving the *embedding row index* for each manifest row, "
        "this tool will do: X_aligned = X[kept_indices].\n"
        "2) Alternatively, regenerate embeddings using the same manifest order.\n"
        "3) Or generate an aligned manifest manually, e.g.:\n"
        "   python -c \"import pandas as pd, numpy as np; "
        "df=pd.read_csv('manifest.csv'); idx=np.load('kept_indices.npy'); "
        "df.iloc[idx].to_csv('manifest_aligned.csv', index=False)\"\n"
    )
    raise ValueError(msg)


# -----------------------------
# Density estimation & weights
# -----------------------------


@dataclass
class DensityConfig:
    method: str
    k: int
    rp_dim: int
    rp_seed: int
    nn_leaf_size: int
    n_jobs: int
    eps: float


@dataclass
class WeightConfig:
    weight_fn: str
    # Density-to-weight strength.
    #
    # - beta is the starting value (beta_start).
    # - beta_end is the final value after annealing.
    # - beta_schedule controls how beta transitions from beta -> beta_end.
    #
    # Setting beta_schedule=constant (or beta_end==beta) reproduces the original
    # fixed-beta behavior.
    beta: float
    beta_end: float
    beta_schedule: str
    beta_anneal_steps: int
    w_min: float
    w_max: float
    trim_q: float
    trim_mode: str
    trim_downweight: float
    class_balance_alpha: float
    class_balance_mode: str


def _l2_normalize_rows(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return X / norms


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

    rng = np.random.default_rng(seed)
    # Gaussian random projection; scale by 1/sqrt(rp_dim) to approximately preserve distances.
    R = rng.standard_normal(size=(D, rp_dim), dtype=np.float32) / np.sqrt(float(rp_dim))

    X_f32 = X.astype(np.float32, copy=False)
    X_proj = (X_f32 @ R).astype(np.float32, copy=False)

    # Use sklearn NN on the projected space. With rp_dim ~ 16-64, tree-based methods
    # are typically efficient.
    nn = NearestNeighbors(
        n_neighbors=min(k + 1, N),
        # Prefer a tree method here to avoid implicit NxN distance materialization.
        # With rp_dim (typically 16-64), ball_tree is usually efficient and memory-safe.
        algorithm="ball_tree",
        leaf_size=leaf_size,
        metric="euclidean",
        n_jobs=n_jobs,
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
    """Compute mean L2 distance to the k nearest neighbors (excluding self) from candidate neighbor indices.

    neighbor_idx: (N, M) indices (M >= k+1 recommended).

    Complexity: O(N * k * D) with vectorization in chunks.
    """
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D. Got {X.shape}")
    N, D = X.shape
    if neighbor_idx.shape[0] != N:
        raise ValueError(f"neighbor_idx first dim must equal N={N}. Got {neighbor_idx.shape}")
    M = neighbor_idx.shape[1]
    if M < k + 1:
        raise ValueError(f"neighbor_idx must have at least k+1 columns. Got M={M}, k={k}")

    X_f32 = X.astype(np.float32, copy=False)
    norms = np.einsum("ij,ij->i", X_f32, X_f32).astype(np.float32, copy=False)

    out = np.empty((N,), dtype=np.float32)

    for start in range(0, N, chunk_size):
        end = min(N, start + chunk_size)
        B = end - start
        q_idx = np.arange(start, end, dtype=np.int64)

        idx = neighbor_idx[start:end].astype(np.int64, copy=False)  # (B, M)
        # Gather neighbor vectors
        neigh = X_f32[idx.reshape(-1)]  # (B*M, D)
        neigh = neigh.reshape(B, M, D)

        Xq = X_f32[start:end]  # (B, D)
        # Dot products per query-neighbor pair
        dots = np.einsum("bd,bmd->bm", Xq, neigh, optimize=True)

        dist2 = norms[start:end, None] + norms[idx] - 2.0 * dots
        # Numerical guard
        dist2 = np.maximum(dist2, 0.0)

        # Exclude self matches (if present)
        dist2[idx == q_idx[:, None]] = np.inf

        # Sort and take k smallest distances
        dist2_sorted = np.sort(dist2, axis=1)
        topk = dist2_sorted[:, :k]

        # Convert to distances
        topk = np.where(np.isfinite(topk), topk, np.nan)
        with np.errstate(all="ignore"):
            mean_d = np.nanmean(np.sqrt(topk), axis=1)
        mean_d = np.where(np.isfinite(mean_d), mean_d, np.inf)

        out[start:end] = mean_d.astype(np.float32, copy=False)

    return out


def estimate_density_and_weights(
    X: np.ndarray,
    labels: Optional[np.ndarray],
    density_cfg: DensityConfig,
    weight_cfg: WeightConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Estimate density (higher is denser), map to weights, and compute trim mask.

    Returns:
      density: (N,) float32
      weights: (N,) float32
      candidate_mask: (N,) bool
      aux: dict with stats
    """

    N, D = X.shape
    k = int(density_cfg.k)
    if k <= 0:
        raise ValueError(f"density k must be >=1. Got k={k}")
    if k >= N:
        raise ValueError(f"density k must be < N. Got k={k}, N={N}")

    t0 = time.time()

    method = density_cfg.method.lower()
    if method in ["auto", "rp", "random_projection"]:
        neighbor_idx = _compute_knn_indices_random_projection(
            X=X,
            k=k,
            rp_dim=density_cfg.rp_dim,
            seed=density_cfg.rp_seed,
            leaf_size=density_cfg.nn_leaf_size,
            n_jobs=density_cfg.n_jobs,
        )
    elif method in ["sklearn", "brute"]:
        # Exact-ish kNN using sklearn on original space.
        # WARNING: This can be slow for high D / large N.
        nn = NearestNeighbors(
            n_neighbors=min(k + 1, N),
            algorithm="auto",
            metric="euclidean",
            n_jobs=density_cfg.n_jobs,
        )
        nn.fit(X.astype(np.float32, copy=False))
        _, neighbor_idx = nn.kneighbors(X.astype(np.float32, copy=False), return_distance=True)
    else:
        raise ValueError(f"Unsupported density method: {density_cfg.method}")

    t1 = time.time()

    mean_d = _compute_mean_neighbor_distance_from_indices(
        X=X,
        neighbor_idx=neighbor_idx,
        k=k,
        chunk_size=256,
    )

    # Density: inverse local scale
    eps = float(density_cfg.eps)
    density = (1.0 / (mean_d + eps)).astype(np.float32)

    # Map to weights
    dens_med = float(np.median(density[np.isfinite(density)]))
    if not np.isfinite(dens_med) or dens_med <= 0:
        raise ValueError("Invalid density median; embeddings may contain NaN/Inf or be degenerate.")

    weight_fn = weight_cfg.weight_fn.lower()
    w_min = float(weight_cfg.w_min)
    w_max = float(weight_cfg.w_max)

    # Precompute class-balance multiplier (independent of beta)
    class_mul: Optional[np.ndarray] = None
    if labels is not None and weight_cfg.class_balance_alpha and weight_cfg.class_balance_alpha != 0.0:
        alpha = float(weight_cfg.class_balance_alpha)
        mode = weight_cfg.class_balance_mode.lower()
        # labels may be object; convert to stringable keys
        s = pd.Series(labels)
        freq = s.value_counts(dropna=False)
        # Map each label to its frequency
        f = s.map(freq).to_numpy(dtype=np.float32, copy=False)
        if mode in ["invsqrt", "inv_sqrt", "inverse_sqrt"]:
            factor = 1.0 / np.sqrt(np.maximum(f, 1.0))
        elif mode in ["inv", "inverse"]:
            factor = 1.0 / np.maximum(f, 1.0)
        else:
            raise ValueError(f"Unsupported class_balance_mode: {weight_cfg.class_balance_mode}")
        class_mul = (factor ** alpha).astype(np.float32, copy=False)

    # Helper: map density -> weights for a given beta (before trimming)
    if weight_fn in ["power", "pow"]:
        base = (density / dens_med).astype(np.float32, copy=False)

        def _map(beta_val: float) -> np.ndarray:
            w0 = (base ** float(beta_val)).astype(np.float32, copy=False)
            w0 = np.clip(w0, w_min, w_max)
            if class_mul is not None:
                w0 = np.clip(w0 * class_mul, w_min, w_max)
            return w0

    elif weight_fn in ["sigmoid", "logistic"]:
        # Logistic in log-density ratio
        z = (np.log(density + eps) - np.log(dens_med + eps)).astype(np.float32, copy=False)

        def _map(beta_val: float) -> np.ndarray:
            with np.errstate(over="ignore", under="ignore"):
                w01 = 1.0 / (1.0 + np.exp(-float(beta_val) * z))
            w0 = (w_min + (w_max - w_min) * w01).astype(np.float32, copy=False)
            w0 = np.clip(w0, w_min, w_max)
            if class_mul is not None:
                w0 = np.clip(w0 * class_mul, w_min, w_max)
            return w0

    else:
        raise ValueError(f"Unsupported weight_fn: {weight_cfg.weight_fn}")

    # Start weights are computed using beta_start (weight_cfg.beta).
    w = _map(float(weight_cfg.beta))

    # Trimming: define candidate set by density quantile threshold.
    trim_mode = weight_cfg.trim_mode.lower()
    trim_q = float(weight_cfg.trim_q)
    if trim_mode not in ["none", "soft", "hard"]:
        raise ValueError(f"Unsupported trim_mode: {weight_cfg.trim_mode}")
    if not (0.0 <= trim_q < 1.0):
        raise ValueError(f"trim_q must be in [0,1). Got {trim_q}")

    if trim_mode == "none" or trim_q <= 0.0:
        candidate_mask = np.ones((N,), dtype=bool)
        trimmed = np.zeros((N,), dtype=bool)
        trim_threshold = float("nan")
    else:
        trim_threshold = float(np.quantile(density, trim_q))
        candidate_mask = density >= trim_threshold
        trimmed = ~candidate_mask

        # If hard trimming would leave <k points (or <K later), we will relax upstream.
        if trim_mode == "soft":
            # Keep all points selectable, but downweight trimmed ones.
            down = float(weight_cfg.trim_downweight)
            if down < 0.0:
                raise ValueError("trim_downweight must be >=0")
            w = w.copy()
            w[trimmed] = w[trimmed] * down
            candidate_mask = np.ones((N,), dtype=bool)

    # Also compute end-weight stats for debug (use beta_end), applying the same
    # class-balance + trimming behavior as w.
    w_end = _map(float(weight_cfg.beta_end))
    if trim_mode == "soft" and trim_q > 0.0:
        down = float(weight_cfg.trim_downweight)
        if down != 1.0:
            w_end = w_end.copy()
            w_end[trimmed] = w_end[trimmed] * down

    t2 = time.time()

    aux = {
        "timing_sec": {
            "knn_index": float(t1 - t0),
            "knn_dist": float(t2 - t1),
            "total": float(t2 - t0),
        },
        "density_stats": _stats_dict(density),
        "weight_stats": _stats_dict(w),
        "weight_stats_end": _stats_dict(w_end),
        "beta": {
            "beta_start": float(weight_cfg.beta),
            "beta_end": float(weight_cfg.beta_end),
            "beta_schedule": str(weight_cfg.beta_schedule),
            "beta_anneal_steps": int(weight_cfg.beta_anneal_steps),
        },
        "trim": {
            "mode": trim_mode,
            "q": trim_q,
            "threshold": float(trim_threshold),
            "trimmed_count": int(np.sum(trimmed)),
        },
        "method": density_cfg.method,
        "k": k,
        "rp_dim": int(min(density_cfg.rp_dim, D)),
        "rp_seed": int(density_cfg.rp_seed),
    }

    return density, w.astype(np.float32, copy=False), candidate_mask, aux


# -----------------------------
# Weighted farthest-first selection
# -----------------------------


@dataclass
class SelectConfig:
    K: int
    seed: int
    init: str
    init_top_p: float
    allow_repeat_paths: bool


def _compute_l2_dist2_to_center(X: np.ndarray, X_norm2: np.ndarray, center_vec: np.ndarray) -> np.ndarray:
    """Compute squared L2 distance from all points in X to center_vec."""
    v = center_vec.astype(np.float32, copy=False)
    v_norm2 = float(np.dot(v, v))
    dots = X @ v  # (N,)
    dist2 = X_norm2 + v_norm2 - 2.0 * dots
    dist2 = np.maximum(dist2, 0.0)
    return dist2.astype(np.float32, copy=False)


def select_weighted_farthest_first(
    X: np.ndarray,
    rel_paths: Sequence[str],
    density: np.ndarray,
    candidate_mask: np.ndarray,
    select_cfg: SelectConfig,
    weight_cfg: WeightConfig,
    labels: Optional[np.ndarray] = None,
) -> Tuple[List[int], Dict[str, Any]]:
    """Weighted farthest-first (k-center style) greedy selection with β-annealing.

    At greedy step t (0-indexed for selections after the init center):
      score_i(t) = w_i(β_t) * d(i, S_t)
    where d(i,S_t) is distance to the nearest selected center.

    β schedule:
      β_t is obtained from (beta, beta_end, beta_schedule, beta_anneal_steps).
      - beta_schedule=constant reproduces fixed-β behavior.
      - linear/cosine anneal from beta -> beta_end.

    Determinism:
      - Initialization may use RNG but is fully seeded.
      - Ties broken by stable argmax (first occurrence).

    Returns:
      selected_indices: list of length K
      aux: dict with beta trace + basic stats (for logging/run_config)
    """

    N, D = X.shape
    K = int(select_cfg.K)
    if K <= 0:
        raise ValueError(f"K must be >=1. Got K={K}")
    if K > N:
        raise ValueError(f"K={K} cannot exceed N={N}")

    unique_paths = len(pd.unique(pd.Series(rel_paths)))
    if not select_cfg.allow_repeat_paths and unique_paths < K:
        raise ValueError(
            f"Not enough unique rel_path values to select K without duplicates: unique={unique_paths}, K={K}."
        )

    rng = np.random.default_rng(int(select_cfg.seed))

    # Ensure float32 contiguous for fast BLAS
    X_f32 = np.asarray(X, dtype=np.float32)
    if not X_f32.flags["C_CONTIGUOUS"]:
        X_f32 = np.ascontiguousarray(X_f32)

    density = np.asarray(density, dtype=np.float32)
    cand = np.asarray(candidate_mask, dtype=bool)

    # ---- Precompute density normalization (for weights) ----
    dens_f = density[np.isfinite(density)]
    dens_med = float(np.median(dens_f)) if dens_f.size else float("nan")
    if not np.isfinite(dens_med) or dens_med <= 0:
        raise ValueError("Invalid density median; density contains NaN/Inf or is degenerate.")

    weight_fn = weight_cfg.weight_fn.lower()
    if weight_fn not in ["power", "pow", "sigmoid", "logistic"]:
        raise ValueError(f"Unsupported weight_fn: {weight_cfg.weight_fn}")

    # For power weights we use density_ratio; for sigmoid we use log-ratio.
    density_ratio: Optional[np.ndarray]
    z_log_ratio: Optional[np.ndarray]
    density_ratio = None
    z_log_ratio = None
    if weight_fn in ["power", "pow"]:
        density_ratio = (density / dens_med).astype(np.float32, copy=False)
    else:
        eps = 1e-12
        z_log_ratio = (np.log(density + eps) - np.log(dens_med + eps)).astype(np.float32, copy=False)

    # ---- Optional class-balance multiplier (independent of β) ----
    class_mul = np.ones((N,), dtype=np.float32)
    if labels is not None and weight_cfg.class_balance_alpha and weight_cfg.class_balance_alpha != 0.0:
        alpha = float(weight_cfg.class_balance_alpha)
        mode = str(weight_cfg.class_balance_mode).lower()
        s = pd.Series(labels)
        freq = s.value_counts(dropna=False)
        f = s.map(freq).to_numpy(dtype=np.float32, copy=False)
        if mode in ["invsqrt", "inv_sqrt", "inverse_sqrt"]:
            base = 1.0 / np.sqrt(np.maximum(f, 1.0))
        elif mode in ["inv", "inverse"]:
            base = 1.0 / np.maximum(f, 1.0)
        else:
            raise ValueError(f"Unsupported class_balance_mode: {weight_cfg.class_balance_mode}")
        class_mul = (base ** alpha).astype(np.float32, copy=False)

    # ---- Trimming mask (used only for trim_mode=soft; hard trimming is via candidate_mask) ----
    trim_mode = str(weight_cfg.trim_mode).lower()
    trim_q = float(weight_cfg.trim_q)
    if trim_mode not in ["none", "soft", "hard"]:
        raise ValueError(f"Unsupported trim_mode: {weight_cfg.trim_mode}")
    if not (0.0 <= trim_q < 1.0):
        raise ValueError(f"trim_q must be in [0,1). Got {trim_q}")

    if trim_mode != "none" and trim_q > 0.0:
        trim_threshold = float(np.quantile(density, trim_q))
        trimmed = density < trim_threshold
    else:
        trim_threshold = float("nan")
        trimmed = np.zeros((N,), dtype=bool)

    # ---- β schedule ----
    beta_start = float(weight_cfg.beta)
    beta_end = float(weight_cfg.beta_end)
    sched = str(weight_cfg.beta_schedule).lower()
    if sched not in ["constant", "const", "fixed", "linear", "cosine"]:
        raise ValueError(f"Unsupported beta_schedule: {weight_cfg.beta_schedule}")
    if beta_start < 0.0 or beta_end < 0.0:
        raise ValueError("beta and beta_end must be >= 0 for density weighting.")

    total_greedy_steps = max(0, K - 1)
    anneal_steps = int(weight_cfg.beta_anneal_steps)
    if anneal_steps <= 0:
        anneal_steps = total_greedy_steps
    anneal_steps = max(1, min(anneal_steps, total_greedy_steps)) if total_greedy_steps > 0 else 1

    def _beta_at_step(step: int) -> float:
        if sched in ["constant", "const", "fixed"]:
            return beta_start
        if step >= anneal_steps:
            return beta_end
        if anneal_steps == 1:
            # With a single greedy step, that step is also the end.
            return beta_end
        p = float(step) / float(anneal_steps - 1)
        if sched == "linear":
            return beta_start + (beta_end - beta_start) * p
        # cosine
        return beta_end + 0.5 * (beta_start - beta_end) * (1.0 + float(np.cos(np.pi * p)))

    beta_trace: List[float] = []

    X_norm2 = np.einsum("ij,ij->i", X_f32, X_f32).astype(np.float32, copy=False)

    # Initialization
    init = select_cfg.init.lower()
    if init in ["densest", "max_density"]:
        # Choose the densest point among candidates
        masked_density = np.where(cand, density, -np.inf)
        first = int(np.argmax(masked_density))
    elif init in ["random", "uniform_random"]:
        cand_idx = np.nonzero(cand)[0]
        first = int(rng.choice(cand_idx))
    elif init in ["random_dense", "dense_random"]:
        cand_idx = np.nonzero(cand)[0]
        if cand_idx.size == 0:
            raise ValueError("candidate_mask is empty; cannot initialize")
        top_p = float(select_cfg.init_top_p)
        if not (0.0 < top_p <= 1.0):
            raise ValueError(f"init_top_p must be in (0,1]. Got {top_p}")
        # Pick among top-p densest candidates
        dens_c = density[cand_idx]
        top_n = max(1, int(np.ceil(top_p * cand_idx.size)))
        # Argpartition to get top_n indices without full sort
        if top_n >= cand_idx.size:
            pool = cand_idx
        else:
            part = np.argpartition(dens_c, -top_n)[-top_n:]
            pool = cand_idx[part]
        first = int(rng.choice(pool))
    else:
        raise ValueError(f"Unsupported init: {select_cfg.init}")

    selected: List[int] = []
    selected_mask = np.zeros((N,), dtype=bool)
    selected_paths: set = set()

    # Helper to add a point (enforce path uniqueness if requested)
    def _try_add(idx: int) -> bool:
        if selected_mask[idx]:
            return False
        if not select_cfg.allow_repeat_paths:
            p = rel_paths[idx]
            if p in selected_paths:
                return False
            selected_paths.add(p)
        selected_mask[idx] = True
        selected.append(idx)
        return True

    if not _try_add(first):
        # Should not happen unless rel_paths duplicates and allow_repeat_paths=False with small unique set.
        raise RuntimeError("Failed to add initial point; check rel_path uniqueness constraints.")

    # Initialize min_dist2 to first center
    min_dist2 = _compute_l2_dist2_to_center(X_f32, X_norm2, X_f32[first])

    # Greedy iterations
    max_resample_attempts = max(10, 2 * K)

    while len(selected) < K:
        # Greedy step index (0 for selecting the 2nd point, 1 for selecting the 3rd, ...).
        step = len(selected) - 1
        beta_t = _beta_at_step(step)
        beta_trace.append(float(beta_t))

        # Compute per-point weights w_i(β_t) for this step.
        w_min = float(weight_cfg.w_min)
        w_max = float(weight_cfg.w_max)
        if weight_fn in ["power", "pow"]:
            assert density_ratio is not None
            w = (density_ratio ** beta_t).astype(np.float32, copy=False)
        else:
            assert z_log_ratio is not None
            # Logistic on log-density ratio.
            with np.errstate(over="ignore", under="ignore"):
                w01 = 1.0 / (1.0 + np.exp(-beta_t * z_log_ratio))
            w = (w_min + (w_max - w_min) * w01).astype(np.float32, copy=False)

        w = np.clip(w, w_min, w_max)

        # Optional class-balance reweighting (and clip).
        if class_mul is not None:
            w = w * class_mul
            w = np.clip(w, w_min, w_max)

        # Soft trimming downweight (no post-clip to keep behavior explicit).
        if trim_mode == "soft" and trim_q > 0.0:
            down = float(weight_cfg.trim_downweight)
            if down < 0.0:
                raise ValueError("trim_downweight must be >=0")
            if down != 1.0:
                w = w.copy()
                w[trimmed] = w[trimmed] * down

        # Score = w * distance
        # Use sqrt(distance^2) for correct scaling.
        dist = np.sqrt(min_dist2, dtype=np.float32)
        score = w * dist

        # Exclude already selected
        score[selected_mask] = -np.inf
        # Exclude non-candidates if candidate mask is restrictive
        score[~cand] = -np.inf

        # Argmax with tie-breaking by first index is deterministic.
        idx = int(np.argmax(score))

        if not np.isfinite(score[idx]):
            # No more selectable candidates.
            raise RuntimeError(
                f"Selection stalled before reaching K={K}. Selected={len(selected)}. "
                "This can happen if candidate_mask is too restrictive or weights are degenerate. "
                "Try trim_mode=soft/none, lower trim_q, or check embeddings for NaN/Inf."
            )

        # Enforce unique rel_path if needed. If duplicate, block and retry.
        attempts = 0
        while not _try_add(idx):
            score[idx] = -np.inf
            idx = int(np.argmax(score))
            attempts += 1
            if attempts > max_resample_attempts or not np.isfinite(score[idx]):
                raise RuntimeError(
                    f"Unable to select {K} unique rel_paths. Selected={len(selected)}. "
                    "Ensure the manifest has at least K unique rel_path values, "
                    "or pass --allow-repeat-paths (not recommended)."
                )

        # Update distances with the new center
        new_dist2 = _compute_l2_dist2_to_center(X_f32, X_norm2, X_f32[idx])
        min_dist2 = np.minimum(min_dist2, new_dist2)

    aux: Dict[str, Any] = {
        "dens_med": float(dens_med),
        "trim_threshold": float(trim_threshold),
        "beta_trace": beta_trace,
        "beta_trace_stats": _stats_dict(np.asarray(beta_trace, dtype=np.float32)) if beta_trace else {},
    }
    return selected, aux


# -----------------------------
# Main CLI
# -----------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m diversecalib.select_calib",
        description="D10: DC³ (Density-Constrained Coreset Calibration) selection of K calibration samples.",
    )

    # Required
    p.add_argument("--manifest", type=str, required=True, help="Path to pool manifest CSV.")
    p.add_argument("--emb", type=str, required=True, help="Path to pool embeddings .npy (shape [N,D]).")
    p.add_argument("--K", type=int, required=True, help="Number of calibration samples to select.")
    p.add_argument("--seed", type=int, required=True, help="Random seed for reproducibility.")
    p.add_argument("--out", type=str, required=True, help="Output text file (one rel_path per line).")

    # Manifest columns
    p.add_argument(
        "--rel-path-col",
        type=str,
        default="rel_path",
        help="Column name for relative path in manifest (default: rel_path).",
    )
    p.add_argument(
        "--label-col",
        type=str,
        default=None,
        help=f"Label/class column name. If omitted, auto-detect among: {_LABEL_COL_CANDIDATES}",
    )

    # Alignment
    p.add_argument(
        "--kept-indices",
        type=str,
        default=None,
        help="Optional kept_indices mapping for manifest<->embedding alignment (.npy/.npz/.json/.txt).",
    )

    # Embedding preprocessing
    p.add_argument(
        "--normalize",
        type=str,
        default="none",
        choices=["none", "l2"],
        help="Optional embedding normalization. Use l2 for cosine-like behavior.",
    )
    p.add_argument(
        "--no-mmap",
        action="store_true",
        help="Disable mmap when loading embeddings (may use more RAM but sometimes faster).",
    )

    # Density
    p.add_argument(
        "--density-method",
        type=str,
        default="rp",
        choices=["auto", "rp", "random_projection", "sklearn", "brute"],
        help="Density estimator method. Default rp (random projection + tree).",
    )
    p.add_argument(
        "--density-k",
        type=int,
        default=32,
        help="k for local density estimation (kNN). Default 32.",
    )
    p.add_argument(
        "--rp-dim",
        type=int,
        default=32,
        help="Random projection dimension for rp density method. Default 32.",
    )
    p.add_argument(
        "--rp-seed",
        type=int,
        default=None,
        help="Random seed for random projection. Default: seed + 1337.",
    )
    p.add_argument(
        "--nn-leaf-size",
        type=int,
        default=40,
        help="Leaf size for sklearn NearestNeighbors tree methods. Default 40.",
    )
    p.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Parallelism for sklearn neighbors. Default -1 (all cores).",
    )
    p.add_argument(
        "--density-eps",
        type=float,
        default=1e-12,
        help="Small epsilon for density stability.",
    )

    # Weights + trimming
    p.add_argument(
        "--weight-fn",
        type=str,
        default="power",
        choices=["power", "sigmoid"],
        help="Map density to weights. Default power.",
    )
    p.add_argument(
        "--beta",
        type=float,
        default=1.0,
        help=(
            "Beta start value (beta_start) for density->weight mapping. "
            "For power: w=(rho/median)^beta. For sigmoid: slope. "
            "Use --beta-schedule/--beta-end to enable beta annealing."
        ),
    )
    p.add_argument(
        "--beta-end",
        type=float,
        default=0.0,
        help=(
            "Final beta value (beta_end) after annealing. "
            "Default 0.0 to gradually remove density bias (towards k-center)."
        ),
    )
    p.add_argument(
        "--beta-schedule",
        type=str,
        default="linear",
        choices=["constant", "linear", "cosine"],
        help=(
            "Beta schedule across greedy iterations. "
            "constant: fixed beta (original behavior). "
            "linear/cosine: anneal from --beta to --beta-end."
        ),
    )
    p.add_argument(
        "--beta-anneal-steps",
        type=int,
        default=0,
        help=(
            "Number of greedy selection steps (excluding init) over which to anneal beta. "
            "0 means anneal over all K-1 steps. If <K-1, beta stays at --beta-end afterwards."
        ),
    )
    p.add_argument(
        "--w-min",
        type=float,
        default=0.05,
        help="Minimum weight clip.",
    )
    p.add_argument(
        "--w-max",
        type=float,
        default=20.0,
        help="Maximum weight clip.",
    )
    p.add_argument(
        "--trim-q",
        type=float,
        default=0.05,
        help="Quantile of lowest density treated as outliers for trimming. Default 0.05.",
    )
    p.add_argument(
        "--trim-mode",
        type=str,
        default="soft",
        choices=["none", "soft", "hard"],
        help="Trimming mode. soft: downweight outliers; hard: restrict candidates; none: disable.",
    )
    p.add_argument(
        "--trim-downweight",
        type=float,
        default=0.2,
        help="Downweight factor for trimmed points when trim-mode=soft.",
    )

    # Optional class balancing
    p.add_argument(
        "--class-balance-alpha",
        type=float,
        default=0.0,
        help="Optional class-frequency reweighting strength (0 disables).",
    )
    p.add_argument(
        "--class-balance-mode",
        type=str,
        default="invsqrt",
        choices=["invsqrt", "inv"],
        help="How to compute class-balance factor. Default invsqrt.",
    )

    # Selection
    p.add_argument(
        "--init",
        type=str,
        default="random_dense",
        choices=["densest", "random", "random_dense"],
        help="Initialization strategy for greedy selection.",
    )
    p.add_argument(
        "--init-top-p",
        type=float,
        default=0.02,
        help="For init=random_dense: sample first point from top-p densest candidates. Default 0.02.",
    )
    p.add_argument(
        "--allow-repeat-paths",
        action="store_true",
        help="Allow selecting duplicate rel_path entries (NOT recommended; default enforces uniqueness).",
    )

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

    LOGGER.info("DC³ select_calib starting")
    LOGGER.info("manifest=%s", str(manifest_path))
    LOGGER.info("emb=%s", str(emb_path))
    LOGGER.info("out=%s", str(out_path))
    LOGGER.info("K=%d seed=%d", int(args.K), int(args.seed))

    # Load
    df, label_col = read_manifest(manifest_path, rel_path_col=args.rel_path_col, label_col=args.label_col)
    X_mmap = load_embeddings(emb_path, mmap=(not args.no_mmap))

    LOGGER.info(
        "Loaded manifest rows=%d, embeddings shape=%s dtype=%s mmap=%s",
        len(df),
        tuple(X_mmap.shape),
        str(X_mmap.dtype),
        isinstance(X_mmap, np.memmap),
    )

    # Alignment
    kept_indices_path = pathlib.Path(args.kept_indices) if args.kept_indices else None
    try:
        df_aligned, X_aligned, align_info = align_manifest_and_embeddings(
            df=df,
            X=X_mmap,
            rel_path_col=args.rel_path_col,
            kept_indices_path=kept_indices_path,
            emb_path_hint=emb_path,
        )
    except Exception as e:
        LOGGER.error("Alignment failed: %s", str(e))
        raise

    N = int(len(df_aligned))
    D = int(X_aligned.shape[1])
    K = int(args.K)

    LOGGER.info(
        "Alignment: mode=%s, manifest_rows=%d, embedding_rows=%d, aligned_rows=%d",
        align_info.mode,
        align_info.manifest_rows,
        align_info.embedding_rows,
        align_info.aligned_rows,
    )

    if K > N:
        raise ValueError(f"K={K} cannot exceed aligned N={N}")

    rel_paths = df_aligned[args.rel_path_col].astype(str).tolist()
    labels = df_aligned[label_col].to_numpy() if label_col != "__none__" else None

    # Cast to float32 in-memory array for stable + fast compute.
    # With N<=10k and typical D<=2048, this is safe on CPU.
    X = np.asarray(X_aligned, dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError(
            "Embeddings contain NaN/Inf. Please regenerate embeddings or filter invalid rows, "
            "and provide alignment indices if needed."
        )
    if args.normalize.lower() == "l2":
        LOGGER.info("Applying L2 normalization to embeddings")
        X = _l2_normalize_rows(X)

    # Density + weights
    rp_seed = int(args.rp_seed) if args.rp_seed is not None else (int(args.seed) + 1337)
    density_cfg = DensityConfig(
        method=str(args.density_method),
        k=int(args.density_k),
        rp_dim=int(args.rp_dim),
        rp_seed=rp_seed,
        nn_leaf_size=int(args.nn_leaf_size),
        n_jobs=int(args.n_jobs),
        eps=float(args.density_eps),
    )

    weight_cfg = WeightConfig(
        weight_fn=str(args.weight_fn),
        beta=float(args.beta),
        beta_end=float(args.beta_end),
        beta_schedule=str(args.beta_schedule),
        beta_anneal_steps=int(args.beta_anneal_steps),
        w_min=float(args.w_min),
        w_max=float(args.w_max),
        trim_q=float(args.trim_q),
        trim_mode=str(args.trim_mode),
        trim_downweight=float(args.trim_downweight),
        class_balance_alpha=float(args.class_balance_alpha),
        class_balance_mode=str(args.class_balance_mode),
    )

    LOGGER.info(
        "Density cfg: method=%s k=%d rp_dim=%d rp_seed=%d leaf_size=%d n_jobs=%d",
        density_cfg.method,
        density_cfg.k,
        min(density_cfg.rp_dim, D),
        density_cfg.rp_seed,
        density_cfg.nn_leaf_size,
        density_cfg.n_jobs,
    )
    LOGGER.info(
        "Weight cfg: fn=%s beta_start=%.4g beta_end=%.4g beta_schedule=%s beta_anneal_steps=%d "
        "w_min=%.4g w_max=%.4g trim_mode=%s trim_q=%.4g trim_downweight=%.4g",
        weight_cfg.weight_fn,
        weight_cfg.beta,
        weight_cfg.beta_end,
        weight_cfg.beta_schedule,
        weight_cfg.beta_anneal_steps,
        weight_cfg.w_min,
        weight_cfg.w_max,
        weight_cfg.trim_mode,
        weight_cfg.trim_q,
        weight_cfg.trim_downweight,
    )

    density, weights, candidate_mask, density_aux = estimate_density_and_weights(
        X=X,
        labels=labels,
        density_cfg=density_cfg,
        weight_cfg=weight_cfg,
    )

    LOGGER.info(
        "Density stats: min=%.6g median=%.6g p90=%.6g max=%.6g",
        density_aux["density_stats"]["min"],
        density_aux["density_stats"]["median"],
        density_aux["density_stats"]["p90"],
        density_aux["density_stats"]["max"],
    )
    LOGGER.info(
        "Weight stats:   min=%.6g median=%.6g p90=%.6g max=%.6g",
        density_aux["weight_stats"]["min"],
        density_aux["weight_stats"]["median"],
        density_aux["weight_stats"]["p90"],
        density_aux["weight_stats"]["max"],
    )
    # If beta annealing is enabled, also log the weight distribution at beta_end.
    sched = str(weight_cfg.beta_schedule).lower()
    if sched not in ["constant", "const", "fixed"] and "weight_stats_end" in density_aux:
        LOGGER.info(
            "Weight stats (beta_end): min=%.6g median=%.6g p90=%.6g max=%.6g",
            density_aux["weight_stats_end"]["min"],
            density_aux["weight_stats_end"]["median"],
            density_aux["weight_stats_end"]["p90"],
            density_aux["weight_stats_end"]["max"],
        )
    LOGGER.info(
        "Trimming: mode=%s q=%.4g threshold=%.6g trimmed_count=%d",
        density_aux["trim"]["mode"],
        density_aux["trim"]["q"],
        density_aux["trim"]["threshold"],
        density_aux["trim"]["trimmed_count"],
    )

    # If trim_mode=hard, candidate_mask may be restrictive. Ensure at least K candidates.
    if weight_cfg.trim_mode.lower() == "hard":
        cand_count = int(np.sum(candidate_mask))
        if cand_count < K:
            LOGGER.warning(
                "Hard trimming left only %d candidates (<K=%d). Relaxing candidate_mask to all points.",
                cand_count,
                K,
            )
            candidate_mask = np.ones((N,), dtype=bool)

    # Selection
    select_cfg = SelectConfig(
        K=K,
        seed=int(args.seed),
        init=str(args.init),
        init_top_p=float(args.init_top_p),
        allow_repeat_paths=bool(args.allow_repeat_paths),
    )

    t_sel0 = time.time()
    selected_idx, select_aux = select_weighted_farthest_first(
        X=X,
        rel_paths=rel_paths,
        density=density,
        candidate_mask=candidate_mask,
        select_cfg=select_cfg,
        weight_cfg=weight_cfg,
        labels=labels,
    )
    t_sel1 = time.time()

    if len(selected_idx) != K:
        raise RuntimeError(f"Internal error: selected {len(selected_idx)} != K={K}")

    selected_paths = [rel_paths[i] for i in selected_idx]
    if not args.allow_repeat_paths and len(set(selected_paths)) != K:
        raise RuntimeError("Internal error: duplicate rel_paths detected in output")

    # Class coverage
    if label_col != "__none__":
        total_classes = int(df_aligned[label_col].nunique(dropna=False))
        selected_classes = int(pd.Series(df_aligned[label_col].iloc[selected_idx]).nunique(dropna=False))
        LOGGER.info("Class coverage: selected_classes=%d / total_classes=%d", selected_classes, total_classes)
    else:
        total_classes = None
        selected_classes = None

    LOGGER.info("Selection done: K=%d in %.3fs", K, (t_sel1 - t_sel0))

    # Write output
    _ensure_parent_dir(out_path)
    out_path.write_text("\n".join(selected_paths) + "\n", encoding="utf-8")
    LOGGER.info("Wrote calibration list: %s", str(out_path))

    # Write run config
    end_ts = _utc_now_iso()
    t_end = time.time()
    git_info = _try_get_git_info(cwd=str(pathlib.Path.cwd()))

    run_cfg: Dict[str, Any] = {
        "start_time_utc": start_ts,
        "end_time_utc": end_ts,
        "duration_sec": float(t_end - t_start),
        "git": git_info,
        "env": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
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
            "N_aligned": int(N),
            "D": int(D),
            "K": int(K),
            "rel_path_col": str(args.rel_path_col),
            "label_col": str(label_col),
            "unique_rel_paths": int(pd.Series(rel_paths).nunique()),
        },
        "alignment": asdict(align_info),
        "params": {
            **{k: getattr(args, k) for k in vars(args).keys()},
        },
        "density": density_aux,
        "selection": {
            "selected_indices": [int(i) for i in selected_idx],
            "selected_rel_paths_sha1": _sha1_of_lines(selected_paths),
            "beta_anneal": select_aux,
            "class_coverage": {
                "selected_classes": selected_classes,
                "total_classes": total_classes,
            },
            "timing_sec": {
                "select": float(t_sel1 - t_sel0),
            },
        },
    }

    _ensure_parent_dir(config_out)
    try:
        config_out.write_text(json.dumps(run_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        LOGGER.info("Wrote run_config: %s", str(config_out))
    except Exception as e:
        LOGGER.warning("Failed to write run_config.json: %s", str(e))


if __name__ == "__main__":
    main()
