"""
diversecalib.embed

Stage D9: streaming embedding extraction on a sampled pool.

Design goals:
- Strictly operate on the pool CSV (never scan full 1.28M here).
- Forward on GPU, then immediately move features to CPU and write to disk.
- Deterministic ordering: row i in pool CSV -> row i in embedding array.
- Robust to bad images: keep output shape fixed, fill failures with NaN, and record failures.
"""

from __future__ import annotations

import contextlib
import csv
import json
import logging
import os
import platform
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import PIL
from PIL import Image

from .utils import DiverseCalibError, MANIFEST_HEADER, atomic_write_json, ensure_out_dirs, sha256_file, utc_now_iso


_POOL_NAME_RE = re.compile(r"pool_manifest_seed(?P<seed>\d+)_pool(?P<pool>\d+)\.csv$")


def _tmp_path(final_path: Path) -> Path:
    return final_path.with_name(final_path.name + ".tmp")


def parse_pool_name(pool_csv: Path) -> Tuple[Optional[int], Optional[int]]:
    """
    Best-effort parse (seed, pool_size) from pool CSV file name.

    Expected name:
      pool_manifest_seed{seed}_pool{pool_size}.csv
    """
    m = _POOL_NAME_RE.search(pool_csv.name)
    if not m:
        return None, None
    return int(m.group("seed")), int(m.group("pool"))


@dataclass(frozen=True)
class PoolRow:
    rel_path: str
    wnid: str
    class_index: int
    size_bytes: int


def read_pool_csv(pool_csv: Path, logger: logging.Logger) -> List[PoolRow]:
    pool_csv = pool_csv.resolve()
    if not pool_csv.exists():
        raise DiverseCalibError(f"pool_csv not found: {pool_csv}", exit_code=2)

    rows: List[PoolRow] = []
    expected_header = list(MANIFEST_HEADER)
    with pool_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            raise DiverseCalibError(f"pool_csv is empty: {pool_csv}", exit_code=2)
        if header != expected_header:
            logger.warning("Pool CSV header mismatch. expected=%s got=%s", expected_header, header)

        for line_no, row in enumerate(reader):
            if len(row) != 4:
                raise DiverseCalibError(f"Malformed pool row at line_no={line_no}: {row}", exit_code=2)
            rel_path, wnid, class_index_s, size_bytes_s = row
            try:
                class_index = int(class_index_s)
                size_bytes = int(size_bytes_s)
            except ValueError:
                raise DiverseCalibError(
                    f"Non-int class_index/size_bytes at line_no={line_no}: {row}",
                    exit_code=2,
                )
            rows.append(PoolRow(rel_path=rel_path, wnid=wnid, class_index=class_index, size_bytes=size_bytes))

    if not rows:
        raise DiverseCalibError(f"No valid rows read from pool_csv: {pool_csv}", exit_code=2)
    return rows


def _get_device(torch_module: Any, device_arg: str) -> Any:
    device_arg = (device_arg or "auto").lower()
    if device_arg == "auto":
        return torch_module.device("cuda") if torch_module.cuda.is_available() else torch_module.device("cpu")
    if device_arg in {"cpu", "cuda"}:
        if device_arg == "cuda" and not torch_module.cuda.is_available():
            raise DiverseCalibError("--device=cuda requested but CUDA is not available.", exit_code=2)
        return torch_module.device(device_arg)
    raise DiverseCalibError(f"Unsupported --device: {device_arg} (use auto/cpu/cuda)", exit_code=2)


def _as_2d_features(features: Any, logger: logging.Logger) -> Any:
    """
    Normalize timm model outputs to shape [B, D].

    - If already [B, D], return as-is.
    - If [B, T, D], assume token sequence and take CLS token (T index 0).
    """
    if hasattr(features, "ndim") and features.ndim == 2:
        return features
    if hasattr(features, "ndim") and features.ndim == 3:
        if not getattr(_as_2d_features, "_logged_3d_once", False):
            logger.info("Model returned 3D features [B,T,D]; taking CLS token at index 0.")
            setattr(_as_2d_features, "_logged_3d_once", True)
        return features[:, 0, :]
    raise DiverseCalibError(f"Unsupported feature tensor shape: {getattr(features, 'shape', None)}", exit_code=3)


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return str(value)


def extract_pool_embeddings(
    *,
    pool_csv: Path,
    train_root: Path,
    out_root: Path,
    logger: logging.Logger,
    model_name: str = "vit_base_patch16_224",
    pretrained: bool = True,
    weights_path: Optional[Path] = None,
    batch_size: int = 64,
    num_workers: int = 8,
    device: str = "auto",
    use_amp: bool = True,
    out_tag: str = "timmvit",
    overwrite: bool = False,
    max_items: int = 0,
) -> Dict[str, Any]:
    """
    Extract embeddings for the given pool CSV and write to out_root/artifacts.

    Outputs (under out_root/artifacts):
    - emb_{out_tag}_pool{pool_size}_seed{seed}.npy
    - emb_{out_tag}_pool{pool_size}_seed{seed}.json
    - emb_{out_tag}_pool{pool_size}_seed{seed}_failures.csv
    """
    t0 = time.time()
    dirs = ensure_out_dirs(out_root)
    artifacts_dir = dirs["artifacts"]

    pool_csv = pool_csv.resolve()
    train_root = train_root.resolve()
    out_root = out_root.resolve()

    if batch_size <= 0:
        raise DiverseCalibError(f"batch_size must be positive, got {batch_size}", exit_code=2)
    if num_workers < 0:
        raise DiverseCalibError(f"num_workers must be >=0, got {num_workers}", exit_code=2)
    if max_items < 0:
        raise DiverseCalibError(f"max_items must be >=0, got {max_items}", exit_code=2)

    if not train_root.exists() or not train_root.is_dir():
        raise DiverseCalibError(f"train_root does not exist or is not a directory: {train_root}", exit_code=2)

    # Convenience: if user wants pretrained but is offline, auto-detect a locally-staged checkpoint.
    if weights_path is None and pretrained:
        auto_weights = Path.home() / "checkpoints" / "timm" / model_name / "model.safetensors"
        if auto_weights.exists() and auto_weights.is_file():
            weights_path = auto_weights
            logger.info("Auto-detected local weights: %s", weights_path)

    if weights_path is not None:
        weights_path = Path(weights_path).expanduser().resolve()
        if not weights_path.exists() or not weights_path.is_file():
            raise DiverseCalibError(f"--weights not found or not a file: {weights_path}", exit_code=2)

    parsed_seed, parsed_pool_size = parse_pool_name(pool_csv)

    pool_rows = read_pool_csv(pool_csv, logger=logger)
    pool_size = len(pool_rows)
    if parsed_pool_size is not None and parsed_pool_size != pool_size:
        logger.warning("Pool size mismatch: name says %d but csv has %d rows.", parsed_pool_size, pool_size)

    if max_items:
        if max_items < pool_size:
            logger.warning("max_items=%d: only extracting first %d/%d rows.", max_items, max_items, pool_size)
            pool_rows = pool_rows[:max_items]
            pool_size = len(pool_rows)

    seed_for_name = parsed_seed if parsed_seed is not None else 0

    stem = f"emb_{out_tag}_pool{pool_size}_seed{seed_for_name}"
    out_npy = artifacts_dir / f"{stem}.npy"
    out_json = artifacts_dir / f"{stem}.json"
    out_failures = artifacts_dir / f"{stem}_failures.csv"

    for p in (out_npy, out_json, out_failures):
        if p.exists() and not overwrite:
            raise DiverseCalibError(f"Output exists (pass --overwrite): {p}", exit_code=2)

    sha256_pool_csv = sha256_file(pool_csv)
    sha256_weights = sha256_file(weights_path) if weights_path is not None else ""
    weights_size_bytes = int(weights_path.stat().st_size) if weights_path is not None else 0

    # Lazy-import heavy deps to keep D8 tooling lightweight.
    try:
        import numpy as np  # type: ignore
        import torch  # type: ignore
        import timm  # type: ignore
        from timm.data import create_transform, resolve_data_config  # type: ignore
        from torch.utils.data import DataLoader, Dataset  # type: ignore
    except Exception as e:  # pragma: no cover
        raise DiverseCalibError(
            "Missing dependencies for D9 embedding extraction. "
            "Need: torch + timm + numpy + Pillow (and torchvision via timm transforms). "
            f"Original error: {type(e).__name__}: {e}",
            exit_code=2,
        ) from e

    torch_device = _get_device(torch, device)

    if torch_device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        logger.info("Device: cuda (%s)", gpu_name)
    else:
        gpu_name = ""
        logger.info("Device: cpu")

    # Determinism knobs (best-effort; transforms are deterministic already).
    torch.manual_seed(0)
    if torch_device.type == "cuda":
        torch.cuda.manual_seed_all(0)

    pretrained_effective = bool(pretrained and weights_path is None)
    if weights_path is not None:
        logger.info("Loading timm weights from local checkpoint: %s", weights_path)
        logger.info("sha256(weights)=%s size_bytes=%d", sha256_weights, weights_size_bytes)
    elif pretrained_effective:
        logger.info("pretrained=True: timm may download weights (often from HuggingFace Hub).")

    try:
        # NOTE: When loading a user-provided checkpoint_path, timm will usually load it with strict=True.
        # If we set num_classes=0 here, the classifier head is removed and many ImageNet checkpoints will
        # contain head.{weight,bias} => "Unexpected key(s)" error. So:
        # - With local checkpoint: create model with default num_classes to load successfully, then (optionally)
        #   reset classifier to 0 for feature extraction.
        # - Without local checkpoint: use num_classes=0 to avoid keeping the head around.
        create_kwargs: Dict[str, Any] = {"pretrained": pretrained_effective}
        if weights_path is not None:
            create_kwargs["checkpoint_path"] = str(weights_path)
        else:
            create_kwargs["num_classes"] = 0

        model = timm.create_model(model_name, **create_kwargs)
    except Exception as e:  # pragma: no cover
        hint_lines = [
            f"Failed to create/load timm model: {model_name}",
            f"pretrained_requested={bool(pretrained)}",
        ]
        if weights_path is not None:
            hint_lines.append(f"weights_path={weights_path}")
            hint_lines.append("The checkpoint may be incompatible or unreadable by timm.")
        else:
            hint_lines.append("If you requested pretrained weights, timm will download them.")
            hint_lines.append("Your error looks like no network access from this environment (e.g., WSL).")
            hint_lines.append("Fix options:")
            hint_lines.append("  - Ensure WSL can reach the internet / configure proxy.")
            hint_lines.append("  - Or download weights elsewhere and rerun with --weights /path/to/checkpoint.")
            hint_lines.append("  - Or rerun with --no-pretrained (not recommended for selection quality).")
        raise DiverseCalibError("\n".join(hint_lines) + f"\nOriginal error: {type(e).__name__}: {e}", exit_code=2) from e

    # If we loaded a local checkpoint with a classifier head, drop the head for clarity (features are from
    # forward_features anyway). This also makes the saved meta more aligned with "pre-logits" intent.
    if weights_path is not None and hasattr(model, "reset_classifier"):
        try:
            model.reset_classifier(0)
            logger.info("reset_classifier(0) applied after checkpoint load.")
        except Exception as e:
            logger.warning("reset_classifier(0) failed (ignored): %s: %s", type(e).__name__, e)

    model.eval()
    model.to(torch_device)

    feature_dim = int(getattr(model, "num_features", 0) or 0)
    if feature_dim <= 0:
        logger.warning("model.num_features unavailable; will infer feature_dim from first batch.")

    data_cfg = resolve_data_config({}, model=model)
    transform = create_transform(**data_cfg, is_training=False)

    class _PoolDataset(Dataset):  # type: ignore[misc]
        def __init__(self, train_root_: Path, rows_: Sequence[PoolRow], transform_: Any):
            self.train_root = train_root_
            self.rows = list(rows_)
            self.transform = transform_

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> Dict[str, Any]:
            row = self.rows[index]
            abs_path = self.train_root / Path(row.rel_path)
            try:
                with Image.open(abs_path) as img:
                    img = img.convert("RGB")
                    tensor = self.transform(img)
                return {
                    "ok": True,
                    "pool_index": index,
                    "rel_path": row.rel_path,
                    "wnid": row.wnid,
                    "class_index": row.class_index,
                    "tensor": tensor,
                }
            except Exception as e:
                return {
                    "ok": False,
                    "pool_index": index,
                    "rel_path": row.rel_path,
                    "wnid": row.wnid,
                    "class_index": row.class_index,
                    "error": f"{type(e).__name__}: {e}",
                }

    def _collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        ok_items = [b for b in batch if b.get("ok")]
        fail_items = [b for b in batch if not b.get("ok")]

        if ok_items:
            images = torch.stack([b["tensor"] for b in ok_items], dim=0)
            pool_indices = [int(b["pool_index"]) for b in ok_items]
        else:
            images = None
            pool_indices = []

        return {"images": images, "pool_indices": pool_indices, "fail_items": fail_items}

    loader = DataLoader(
        _PoolDataset(train_root, pool_rows, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(torch_device.type == "cuda"),
        drop_last=False,
        collate_fn=_collate,
    )

    # Allocate output array on disk with fixed shape (pool_size, D). Fill failures with NaN.
    if feature_dim <= 0:
        # Infer from a tiny forward pass.
        with torch.no_grad():
            dummy = torch.zeros((1,) + tuple(data_cfg["input_size"]), dtype=torch.float32)
            dummy = dummy.to(torch_device)
            dummy_out = model.forward_features(dummy) if hasattr(model, "forward_features") else model(dummy)
            dummy_out = _as_2d_features(dummy_out, logger)
            feature_dim = int(dummy_out.shape[-1])
            if feature_dim <= 0:
                raise DiverseCalibError("Failed to infer feature_dim from model output.", exit_code=3)

    tmp_npy = _tmp_path(out_npy)
    emb = np.lib.format.open_memmap(tmp_npy, mode="w+", dtype=np.float16, shape=(pool_size, feature_dim))
    emb[:] = np.nan  # type: ignore[assignment]
    valid_mask = np.zeros((pool_size,), dtype=np.bool_)

    # Write failures as we go (streaming).
    tmp_fail = _tmp_path(out_failures)
    tmp_fail.parent.mkdir(parents=True, exist_ok=True)
    fail_f = tmp_fail.open("w", encoding="utf-8", newline="")
    fail_writer = csv.writer(fail_f, lineterminator="\n")
    fail_writer.writerow(["pool_index", "rel_path", "wnid", "class_index", "error"])

    processed_ok = 0
    processed_fail = 0

    amp_enabled = bool(use_amp and torch_device.type == "cuda")
    if amp_enabled and hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        # PyTorch >= 2.0 preferred API
        autocast_ctx_factory = lambda: torch.amp.autocast("cuda")  # noqa: E731
    elif amp_enabled:
        # PyTorch <= 1.x fallback
        autocast_ctx_factory = lambda: torch.cuda.amp.autocast(enabled=True)  # noqa: E731
    else:
        autocast_ctx_factory = contextlib.nullcontext

    try:
        with torch.no_grad():
            for batch_id, batch in enumerate(loader):
                for fail_item in batch["fail_items"]:
                    processed_fail += 1
                    fail_writer.writerow(
                        [
                            int(fail_item["pool_index"]),
                            fail_item["rel_path"],
                            fail_item["wnid"],
                            int(fail_item["class_index"]),
                            fail_item.get("error", ""),
                        ]
                    )
                    logger.warning(
                        "Bad image (skip): idx=%d path=%s err=%s",
                        int(fail_item["pool_index"]),
                        fail_item["rel_path"],
                        fail_item.get("error", ""),
                    )

                images = batch["images"]
                if images is None:
                    continue

                pool_indices: List[int] = list(batch["pool_indices"])
                images = images.to(torch_device, non_blocking=True)

                with autocast_ctx_factory():
                    feats = model.forward_features(images) if hasattr(model, "forward_features") else model(images)
                feats = _as_2d_features(feats, logger)
                feats = feats.detach().to("cpu", dtype=torch.float32).numpy()

                emb[pool_indices, :] = feats.astype(np.float16, copy=False)
                valid_mask[pool_indices] = True
                processed_ok += len(pool_indices)

                if (batch_id + 1) % 20 == 0:
                    logger.info(
                        "Progress: batches=%d ok=%d fail=%d / total=%d",
                        batch_id + 1,
                        processed_ok,
                        processed_fail,
                        pool_size,
                    )
    finally:
        fail_f.close()

    # Finalize output files atomically.
    emb.flush()
    del emb

    os.replace(tmp_npy, out_npy)
    os.replace(tmp_fail, out_failures)

    sha256_out_npy = sha256_file(out_npy)

    invalid_indices = [int(i) for i, ok in enumerate(valid_mask.tolist()) if not ok]

    embed_meta: Dict[str, Any] = {
        "created_time": utc_now_iso(),
        "pool_csv": str(pool_csv),
        "sha256_pool_csv": sha256_pool_csv,
        "train_root": str(train_root),
        "out_root": str(out_root),
        "model_name": model_name,
        "pretrained_requested": bool(pretrained),
        "pretrained_effective": bool(pretrained_effective),
        "weights_path": str(weights_path) if weights_path is not None else "",
        "sha256_weights": sha256_weights,
        "weights_size_bytes": weights_size_bytes,
        "pretrained_cfg": _json_safe(getattr(model, "pretrained_cfg", {})),
        "model_num_classes": int(getattr(model, "num_classes", 0) or 0),
        "feature_mode": "timm.forward_features->CLS_or_2d",
        "feature_dim": int(feature_dim),
        "batch_size": int(batch_size),
        "num_workers": int(num_workers),
        "device": str(torch_device),
        "gpu_name": gpu_name,
        "use_amp": bool(use_amp and torch_device.type == "cuda"),
        "embed_dtype": "float16",
        "pool_size": int(pool_size),
        "ok": int(processed_ok),
        "fail": int(processed_fail),
        "invalid_indices": invalid_indices,
        "data_config": {str(k): _json_safe(v) for k, v in data_cfg.items()},
        "emb_npy": str(out_npy),
        "sha256_emb_npy": sha256_out_npy,
        "failures_csv": str(out_failures),
        "versions": {
            "python": platform.python_version(),
            "torch": getattr(torch, "__version__", ""),
            "timm": getattr(timm, "__version__", ""),
            "numpy": getattr(np, "__version__", ""),
            "pillow": getattr(PIL, "__version__", ""),
            "cuda": getattr(getattr(torch, "version", None), "cuda", ""),
        },
    }

    atomic_write_json(out_json, embed_meta)

    dt = time.time() - t0
    logger.info("Embedding extraction done in %.2f sec", dt)
    logger.info("Wrote embeddings: %s", out_npy)
    logger.info("sha256(emb_npy)=%s", sha256_out_npy)
    logger.info("Wrote meta: %s", out_json)
    logger.info("Wrote failures: %s", out_failures)
    logger.info("Stats: ok=%d fail=%d invalid_indices=%d", processed_ok, processed_fail, len(invalid_indices))

    return embed_meta
