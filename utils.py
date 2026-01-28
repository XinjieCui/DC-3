"""
diversecalib.utils

Stage D8 utilities for DiverseCalib.

Hard constraints:
- Python 3.10+
- Only standard library + Pillow
- Streaming scan and sampling (no full 1.28M path table in memory)
- Stable ordering and reproducibility are first-class goals
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import random
import stat
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image


MANIFEST_HEADER: Tuple[str, str, str, str] = ("rel_path", "wnid", "class_index", "size_bytes")
EXPECTED_CLASS_COUNT: int = 1000


class DiverseCalibError(Exception):
    """An error that should terminate the program with a non-zero exit code."""

    def __init__(self, message: str, exit_code: int = 1):
        super().__init__(message)
        self.exit_code = exit_code


def utc_now_iso() -> str:
    """Return current UTC time as ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def ensure_out_dirs(out_root: Path) -> Dict[str, Path]:
    """
    Ensure output directory structure exists.

    Creates:
    - out_root/artifacts
    - out_root/logs
    - out_root/reports

    Returns:
    - dict with keys: out_root, artifacts, logs, reports
    """
    out_root = out_root.resolve()
    artifacts = out_root / "artifacts"
    logs = out_root / "logs"
    reports = out_root / "reports"
    artifacts.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    return {"out_root": out_root, "artifacts": artifacts, "logs": logs, "reports": reports}


def _tmp_path(final_path: Path) -> Path:
    """Return a temp path next to final_path."""
    return final_path.with_name(final_path.name + ".tmp")


def atomic_write_json(path: Path, obj: Any) -> None:
    """
    Atomically write JSON to path in utf-8 with newline \\n.

    Implementation:
    - write to sibling .tmp file
    - os.replace(tmp, path) for atomic swap
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute sha256 of a file in streaming mode."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_jpeg_name(name: str) -> bool:
    """Return True if name ends with .JPEG (case-insensitive)."""
    return name.lower().endswith(".jpeg")


def scan_imagenet_train_manifest(
    train_root: Path,
    out_root: Path,
    logger: logging.Logger,
    expected_class_count: int = EXPECTED_CLASS_COUNT,
) -> Dict[str, Any]:
    """
    Scan ImageNet train and generate a stable, reproducible manifest.

    Scan rules (strict):
    - Only scans train_root's one-layer wnid subdirectories.
    - wnid sorted lexicographically.
    - file name sorted lexicographically within wnid.
    - Only accept .JPEG (case-insensitive). Others -> non_jpeg, logged, skipped.
    - Do not follow symlinks.
      - For candidate JPEG: os.stat(follow_symlinks=False) then detect S_ISLNK -> stat_failed, logged, skipped.
    - size_bytes must be > 0. size==0 -> zero_size, logged, skipped.
    - Scan stage does NOT decode images.

    Outputs (fixed paths under out_root/artifacts):
    - manifest_train.csv
    - classmap_wnid_to_index.json
    - scan_meta.json (includes sha256_manifest)

    Returns:
    - scan_meta dict
    """
    t0 = time.time()
    train_root = train_root.resolve()
    dirs = ensure_out_dirs(out_root)
    artifacts_dir = dirs["artifacts"]

    if not train_root.exists() or not train_root.is_dir():
        msg = f"train_root does not exist or is not a directory: {train_root}"
        logger.error(msg)
        raise DiverseCalibError(msg, exit_code=2)

    manifest_path = artifacts_dir / "manifest_train.csv"
    classmap_path = artifacts_dir / "classmap_wnid_to_index.json"
    scan_meta_path = artifacts_dir / "scan_meta.json"

    # 1) List wnid directories (one layer only).
    wnids: List[str] = []
    train_root_symlink_entries = 0
    train_root_non_dir_entries = 0
    train_root_entry_stat_failed = 0

    with os.scandir(train_root) as it:
        for entry in it:
            try:
                if entry.is_symlink():
                    train_root_symlink_entries += 1
                    logger.warning("Skip symlink entry in train_root: %s", train_root / entry.name)
                    continue
                if entry.is_dir(follow_symlinks=False):
                    wnids.append(entry.name)
                else:
                    train_root_non_dir_entries += 1
                    logger.warning("Ignore non-directory entry in train_root: %s", train_root / entry.name)
            except OSError as e:
                train_root_entry_stat_failed += 1
                logger.warning("Stat failed for entry in train_root: %s (%s)", train_root / entry.name, e)
                continue

    wnids.sort()
    total_classes_found = len(wnids)
    logger.info("Found %d wnid directories under %s", total_classes_found, train_root)

    if total_classes_found != expected_class_count:
        msg = (
            f"Expected {expected_class_count} classes, but found {total_classes_found} directories under {train_root}. "
            "Please check the dataset structure."
        )
        logger.error(msg)
        raise DiverseCalibError(msg, exit_code=3)

    # 2) Build stable class mapping.
    wnid_to_index: Dict[str, int] = {wnid: i for i, wnid in enumerate(wnids)}
    index_to_wnid: Dict[str, str] = {str(i): wnid for wnid, i in wnid_to_index.items()}

    classmap_obj = {
        "wnid_to_index": wnid_to_index,
        "index_to_wnid": index_to_wnid,
        "class_count": total_classes_found,
        "train_root": str(train_root),
        "created_time": utc_now_iso(),
    }
    atomic_write_json(classmap_path, classmap_obj)
    logger.info("Wrote classmap: %s", classmap_path)

    # 3) Stream write manifest.
    total_files_seen = 0
    total_jpeg_seen = 0
    total_valid_written = 0
    total_non_jpeg = 0
    total_stat_failed = 0
    total_zero_size = 0

    tmp_manifest = _tmp_path(manifest_path)
    with tmp_manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(MANIFEST_HEADER)

        for class_i, wnid in enumerate(wnids):
            class_index = wnid_to_index[wnid]
            if not (0 <= class_index < expected_class_count):
                msg = f"class_index out of range for wnid={wnid}: {class_index}"
                logger.error(msg)
                raise DiverseCalibError(msg, exit_code=4)

            wnid_dir = train_root / wnid

            try:
                entries = list(os.scandir(wnid_dir))
            except OSError as e:
                msg = f"Failed to list directory: {wnid_dir} ({e})"
                logger.error(msg)
                raise DiverseCalibError(msg, exit_code=5)

            # Stable per-wnid order.
            entries.sort(key=lambda e: e.name)

            for entry in entries:
                total_files_seen += 1
                name = entry.name
                abs_path = wnid_dir / name
                rel_path = Path(wnid, name).as_posix()

                # Extension filter first.
                if not _is_jpeg_name(name):
                    total_non_jpeg += 1
                    logger.warning("Skip non-JPEG: %s", abs_path)
                    continue

                total_jpeg_seen += 1

                # Stat without following symlinks.
                try:
                    st = os.stat(abs_path, follow_symlinks=False)
                except OSError as e:
                    total_stat_failed += 1
                    logger.warning("Stat failed: %s (%s)", abs_path, e)
                    continue

                # Treat symlink as failure (even if target exists).
                if stat.S_ISLNK(st.st_mode):
                    total_stat_failed += 1
                    logger.warning("Skip symlink: %s", abs_path)
                    continue

                # Reject non-regular files.
                if not stat.S_ISREG(st.st_mode):
                    total_stat_failed += 1
                    logger.warning("Skip non-regular file: %s", abs_path)
                    continue

                size_bytes = int(st.st_size)
                if size_bytes <= 0:
                    total_zero_size += 1
                    logger.warning("Zero-size file: %s", abs_path)
                    continue

                writer.writerow([rel_path, wnid, class_index, size_bytes])
                total_valid_written += 1

            # Progress every 50 classes.
            if (class_i + 1) % 50 == 0:
                logger.info(
                    "Progress: %d/%d classes. valid_written=%d jpeg_seen=%d non_jpeg=%d stat_failed=%d zero_size=%d",
                    class_i + 1,
                    expected_class_count,
                    total_valid_written,
                    total_jpeg_seen,
                    total_non_jpeg,
                    total_stat_failed,
                    total_zero_size,
                )

    os.replace(tmp_manifest, manifest_path)
    logger.info("Wrote manifest: %s", manifest_path)

    sha256_manifest = sha256_file(manifest_path)

    scan_meta = {
        "train_root": str(train_root),
        "manifest_path": str(manifest_path),
        "classmap_path": str(classmap_path),
        "total_classes_found": total_classes_found,
        "total_files_seen": total_files_seen,
        "total_jpeg_seen": total_jpeg_seen,
        "total_valid_written": total_valid_written,
        "total_non_jpeg": total_non_jpeg,
        "total_stat_failed": total_stat_failed,
        "total_zero_size": total_zero_size,
        "train_root_symlink_entries": train_root_symlink_entries,
        "train_root_non_dir_entries": train_root_non_dir_entries,
        "train_root_entry_stat_failed": train_root_entry_stat_failed,
        "created_time": utc_now_iso(),
        "sha256_manifest": sha256_manifest,
    }
    atomic_write_json(scan_meta_path, scan_meta)

    dt = time.time() - t0
    logger.info("Scan done in %.2f sec", dt)
    logger.info(
        "Stats: files_seen=%d jpeg_seen=%d valid_written=%d non_jpeg=%d stat_failed=%d zero_size=%d",
        total_files_seen,
        total_jpeg_seen,
        total_valid_written,
        total_non_jpeg,
        total_stat_failed,
        total_zero_size,
    )
    logger.info(
        "train_root anomalies: symlink=%d non_dir=%d stat_failed=%d",
        train_root_symlink_entries,
        train_root_non_dir_entries,
        train_root_entry_stat_failed,
    )
    logger.info("sha256(manifest)=%s", sha256_manifest)
    logger.info("Wrote scan_meta: %s", scan_meta_path)

    return scan_meta


@dataclass(frozen=True)
class ReservoirItem:
    """One selected item in reservoir sampling."""

    line_no: int
    row: Tuple[str, str, str, str]


def sample_pool_from_manifest(
    manifest_path: Path,
    out_root: Path,
    train_root: Path,
    pool_size: int,
    seed: int,
    logger: logging.Logger,
    scan_meta_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Stream sample a pool from manifest using reservoir sampling.

    Rules:
    - O(pool_size) memory.
    - Deterministic given (manifest, seed) and stable filesystem.
    - Validity check per row:
      - rel_path extension must still be .JPEG (enabled)
      - os.stat(train_root/rel_path, follow_symlinks=False) must succeed
      - symlink (S_ISLNK) is invalid
      - class_index must be in [0, 999]

    Output:
    - pool CSV rows sorted by manifest data line number (0-based, excluding header)
    - pool CSV must be byte-identical for same (manifest + seed)

    Outputs (fixed paths under out_root/artifacts):
    - pool_manifest_seed{seed}_pool{pool_size}.csv
    - pool_manifest_seed{seed}_pool{pool_size}.json
    """
    t0 = time.time()
    dirs = ensure_out_dirs(out_root)
    artifacts_dir = dirs["artifacts"]

    manifest_path = manifest_path.resolve()
    train_root = train_root.resolve()

    if pool_size <= 0:
        msg = f"pool_size must be positive, got {pool_size}"
        logger.error(msg)
        raise DiverseCalibError(msg, exit_code=2)

    if not manifest_path.exists():
        msg = f"manifest_path not found: {manifest_path}"
        logger.error(msg)
        raise DiverseCalibError(msg, exit_code=2)

    if not train_root.exists() or not train_root.is_dir():
        msg = f"train_root does not exist or is not a directory: {train_root}"
        logger.error(msg)
        raise DiverseCalibError(msg, exit_code=2)

    pool_csv = artifacts_dir / f"pool_manifest_seed{seed}_pool{pool_size}.csv"
    pool_json = artifacts_dir / f"pool_manifest_seed{seed}_pool{pool_size}.json"

    rng = random.Random(seed)
    reservoir: List[ReservoirItem] = []

    total_scanned = 0  # manifest data line count (excluding header)
    total_valid = 0
    total_selected = 0

    invalid_missing = 0
    invalid_stat_failed = 0
    invalid_ext = 0
    invalid_symlink = 0
    invalid_row = 0
    invalid_class_index = 0

    expected_header = list(MANIFEST_HEADER)

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            msg = f"manifest is empty: {manifest_path}"
            logger.error(msg)
            raise DiverseCalibError(msg, exit_code=3)

        if header != expected_header:
            logger.warning("Manifest header mismatch. expected=%s got=%s", expected_header, header)

        for line_no, row in enumerate(reader):
            total_scanned += 1

            if len(row) != 4:
                invalid_row += 1
                logger.warning("Skip invalid row at line_no=%d: %s", line_no, row)
                continue

            rel_path, wnid, class_index_s, size_bytes_s = row

            if not _is_jpeg_name(rel_path):
                invalid_ext += 1
                logger.warning("Skip invalid_ext at line_no=%d: rel_path=%s", line_no, rel_path)
                continue

            try:
                class_index_int = int(class_index_s)
            except ValueError:
                invalid_class_index += 1
                logger.warning("Skip invalid class_index at line_no=%d: %s", line_no, class_index_s)
                continue

            if not (0 <= class_index_int < EXPECTED_CLASS_COUNT):
                invalid_class_index += 1
                logger.warning("Skip out-of-range class_index at line_no=%d: %s", line_no, class_index_s)
                continue

            abs_path = train_root / Path(rel_path)

            try:
                st = os.stat(abs_path, follow_symlinks=False)
            except FileNotFoundError:
                invalid_missing += 1
                logger.warning("Missing file at line_no=%d: %s", line_no, abs_path)
                continue
            except OSError as e:
                invalid_stat_failed += 1
                logger.warning("Stat failed at line_no=%d: %s (%s)", line_no, abs_path, e)
                continue

            if stat.S_ISLNK(st.st_mode):
                invalid_symlink += 1
                logger.warning("Skip symlink file at line_no=%d: %s", line_no, abs_path)
                continue

            if not stat.S_ISREG(st.st_mode):
                invalid_stat_failed += 1
                logger.warning("Skip non-regular file at line_no=%d: %s", line_no, abs_path)
                continue

            total_valid += 1
            item = ReservoirItem(line_no=line_no, row=(rel_path, wnid, class_index_s, size_bytes_s))

            if len(reservoir) < pool_size:
                reservoir.append(item)
            else:
                j = rng.randrange(total_valid)
                if j < pool_size:
                    reservoir[j] = item

            # Progress every 200k lines.
            if total_scanned % 200_000 == 0:
                logger.info(
                    "Progress: scanned=%d valid=%d selected_so_far=%d (pool_size=%d)",
                    total_scanned,
                    total_valid,
                    len(reservoir),
                    pool_size,
                )

    if total_valid < pool_size:
        msg = (
            f"Not enough valid samples to fill pool. "
            f"total_valid={total_valid} < pool_size={pool_size}. "
            f"invalid_missing={invalid_missing} invalid_stat_failed={invalid_stat_failed} "
            f"invalid_ext={invalid_ext} invalid_symlink={invalid_symlink} "
            f"invalid_row={invalid_row} invalid_class_index={invalid_class_index}. "
            "Please check dataset integrity, or re-run scan."
        )
        logger.error(msg)
        raise DiverseCalibError(msg, exit_code=4)

    # Stable output order: by manifest data line number.
    reservoir.sort(key=lambda x: x.line_no)

    total_selected = pool_size

    # Duplicate check (defensive).
    rel_paths = [it.row[0] for it in reservoir]
    if len(set(rel_paths)) != pool_size:
        msg = "Duplicate rel_path detected in sampled pool. This indicates manifest duplication or a bug."
        logger.error(msg)
        raise DiverseCalibError(msg, exit_code=5)

    # Write pool CSV atomically.
    tmp_csv = _tmp_path(pool_csv)
    with tmp_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(MANIFEST_HEADER)
        for it in reservoir:
            writer.writerow(it.row)
    os.replace(tmp_csv, pool_csv)

    sha256_pool_csv = sha256_file(pool_csv)
    class_indices_selected = {int(it.row[2]) for it in reservoir}
    class_count_selected = len(class_indices_selected)

    pool_meta = {
        "seed": seed,
        "pool_size": pool_size,
        "train_root": str(train_root),
        "manifest_path": str(manifest_path),
        "scan_meta_path": str(scan_meta_path) if scan_meta_path else "",
        "total_scanned": total_scanned,
        "total_valid": total_valid,
        "total_selected": total_selected,
        "class_count_selected": class_count_selected,
        "invalid_missing": invalid_missing,
        "invalid_stat_failed": invalid_stat_failed,
        "invalid_ext": invalid_ext,
        "invalid_symlink": invalid_symlink,
        "invalid_row": invalid_row,
        "invalid_class_index": invalid_class_index,
        "created_time": utc_now_iso(),
        "sha256_pool_csv": sha256_pool_csv,
    }
    atomic_write_json(pool_json, pool_meta)

    dt = time.time() - t0
    logger.info("Sample done in %.2f sec", dt)
    logger.info(
        "Stats: scanned=%d valid=%d selected=%d class_count_selected=%d",
        total_scanned,
        total_valid,
        total_selected,
        class_count_selected,
    )
    logger.info(
        "Invalid counts: missing=%d stat_failed=%d ext=%d symlink=%d row=%d class_index=%d",
        invalid_missing,
        invalid_stat_failed,
        invalid_ext,
        invalid_symlink,
        invalid_row,
        invalid_class_index,
    )
    logger.info("Wrote pool CSV: %s", pool_csv)
    logger.info("sha256(pool_csv)=%s", sha256_pool_csv)
    logger.info("Verify: wc -l %s  (expect %d lines incl header)", pool_csv, pool_size + 1)
    logger.info("Verify: sha256sum %s", pool_csv)

    return pool_meta


@dataclass
class PerClassReservoir:
    """Reservoir state for one class."""

    seen: int = 0
    items: List[str] = field(default_factory=list)


def read_check_per_class(
    train_root: Path,
    manifest_path: Path,
    out_root: Path,
    per_class: int,
    seed: int,
    logger: logging.Logger,
    expected_class_count: int = EXPECTED_CLASS_COUNT,
) -> Dict[str, Any]:
    """
    Robustness check: sample per_class images per class and verify decodability.

    Requirements:
    - Cover expected_class_count classes (1000).
    - Deterministic sampling.
    - Do not store per-class full lists. Use per-class reservoir (capacity=per_class).
    - Read manifest only once for sampling.
    - For sampled images: PIL.Image.open + verify.
    - Any failure -> raise DiverseCalibError (caller exits non-zero).

    Output (fixed path under out_root/reports):
    - read_check_per_class_{per_class}.json
    """
    t0 = time.time()
    dirs = ensure_out_dirs(out_root)
    reports_dir = dirs["reports"]

    train_root = train_root.resolve()
    manifest_path = manifest_path.resolve()

    if per_class <= 0:
        msg = f"per_class must be positive, got {per_class}"
        logger.error(msg)
        raise DiverseCalibError(msg, exit_code=2)

    if not train_root.exists() or not train_root.is_dir():
        msg = f"train_root does not exist or is not a directory: {train_root}"
        logger.error(msg)
        raise DiverseCalibError(msg, exit_code=2)

    if not manifest_path.exists():
        msg = f"manifest_path not found: {manifest_path}"
        logger.error(msg)
        raise DiverseCalibError(msg, exit_code=2)

    rng = random.Random(seed)
    states: Dict[str, PerClassReservoir] = {}

    expected_header = list(MANIFEST_HEADER)

    # 1) Read manifest once. Build per-class reservoirs.
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            msg = f"manifest is empty: {manifest_path}"
            logger.error(msg)
            raise DiverseCalibError(msg, exit_code=3)

        if header != expected_header:
            logger.warning("Manifest header mismatch. expected=%s got=%s", expected_header, header)

        for row in reader:
            if len(row) != 4:
                logger.warning("Skip malformed manifest row: %s", row)
                continue

            rel_path, wnid, _class_index_s, _size_bytes_s = row

            st = states.get(wnid)
            if st is None:
                st = PerClassReservoir()
                states[wnid] = st

            st.seen += 1

            if len(st.items) < per_class:
                st.items.append(rel_path)
            else:
                j = rng.randrange(st.seen)
                if j < per_class:
                    st.items[j] = rel_path

    class_count = len(states)
    if class_count != expected_class_count:
        logger.error("Manifest class count mismatch: expected=%d got=%d", expected_class_count, class_count)

    not_enough: List[str] = [wnid for wnid, st in states.items() if len(st.items) < per_class]
    if not_enough:
        logger.error("Some classes have fewer than per_class samples: %d classes", len(not_enough))
        for wnid in sorted(not_enough)[:20]:
            logger.error("Class %s: seen=%d sampled=%d", wnid, states[wnid].seen, len(states[wnid].items))

    # 2) Verify sampled images.
    report_path = reports_dir / f"read_check_per_class_{per_class}.json"

    total_failures = 0
    per_class_report: Dict[str, Any] = {}

    for wnid in sorted(states.keys()):
        sampled = states[wnid].items
        results = []
        for rel_path in sampled:
            abs_path = train_root / Path(rel_path)
            ok = True
            err = ""
            try:
                st = os.stat(abs_path, follow_symlinks=False)
                if stat.S_ISLNK(st.st_mode):
                    raise OSError("symlink not allowed")
                if not stat.S_ISREG(st.st_mode):
                    raise OSError("not a regular file")
                with Image.open(abs_path) as img:
                    img.verify()
            except Exception as e:
                ok = False
                err = f"{type(e).__name__}: {e}"
                total_failures += 1
                logger.error("Read/verify failed: %s (%s)", abs_path, err)

            results.append({"path": Path(rel_path).as_posix(), "ok": ok, "error": err})

        per_class_report[wnid] = {"sampled": [Path(p).as_posix() for p in sampled], "results": results}

    report_obj = {
        "summary": {
            "class_count": class_count,
            "per_class": per_class,
            "seed": seed,
            "train_root": str(train_root),
            "manifest_path": str(manifest_path),
            "total_failures": total_failures,
            "created_time": utc_now_iso(),
        },
        "per_class": per_class_report,
    }
    atomic_write_json(report_path, report_obj)

    dt = time.time() - t0
    logger.info("Check done in %.2f sec. total_failures=%d", dt, total_failures)
    logger.info("Wrote report: %s", report_path)

    # Any failure -> non-zero exit (via exception).
    if class_count != expected_class_count or not_enough or total_failures > 0:
        msg = (
            f"Read check failed. class_count={class_count} expected={expected_class_count} "
            f"classes_not_enough={len(not_enough)} total_failures={total_failures}. "
            f"See report: {report_path}"
        )
        logger.error(msg)
        raise DiverseCalibError(msg, exit_code=4)

    return report_obj

