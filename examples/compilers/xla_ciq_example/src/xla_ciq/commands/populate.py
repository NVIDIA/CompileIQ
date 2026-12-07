"""Populate an XLA CompileIqDb through the CompileIQ adapter."""

from __future__ import annotations

import sys
from pathlib import Path

from xla_ciq.db import (
    DbError,
    content_sha256,
    find_acf,
    load_db,
    major_minor,
    new_db,
    require_supported_cuda_version,
    remove_acf,
    save_db,
    upsert_acf,
    validate_gpu_arch,
)
from xla_ciq.search.factory import get_search_engine
from xla_ciq.search.types import SearchError, SearchRequest, UnlaunchableShapeError
from xla_ciq.xla.ptx_header import (
    PtxHeaderError,
    PtxKernelHeader,
    read_ptx_header,
    require_ptx_header,
)


def _beats_baseline(baseline_ms: float | None, best_ms: float | None) -> bool:
    """True when re-measured tuned runtime is strictly faster than baseline."""
    if baseline_ms is None or best_ms is None:
        return True  # no timing -> keep ACF (e.g. --mock)
    return float(best_ms) < float(baseline_ms)


def collect_kernels(
    *,
    inputs: tuple[Path, ...],
    dump_dir: Path | None,
    kernel_names: tuple[str, ...] = (),
) -> list[tuple[Path, PtxKernelHeader]]:
    """Return (ptx_path, header) pairs to tune, in a stable order.

    Each explicit `--input` must carry an XLA header. Files found by scanning
    `--dump-dir` are skipped when they have none, because XLA only writes the
    header for kernels that have a GpuKernelSpec.
    """
    found: list[tuple[Path, PtxKernelHeader]] = []
    seen_paths: set[Path] = set()
    for path in inputs:
        if not path.is_file():
            raise PtxHeaderError(f"input not found: {path}")
        if path.suffix.lower() != ".ptx":
            raise PtxHeaderError(f"unsupported input {path}; expected a dumped .ptx file")
        found.append((path, require_ptx_header(path)))
        seen_paths.add(path.resolve())
    if dump_dir is not None:
        if not dump_dir.is_dir():
            raise PtxHeaderError(f"dump directory not found: {dump_dir}")
        for path in sorted(dump_dir.rglob("*.ptx")):
            resolved = path.resolve()
            if not path.is_file() or resolved in seen_paths:
                continue
            header = read_ptx_header(path)
            if header is None:
                print(f"note: no GpuKernelSpec header, skipped: {path}", file=sys.stderr)
                continue
            found.append((path, header))
            seen_paths.add(resolved)
    if kernel_names:
        wanted = set(kernel_names)
        found = [(p, h) for p, h in found if h.kernel_name in wanted]
        missing = wanted - {h.kernel_name for _, h in found}
        if missing:
            raise PtxHeaderError(
                "no PTX header found for kernel(s): " + ", ".join(sorted(missing))
            )
    if not found:
        raise PtxHeaderError("no PTX files with a GpuKernelSpec header to tune")
    return found


def run_populate(
    *,
    db_path: Path,
    inputs: tuple[Path, ...] = (),
    dump_dir: Path | None = None,
    kernel_names: tuple[str, ...] = (),
    arch: str = "sm_90a",
    cuda_version: str = "13.5",
    replace: bool = False,
    mock: bool = True,
    generations: int = 5,
    pool_size: int = 32,
    normalize: bool = False,
    init_with_true_random_threshold: float = 0.9,
    timing_trials: int = 10,
    task_timeout: float = 30.0,
    num_workers: int = 1,
    search_space_tag: str = "search-spaces-2026.08.14",
    keep_slower_acf: bool = False,
    min_arg_bytes: int = 0,
    tensor_map_path: Path | None = None,
    sweep_tensor_map_tiles: bool = False,
) -> int:
    try:
        gpu_arch = validate_gpu_arch(arch)
        db_cuda_version = require_supported_cuda_version(cuda_version)
    except DbError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not inputs and dump_dir is None:
        print("error: pass --input <kernel.ptx> or --dump-dir <dir>", file=sys.stderr)
        return 2
    try:
        kernels = collect_kernels(inputs=inputs, dump_dir=dump_dir, kernel_names=kernel_names)
    except PtxHeaderError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not mock:
        print(
            "warning: --real uses synthetic zero-filled launch inputs and does not "
            "check kernel outputs; results are illustrative, not correctness-validated",
            file=sys.stderr,
        )

    engine = get_search_engine(mock=mock)

    try:
        message = load_db(db_path) if db_path.exists() else new_db()
        results: list[tuple[str, PtxKernelHeader, str]] = []
        seen: dict[str, Path] = {}
        mutated = False

        for ptx_path, header in kernels:
            fp = header.fingerprint
            if fp in seen:
                print(
                    f"note: {ptx_path} has the same fingerprint as {seen[fp]}; "
                    "searched once",
                    file=sys.stderr,
                )
                continue
            seen[fp] = ptx_path

            existing = find_acf(
                message, fp, gpu_arch=gpu_arch, cuda_version=db_cuda_version
            )
            if existing is not None and not replace:
                print(
                    f"ACF already exists for kernel={header.kernel_name} "
                    f"gpu_arch={gpu_arch} cuda_version={db_cuda_version}; search "
                    "skipped. Re-run with --replace to overwrite.",
                    file=sys.stderr,
                )
                results.append(("preserved", header, content_sha256(existing.content)))
                continue

            try:
                source_bytes = ptx_path.read_bytes()
            except OSError as exc:
                print(f"error: cannot read {ptx_path}: {exc}", file=sys.stderr)
                print("CompileIqDb not modified.", file=sys.stderr)
                return 2
            request = SearchRequest(
                input_path=ptx_path,
                source_bytes=source_bytes,
                header=header,
                arch=gpu_arch,
                cuda_version=major_minor(db_cuda_version),
                generations=generations,
                pool_size=pool_size,
                normalize=normalize,
                init_with_true_random_threshold=init_with_true_random_threshold,
                timing_trials=timing_trials,
                task_timeout=task_timeout,
                num_workers=num_workers,
                search_space_tag=search_space_tag,
                min_arg_bytes=min_arg_bytes,
                tensor_map_path=tensor_map_path,
                sweep_tensor_map_tiles=sweep_tensor_map_tiles,
            )
            try:
                result = engine.run(request)
            except UnlaunchableShapeError as exc:
                # This kernel cannot be timed safely, so leave it out. XLA then
                # compiles it without an ACF.
                print(
                    f"skipped_unlaunchable: kernel={header.kernel_name} {exc}",
                    file=sys.stderr,
                )
                results.append(("skipped_unlaunchable", header, "-"))
                continue
            except SearchError as exc:
                print(f"error: {exc}", file=sys.stderr)
                print("CompileIqDb not modified.", file=sys.stderr)
                return 1
            for note in result.notes:
                print(note, file=sys.stderr)

            speedup = None
            if (
                result.baseline_ms is not None
                and result.score is not None
                and float(result.score) > 0
            ):
                speedup = float(result.baseline_ms) / float(result.score)
            if result.baseline_ms is not None or result.score is not None:
                print(
                    f"timing: kernel={header.kernel_name} "
                    f"baseline_ms={result.baseline_ms} best_ms={result.score} "
                    f"speedup={speedup}",
                    file=sys.stderr,
                )

            if not keep_slower_acf and not _beats_baseline(result.baseline_ms, result.score):
                removed = remove_acf(
                    message, fingerprint=fp, gpu_arch=gpu_arch, cuda_version=db_cuda_version
                )
                print(
                    f"no_gain: kernel={header.kernel_name} "
                    f"baseline_ms={result.baseline_ms} best_ms={result.score}; "
                    "ACF not stored. Pass --keep-slower-acf to force-store.",
                    file=sys.stderr,
                )
                results.append(
                    ("removed_no_gain" if removed else "skipped_no_gain", header, "-")
                )
                mutated = mutated or removed
                continue

            action = upsert_acf(
                message,
                fingerprint=fp,
                gpu_arch=gpu_arch,
                cuda_version=db_cuda_version,
                content=result.acf_bytes,
                replace=replace,
            )
            results.append((action, header, content_sha256(result.acf_bytes)))
            mutated = True

        if mutated or not db_path.exists():
            save_db(db_path, message)
    except DbError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    for action, header, sha in results:
        print(
            f"{action}: kernel={header.kernel_name} "
            f"fingerprint={header.escaped_fingerprint} gpu_arch={gpu_arch} "
            f"cuda_version={db_cuda_version} content_sha256={sha} "
            f"fingerprints={len(message.control_files)} path={db_path}"
        )
    return 0
