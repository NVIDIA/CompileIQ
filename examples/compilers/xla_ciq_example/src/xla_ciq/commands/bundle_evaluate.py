"""Implement `xla-ciq bundle evaluate` for an XLA CompileIqDb."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from xla_ciq.db import (
    DbError,
    content_sha256,
    find_acf,
    load_db,
    require_supported_cuda_version,
    validate_gpu_arch,
)
from xla_ciq.search.kernel_launch import prepare_launch
from xla_ciq.search.launch_probe import probe_launch
from xla_ciq.search.ptxas_launch import (
    compile_ptx_to_cubin,
    measure_kernel_stats,
    ptxas_available,
    temp_artifact_path,
)
from xla_ciq.search.types import SearchError, UnlaunchableShapeError
from xla_ciq.xla.ptx_header import PtxHeaderError, PtxKernelHeader, require_ptx_header
from xla_ciq.xla.tensor_map import TensorMapError, load_tensor_map_file


@dataclass(frozen=True)
class EvaluateEntryResult:
    input: str
    kernel_name: str
    fingerprint: str
    gpu_arch: str
    cuda_version: str
    ok: bool
    content_sha256: str | None = None
    baseline_ms: float | None = None
    baseline_stdev_ms: float | None = None
    tuned_ms: float | None = None
    tuned_stdev_ms: float | None = None
    speedup: float | None = None
    error: str | None = None


def run_bundle_evaluate(
    *,
    db_path: Path,
    inputs: tuple[Path, ...],
    arch: str = "sm_90a",
    cuda_version: str = "13.5",
    timing_trials: int = 10,
    rounds: int = 5,
    mock: bool = True,
    as_json: bool = False,
    min_arg_bytes: int = 0,
    tensor_map_path: Path | None = None,
) -> int:
    if not db_path.is_file():
        print(f"error: CompileIqDb not found: {db_path}", file=sys.stderr)
        return 2
    if not inputs:
        print("error: pass at least one --input <kernel.ptx>", file=sys.stderr)
        return 2
    try:
        gpu_arch = validate_gpu_arch(arch)
        db_cuda_version = require_supported_cuda_version(cuda_version)
    except DbError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if rounds < 1:
        print("error: --rounds must be >= 1", file=sys.stderr)
        return 2
    if not mock and not ptxas_available():
        print(
            "error: ptxas not found on PATH; install CUDA toolkit or pass --mock",
            file=sys.stderr,
        )
        return 2
    if not mock:
        print(
            "warning: --real uses synthetic zero-filled launch inputs and does not "
            "check kernel outputs; results are illustrative, not correctness-validated",
            file=sys.stderr,
        )

    try:
        kernels: list[tuple[Path, PtxKernelHeader]] = []
        for path in inputs:
            if not path.is_file():
                raise PtxHeaderError(f"input not found: {path}")
            kernels.append((path, require_ptx_header(path)))
    except PtxHeaderError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        message = load_db(db_path)
    except DbError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    overrides_by_kernel: dict = {}
    if tensor_map_path is not None:
        try:
            overrides_by_kernel = load_tensor_map_file(tensor_map_path)
        except TensorMapError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    results: list[EvaluateEntryResult] = []
    for ptx_path, header in kernels:
        base = {
            "input": str(ptx_path),
            "kernel_name": header.kernel_name,
            "fingerprint": header.escaped_fingerprint,
            "gpu_arch": gpu_arch,
            "cuda_version": db_cuda_version,
        }
        # Same selection rule XLA applies when it compiles this kernel.
        acf = find_acf(
            message, header.fingerprint, gpu_arch=gpu_arch, cuda_version=db_cuda_version
        )
        if acf is None:
            results.append(
                EvaluateEntryResult(
                    **base,
                    ok=False,
                    error=(
                        "no ACF for this fingerprint, gpu_arch, and cuda_version; "
                        "XLA would compile this kernel without one"
                    ),
                )
            )
            continue
        acf_bytes = bytes(acf.content)
        base["content_sha256"] = content_sha256(acf_bytes)
        if mock:
            results.append(EvaluateEntryResult(**base, ok=True))
            continue
        results.append(
            _measure(
                base=base,
                ptx_path=ptx_path,
                header=header,
                acf_bytes=acf_bytes,
                arch=gpu_arch,
                timing_trials=timing_trials,
                rounds=rounds,
                min_arg_bytes=min_arg_bytes,
                overrides=overrides_by_kernel.get(header.kernel_name, {}),
            )
        )

    payload = {
        "path": str(db_path),
        "mock": mock,
        "rounds": rounds,
        "timing_trials": timing_trials,
        "entries": [asdict(r) for r in results],
        "passed": sum(1 for r in results if r.ok),
        "failed": sum(1 for r in results if not r.ok),
    }

    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"compileiq_db: {db_path}")
        print(
            f"evaluated: {len(results)} passed={payload['passed']} "
            f"failed={payload['failed']} rounds={rounds}"
        )
        for entry in results:
            status = "ok" if entry.ok else "FAIL"
            line = (
                f"  [{status}] kernel={entry.kernel_name} "
                f"fingerprint={entry.fingerprint} gpu_arch={entry.gpu_arch} "
                f"cuda_version={entry.cuda_version}"
            )
            if entry.content_sha256:
                line += f" content_sha256={entry.content_sha256}"
            if entry.ok and not mock:
                line += (
                    f" baseline_ms={entry.baseline_ms}+/-{entry.baseline_stdev_ms} "
                    f"tuned_ms={entry.tuned_ms}+/-{entry.tuned_stdev_ms} "
                    f"speedup={entry.speedup}"
                )
            if entry.error:
                line += f" error={entry.error}"
            print(line)

    return 0 if payload["failed"] == 0 else 1


def _measure(
    *,
    base: dict,
    ptx_path: Path,
    header: PtxKernelHeader,
    acf_bytes: bytes,
    arch: str,
    timing_trials: int,
    rounds: int,
    min_arg_bytes: int,
    overrides: dict,
) -> EvaluateEntryResult:
    """Time the kernel with and without the ACF on synthetic inputs."""
    kernel_name = header.kernel_name
    ptx = str(ptx_path.resolve())
    try:
        try:
            prepared = prepare_launch(
                header=header,
                ptx_text=ptx_path.read_text(),
                tensor_map_overrides=overrides,
                min_arg_bytes=min_arg_bytes,
            )
        except (ValueError, OSError) as exc:
            raise SearchError(str(exc)) from exc
        if not prepared.plan.is_complete:
            raise UnlaunchableShapeError(prepared.plan.describe_gap(prepared.meta))
        launch = prepared.launch
        num_args = prepared.meta.param_count
        probe = probe_launch(
            ptx_path=ptx,
            kernel_name=kernel_name,
            arch=arch,
            shape=prepared.footprint_token,
            block_size=launch.block_size,
            num_args=num_args,
            grid=launch.grid,
            block=launch.block,
            shared_memory_bytes=launch.shared_memory_bytes,
            shape_nbytes=prepared.footprint_nbytes,
            footprint_nbytes=prepared.footprint_nbytes,
            tensor_maps=prepared.plan.specs,
        )
        if probe is None:
            raise UnlaunchableShapeError(f"no safe CUDA launch found for {kernel_name}")
        common = {
            "ptx_path": ptx,
            "kernel_name": kernel_name,
            "arch": arch,
            "shape": prepared.footprint_token,
            "block_size": launch.block_size,
            "num_args": num_args,
            "timing_trials": timing_trials,
            "warmup": 5,
            "rounds": rounds,
            "grid": launch.grid,
            "block": launch.block,
            "shared_memory_bytes": launch.shared_memory_bytes,
            "arg_nbytes": probe.arg_nbytes,
            "tensor_maps": probe.tensor_maps,
        }
        baseline = measure_kernel_stats(acf_bytes=None, **common)
        tuned = measure_kernel_stats(acf_bytes=acf_bytes, **common)
    except SearchError as exc:
        # Distinguish "the ACF does not apply" from "this example cannot
        # launch the kernel" by compiling with the ACF alone.
        error = str(exc)
        try:
            cubin = temp_artifact_path(".cubin")
            compile_ptx_to_cubin(ptx_path=ptx, arch=arch, cubin_path=cubin, acf_bytes=acf_bytes)
            Path(cubin).unlink(missing_ok=True)
        except Exception as apply_exc:
            error = str(apply_exc)
        return EvaluateEntryResult(**base, ok=False, error=error)

    speedup = (
        baseline.median_ms / tuned.median_ms
        if tuned.median_ms and tuned.median_ms > 0
        else None
    )
    return EvaluateEntryResult(
        **base,
        ok=True,
        baseline_ms=baseline.median_ms,
        baseline_stdev_ms=baseline.stdev_ms,
        tuned_ms=tuned.median_ms,
        tuned_stdev_ms=tuned.stdev_ms,
        speedup=speedup,
    )
